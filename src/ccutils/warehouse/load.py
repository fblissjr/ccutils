"""Tier 3 loaders: one per table, reading staging only.

Every loader's input is `stg.*` and nothing else: not another fact, not a
dimension consulted for a key (docs/WAREHOUSE.md, "Rules for adding to it"). Keys
are computed inline from `keys.py`. A loader knows no harness: whatever
differs between harnesses was settled by the adapter that filled staging.

Each loader builds one inbound relation with one row per natural key and
hands it to `merge.merge`. A projection that emits a key twice raises there;
the fix belongs in the projection (or in the adapter that staged two rows),
never in the merge.

`LOADERS` is the order a batch runs them in. The order is not a dependency
between loaders, since none reads another's output; it only makes parents
exist before the relationship check, which runs after all of them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable

from ccutils.warehouse.sql import fetch_scalar
from ccutils.warehouse import keys, vocab
from ccutils.warehouse.merge import MergeCounts, merge

# A staged unit with the session it holds: the machine, the harness and the
# session's native id are what every key below is made of.
_UNIT_SESSION = """
    stg.unit u JOIN stg.session s ON s.unit_key = u.unit_key
"""
_SESSION_KEY = keys.session_key_sql("u.machine", "u.harness", "s.session_native_id")


def _path_class_sql(path: str) -> str:
    return f"""CASE
        WHEN {path} LIKE '%/.claude/worktrees/%' THEN 'worktree'
        WHEN regexp_matches({path}, '^(/private)?/tmp(/|$)|^(/private)?/var/folders/') THEN 'temp'
        WHEN regexp_matches({path}, '^/(Users|home)/[^/]+(/|$)') THEN 'home'
        ELSE 'other' END"""


def load_dim_workspace(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        WITH stated AS (
            SELECT u.machine, w.path, u.record_source, u.row_version
            FROM stg.session_workspace w JOIN stg.unit u ON u.unit_key = w.unit_key
            UNION ALL
            SELECT u.machine, s.primary_workspace_path, u.record_source, u.row_version
            FROM {_UNIT_SESSION} WHERE s.primary_workspace_path IS NOT NULL
        )
        SELECT {keys.workspace_key_sql('machine', 'path')} AS workspace_key,
               machine, path,
               {_path_class_sql('path')} AS path_class,
               NULLIF(regexp_extract(path, '([^/]+)$', 1), '') AS dir_name,
               -- A Claude Code worktree sits inside the repository it was cut from.
               NULLIF(regexp_extract(path, '^(.+)/[.]claude/worktrees/[^/]+', 1), '') AS worktree_of_path,
               min(record_source) AS record_source, min(row_version) AS row_version
        FROM stated GROUP BY machine, path
    """
    return merge(conn, table="dim_workspace", inbound_sql=sql, build_id=build_id, now=now,
                 columns=["machine", "path", "path_class", "dir_name", "worktree_of_path"])


def _model_columns_sql(ref: str) -> str:
    """What a stated model reference says about itself, parsed from its shape."""
    name = f"CASE WHEN {ref} NOT LIKE '%/enum:%' THEN {ref} END"
    base = f"NULLIF(trim(split_part({name}, '[', 1)), '')"
    vendor = f"lower(split_part({base}, '-', 1))"
    return f"""
        {name} AS model_name,
        TRY_CAST(NULLIF(regexp_extract({ref}, '/enum:([0-9]+)$', 1), '') AS BIGINT) AS model_enum,
        CASE {vendor} WHEN 'claude' THEN 'anthropic' WHEN 'gemini' THEN 'google' WHEN 'gpt' THEN 'openai' END AS provider,
        CASE {vendor} WHEN 'claude' THEN NULLIF(lower(split_part({base}, '-', 2)), '')
                      WHEN 'gemini' THEN NULLIF(lower(split_part({base}, '-', 3)), '') END AS model_family,
        {base} AS model_base
    """


def load_dim_model(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        WITH stated AS (
            SELECT e.model_ref, u.record_source, u.row_version
            FROM stg.event e JOIN stg.unit u ON u.unit_key = e.unit_key WHERE e.model_ref IS NOT NULL
            UNION ALL
            SELECT g.model_ref, u.record_source, u.row_version
            FROM stg.usage g JOIN stg.unit u ON u.unit_key = g.unit_key WHERE g.model_ref IS NOT NULL
        )
        SELECT {keys.model_key_sql('model_ref')} AS model_key, model_ref,
               {_model_columns_sql('model_ref')},
               min(record_source) AS record_source, min(row_version) AS row_version
        FROM stated GROUP BY model_ref
    """
    return merge(conn, table="dim_model", inbound_sql=sql, build_id=build_id, now=now,
                 columns=["model_ref", "model_name", "model_enum", "provider", "model_family", "model_base"])


def load_dim_tool(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        SELECT {keys.tool_key_sql('u.harness', 'c.tool_name')} AS tool_key,
               u.harness, c.tool_name,
               {vocab.tool_category_sql('u.harness', 'c.tool_name')} AS tool_category,
               {vocab.is_spawn_tool_sql('u.harness', 'c.tool_name')} AS is_spawn_tool,
               min(u.record_source) AS record_source, min(u.row_version) AS row_version
        FROM stg.tool_call c JOIN stg.unit u ON u.unit_key = c.unit_key
        GROUP BY u.harness, c.tool_name
    """
    return merge(conn, table="dim_tool", inbound_sql=sql, build_id=build_id, now=now,
                 columns=["harness", "tool_name", "tool_category", "is_spawn_tool"])


def load_dim_date(conn, build_id: str, now: datetime) -> MergeCounts:
    """One row per calendar day staging mentions. Not a merge: a day has no
    lineage and never changes."""
    _ = build_id, now
    inserted = fetch_scalar(
        conn,
        f"""
        INSERT INTO dim_date
        SELECT {keys.date_key_sql('d.day')}, d.day, year(d.day), month(d.day), day(d.day),
               isodow(d.day) - 1, dayname(d.day), monthname(d.day), quarter(d.day), isodow(d.day) >= 6,
               week(d.day)
        FROM (SELECT DISTINCT CAST(ts AS DATE) AS day FROM (
                  SELECT event_ts AS ts FROM stg.event UNION ALL SELECT usage_ts FROM stg.usage
              ) WHERE ts IS NOT NULL) d
        WHERE NOT EXISTS (SELECT 1 FROM dim_date x WHERE x.date_key = {keys.date_key_sql('d.day')})
        """,
    )
    return MergeCounts(rows_inserted=inserted)


def load_dim_session(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        SELECT {_SESSION_KEY} AS session_key, u.unit_key, u.machine, u.harness, u.store,
               s.session_native_id, s.native_uuid, s.session_kind, s.is_fork,
               {keys.session_key_sql('u.machine', 'u.harness', 's.parent_native_id')} AS parent_session_key,
               s.parent_native_id,
               {keys.session_key_sql('u.machine', 'u.harness', 's.root_native_id')} AS root_session_key,
               s.root_native_id, s.depth, s.spawn_call_native_id, s.agent_type, s.agent_description,
               s.title, s.surface, s.app_version, s.git_branch,
               {keys.workspace_key_sql('u.machine', 's.primary_workspace_path')} AS workspace_key,
               s.first_event_at, s.last_event_at, s.line_count, s.state_line_count, s.unparsed_line_count,
               s.source_present, s.is_pruned, s.in_index, s.status_native,
               u.record_source, u.row_version
        FROM {_UNIT_SESSION}
    """
    return merge(conn, table="dim_session", inbound_sql=sql, build_id=build_id, now=now, columns=[
        "machine", "harness", "store", "session_native_id", "native_uuid", "session_kind", "is_fork",
        "parent_session_key", "parent_native_id", "root_session_key", "root_native_id", "depth",
        "spawn_call_native_id", "agent_type", "agent_description", "title", "surface", "app_version",
        "git_branch", "workspace_key", "first_event_at", "last_event_at", "line_count", "state_line_count",
        "unparsed_line_count", "source_present", "is_pruned", "in_index", "status_native"])


def load_bridge_session_workspace(conn, build_id: str, now: datetime) -> MergeCounts:
    workspace = keys.workspace_key_sql("u.machine", "w.path")
    sql = f"""
        SELECT {keys.session_workspace_key_sql(_SESSION_KEY, workspace)} AS session_workspace_key,
               u.unit_key, {_SESSION_KEY} AS session_key, {workspace} AS workspace_key,
               w.ordinal, w.stated_by, w.git_root_path, w.repo_slug, w.git_remote, w.git_branch,
               w.event_count, w.first_seen_at, u.record_source, u.row_version
        FROM stg.session_workspace w
        JOIN stg.unit u ON u.unit_key = w.unit_key
        JOIN stg.session s ON s.unit_key = w.unit_key
    """
    return merge(conn, table="bridge_session_workspace", inbound_sql=sql, build_id=build_id, now=now, columns=[
        "session_key", "workspace_key", "ordinal", "stated_by", "git_root_path", "repo_slug", "git_remote",
        "git_branch", "event_count", "first_seen_at"])


def load_fact_event(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        SELECT {keys.event_key_sql(_SESSION_KEY, 'e.native_event_id')} AS event_key,
               u.unit_key, {_SESSION_KEY} AS session_key,
               {keys.turn_key_sql(_SESSION_KEY, 'e.turn_id')} AS turn_key,
               {keys.model_key_sql('e.model_ref')} AS model_key,
               {keys.date_key_sql('e.event_ts')} AS date_key, {keys.time_key_sql('e.event_ts')} AS time_key,
               e.native_event_id, e.ordinal, e.sub_ordinal, e.event_ts, e.event_kind, e.native_type,
               e.native_subtype, e.actor, e.turn_id, e.response_id, e.native_uuid, e.native_parent_uuid,
               e.text, e.text_source, e.thinking_text, e.has_thinking, e.is_meta, e.is_inherited,
               e.owner_native_session_id,
               {keys.session_key_sql('u.machine', 'u.harness', 'e.owner_native_session_id')} AS owner_session_key,
               e.status_native, e.is_cleared, e.source_present, e.payload_json,
               u.record_source, u.row_version
        FROM stg.event e
        JOIN stg.unit u ON u.unit_key = e.unit_key
        JOIN stg.session s ON s.unit_key = e.unit_key
    """
    return merge(conn, table="fact_event", inbound_sql=sql, build_id=build_id, now=now, columns=[
        "session_key", "turn_key", "model_key", "date_key", "time_key", "native_event_id", "ordinal",
        "sub_ordinal", "event_ts", "event_kind", "native_type", "native_subtype", "actor", "turn_id",
        "response_id", "native_uuid", "native_parent_uuid", "text", "text_source", "thinking_text",
        "has_thinking", "is_meta", "is_inherited", "owner_native_session_id", "owner_session_key",
        "status_native", "is_cleared", "source_present", "payload_json"])


def load_fact_tool_call(conn, build_id: str, now: datetime) -> MergeCounts:
    # LEFT JOIN to the call's event: a call staged without one keeps its row,
    # and the required reference fact_tool_call -> fact_event fails the batch
    # instead of the call vanishing in an inner join.
    sql = f"""
        SELECT {keys.event_key_sql(_SESSION_KEY, 'c.native_event_id')} AS event_key,
               u.unit_key, {_SESSION_KEY} AS session_key,
               {keys.turn_key_sql(_SESSION_KEY, 'e.turn_id')} AS turn_key,
               {keys.tool_key_sql('u.harness', 'c.tool_name')} AS tool_key,
               {keys.date_key_sql('e.event_ts')} AS date_key, {keys.time_key_sql('e.event_ts')} AS time_key,
               c.native_call_id, c.tool_name, c.args_json, e.event_ts AS called_at, c.result_at,
               c.has_result, c.is_error, c.result_text, c.result_text_source, c.result_payload_json,
               c.result_native_event_id, c.status_native, e.is_inherited,
               u.record_source, u.row_version
        FROM stg.tool_call c
        JOIN stg.unit u ON u.unit_key = c.unit_key
        JOIN stg.session s ON s.unit_key = c.unit_key
        LEFT JOIN stg.event e ON e.unit_key = c.unit_key AND e.native_event_id = c.native_event_id
    """
    return merge(conn, table="fact_tool_call", inbound_sql=sql, build_id=build_id, now=now, columns=[
        "session_key", "turn_key", "tool_key", "date_key", "time_key", "native_call_id", "tool_name",
        "args_json", "called_at", "result_at", "has_result", "is_error", "result_text", "result_text_source",
        "result_payload_json", "result_native_event_id", "status_native", "is_inherited"])


def load_fact_usage(conn, build_id: str, now: datetime) -> MergeCounts:
    sql = f"""
        SELECT {keys.usage_key_sql(_SESSION_KEY, 'g.native_usage_id')} AS usage_key,
               u.unit_key, {_SESSION_KEY} AS session_key,
               {keys.turn_key_sql(_SESSION_KEY, 'e.turn_id')} AS turn_key,
               {keys.event_key_sql(_SESSION_KEY, 'g.native_event_id')} AS event_key,
               {keys.model_key_sql('g.model_ref')} AS model_key,
               {keys.date_key_sql('g.usage_ts')} AS date_key, {keys.time_key_sql('g.usage_ts')} AS time_key,
               g.native_usage_id, g.response_id, g.usage_kind, g.usage_ts, g.input_tokens, g.output_tokens,
               g.cache_read_tokens, g.cache_write_tokens, g.thinking_tokens, e.is_inherited,
               u.record_source, u.row_version
        FROM stg.usage g
        JOIN stg.unit u ON u.unit_key = g.unit_key
        JOIN stg.session s ON s.unit_key = g.unit_key
        LEFT JOIN stg.event e ON e.unit_key = g.unit_key AND e.native_event_id = g.native_event_id
    """
    return merge(conn, table="fact_usage", inbound_sql=sql, build_id=build_id, now=now, columns=[
        "session_key", "turn_key", "event_key", "model_key", "date_key", "time_key", "native_usage_id",
        "response_id", "usage_kind", "usage_ts", "input_tokens", "output_tokens", "cache_read_tokens",
        "cache_write_tokens", "thinking_tokens", "is_inherited"])


def refresh_derived_dimensions(conn, build_id: str, now: datetime) -> dict[str, int]:
    """Recompute what `dim_tool` and `dim_model` derive from a name, for every
    row, and return the rows changed per table.

    A loader sees only the tools and models of the batch in staging. When the
    vocabulary or the parse changes, a tool no changed unit mentions would
    keep its old category for ever, so the derivation is re-applied to the
    whole dimension once per build. It reads nothing but the row's own name
    and writes only rows whose derived values differ, so a build that changes
    nothing writes nothing."""
    tool_category = vocab.tool_category_sql("d.harness", "d.tool_name")
    spawn = vocab.is_spawn_tool_sql("d.harness", "d.tool_name")
    changed = {"dim_tool": fetch_scalar(
        conn,
        f"""
        UPDATE dim_tool d SET tool_category = {tool_category}, is_spawn_tool = {spawn},
            hash_diff = 'refreshed', last_updated_at = ?, etl_build_id = ?
        WHERE d.tool_category IS DISTINCT FROM {tool_category} OR d.is_spawn_tool IS DISTINCT FROM {spawn}
        """, [now, build_id])}
    changed["dim_model"] = fetch_scalar(
        conn,
        f"""
        UPDATE dim_model d SET model_name = n.model_name, model_enum = n.model_enum, provider = n.provider,
            model_family = n.model_family, model_base = n.model_base,
            hash_diff = 'refreshed', last_updated_at = ?, etl_build_id = ?
        FROM (SELECT model_key, {_model_columns_sql('model_ref')} FROM dim_model) n
        WHERE n.model_key = d.model_key
          AND (d.model_name, d.model_enum, d.provider, d.model_family, d.model_base)
              IS DISTINCT FROM (n.model_name, n.model_enum, n.provider, n.model_family, n.model_base)
        """, [now, build_id])
    return changed


Loader = Callable[[object, str, datetime], MergeCounts]

# (table, loader), in the order a batch runs them.
LOADERS: tuple[tuple[str, Loader], ...] = (
    ("dim_workspace", load_dim_workspace),
    ("dim_model", load_dim_model),
    ("dim_tool", load_dim_tool),
    ("dim_date", load_dim_date),
    ("dim_session", load_dim_session),
    ("bridge_session_workspace", load_bridge_session_workspace),
    ("fact_event", load_fact_event),
    ("fact_tool_call", load_fact_tool_call),
    ("fact_usage", load_fact_usage),
)
