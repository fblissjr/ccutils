"""Warehouse 2.0 DDL: every table, its natural key, and the declared relationships.

Three schemas in one DuckDB file:

    main   dimensions, the bridge, facts, and the views over them
    stg    staging: the neutral shapes every adapter fills, one batch at a time
    etl    control: builds, steps, and one watermark row per source unit

No table declares a PRIMARY KEY, FOREIGN KEY or UNIQUE constraint. A natural
key is asserted by the merge (`merge.py` raises on a duplicate), and a
reference is declared in `RELATIONSHIPS` and enforced by
`check_required_relationships` inside every batch and by the
`etl.relationship_violations` view, both generated from that one list.

There is no upgrade path (CLAUDE.md, "No migrations from the past"). A file
whose tables differ from this DDL is refused with a rebuild instruction.
Changing a table means editing its CREATE TABLE here and nothing else.

Column ground truth is this file. docs/WAREHOUSE.md says why each object
exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from ccutils._version import PARSER_VERSION
from ccutils.warehouse.sql import fetch_scalar


class WarehouseSchemaMismatch(RuntimeError):
    """The file holds a schema this version of ccutils did not write."""


class RelationshipViolation(RuntimeError):
    """A required reference written by a batch does not resolve."""


# Every keyed table carries this block. `is_deleted` means this reading of
# the unit no longer produces the row; it never means the source went away
# (that is `source_present`).
_LINEAGE = """
    created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
    last_updated_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
    created_by_version VARCHAR NOT NULL,
    last_updated_by_version VARCHAR NOT NULL,
    etl_build_id VARCHAR NOT NULL,
    record_source VARCHAR NOT NULL,
    hash_diff VARCHAR NOT NULL,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    deleted_at TIMESTAMP,
"""
LINEAGE_COLUMNS = (
    "created_at", "last_updated_at", "created_by_version", "last_updated_by_version",
    "etl_build_id", "record_source", "hash_diff", "is_deleted", "deleted_at",
)

TABLES: dict[str, str] = {
    # ------------------------------------------------------------------ etl
    "etl.schema_stamp": """
        CREATE TABLE IF NOT EXISTS etl.schema_stamp (
            schema_fingerprint VARCHAR NOT NULL,
            ccutils_version VARCHAR NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT current_timestamp
        )""",
    # One row per `build_warehouse` call. Every count is taken from the plan
    # or summed from the steps, never tallied by the caller.
    "etl.build": """
        CREATE TABLE IF NOT EXISTS etl.build (
            etl_build_id VARCHAR NOT NULL,
            started_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
            completed_at TIMESTAMP,
            status VARCHAR NOT NULL,
            ccutils_version VARCHAR NOT NULL,
            include_thinking BOOLEAN NOT NULL,
            harnesses VARCHAR,
            units_discovered BIGINT,
            units_new BIGINT,
            units_changed BIGINT,
            units_reprocess BIGINT,
            units_unchanged BIGINT,
            units_missing BIGINT,
            units_loaded BIGINT,
            units_failed BIGINT,
            rows_inserted BIGINT,
            rows_updated BIGINT,
            rows_soft_deleted BIGINT,
            error_message VARCHAR
        )""",
    # One row per thing a build did: staging a batch, merging a table,
    # checking relationships. `table_name` is a column so "what did this
    # build write" is a GROUP BY.
    "etl.build_step": """
        CREATE TABLE IF NOT EXISTS etl.build_step (
            step_id VARCHAR NOT NULL,
            etl_build_id VARCHAR NOT NULL,
            batch_no INTEGER,
            step_order INTEGER NOT NULL,
            step_name VARCHAR NOT NULL,
            step_kind VARCHAR NOT NULL,
            table_name VARCHAR,
            harness VARCHAR,
            status VARCHAR NOT NULL,
            started_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
            completed_at TIMESTAMP,
            rows_read BIGINT,
            rows_inserted BIGINT,
            rows_updated BIGINT,
            rows_soft_deleted BIGINT,
            error_message VARCHAR
        )""",
    # The CDC watermark: one row per source unit ever discovered. A unit is
    # read again when its fingerprint, the adapter's extractor version or
    # the thinking setting differs from what is recorded here.
    "etl.source_unit": """
        CREATE TABLE IF NOT EXISTS etl.source_unit (
            unit_key VARCHAR NOT NULL,
            machine VARCHAR NOT NULL,
            harness VARCHAR NOT NULL,
            store VARCHAR,
            unit_kind VARCHAR NOT NULL,
            unit_id VARCHAR NOT NULL,
            locator VARCHAR,
            size_bytes BIGINT,
            fingerprint VARCHAR,
            extractor_version INTEGER,
            include_thinking BOOLEAN,
            status VARCHAR NOT NULL,
            error_message VARCHAR,
            first_loaded_at TIMESTAMP,
            last_loaded_at TIMESTAMP,
            last_build_id VARCHAR,
            load_count INTEGER NOT NULL DEFAULT 0
        )""",
    # ------------------------------------------------------------------ stg
    # The units of the batch being loaded. It is the scope of every
    # soft-delete and of the relationship check.
    "stg.unit": """
        CREATE TABLE IF NOT EXISTS stg.unit (
            unit_key VARCHAR NOT NULL,
            machine VARCHAR NOT NULL,
            harness VARCHAR NOT NULL,
            store VARCHAR,
            unit_kind VARCHAR NOT NULL,
            unit_id VARCHAR NOT NULL,
            record_source VARCHAR NOT NULL,
            row_version VARCHAR NOT NULL
        )""",
    "stg.session": """
        CREATE TABLE IF NOT EXISTS stg.session (
            unit_key VARCHAR NOT NULL,
            session_native_id VARCHAR NOT NULL,
            native_uuid VARCHAR,
            session_kind VARCHAR NOT NULL,
            is_fork BOOLEAN,
            parent_native_id VARCHAR,
            root_native_id VARCHAR,
            depth INTEGER,
            spawn_call_native_id VARCHAR,
            agent_type VARCHAR,
            agent_description VARCHAR,
            title VARCHAR,
            surface VARCHAR,
            app_version VARCHAR,
            git_branch VARCHAR,
            primary_workspace_path VARCHAR,
            first_event_at TIMESTAMP,
            last_event_at TIMESTAMP,
            line_count BIGINT,
            state_line_count BIGINT,
            unparsed_line_count BIGINT,
            source_present BOOLEAN,
            is_pruned BOOLEAN,
            in_index BOOLEAN,
            status_native VARCHAR
        )""",
    "stg.session_workspace": """
        CREATE TABLE IF NOT EXISTS stg.session_workspace (
            unit_key VARCHAR NOT NULL,
            ordinal INTEGER,
            path VARCHAR NOT NULL,
            stated_by VARCHAR NOT NULL,
            git_root_path VARCHAR,
            repo_slug VARCHAR,
            git_remote VARCHAR,
            git_branch VARCHAR,
            event_count BIGINT,
            first_seen_at TIMESTAMP
        )""",
    "stg.event": """
        CREATE TABLE IF NOT EXISTS stg.event (
            unit_key VARCHAR NOT NULL,
            native_event_id VARCHAR NOT NULL,
            ordinal BIGINT NOT NULL,
            sub_ordinal INTEGER NOT NULL,
            event_ts TIMESTAMP,
            event_kind VARCHAR NOT NULL,
            native_type VARCHAR,
            native_subtype VARCHAR,
            actor VARCHAR,
            turn_id VARCHAR,
            response_id VARCHAR,
            model_ref VARCHAR,
            native_uuid VARCHAR,
            native_parent_uuid VARCHAR,
            text VARCHAR,
            text_source VARCHAR,
            thinking_text VARCHAR,
            has_thinking BOOLEAN,
            is_meta BOOLEAN,
            is_inherited BOOLEAN,
            owner_native_session_id VARCHAR,
            status_native VARCHAR,
            is_cleared BOOLEAN,
            source_present BOOLEAN,
            payload_json VARCHAR
        )""",
    "stg.tool_call": """
        CREATE TABLE IF NOT EXISTS stg.tool_call (
            unit_key VARCHAR NOT NULL,
            native_event_id VARCHAR NOT NULL,
            native_call_id VARCHAR,
            tool_name VARCHAR NOT NULL,
            args_json VARCHAR,
            result_at TIMESTAMP,
            has_result BOOLEAN NOT NULL,
            is_error BOOLEAN,
            result_text VARCHAR,
            result_text_source VARCHAR,
            result_payload_json VARCHAR,
            result_native_event_id VARCHAR,
            status_native VARCHAR
        )""",
    "stg.usage": """
        CREATE TABLE IF NOT EXISTS stg.usage (
            unit_key VARCHAR NOT NULL,
            native_usage_id VARCHAR NOT NULL,
            native_event_id VARCHAR,
            response_id VARCHAR,
            model_ref VARCHAR,
            usage_kind VARCHAR NOT NULL,
            usage_ts TIMESTAMP,
            input_tokens BIGINT,
            output_tokens BIGINT,
            cache_read_tokens BIGINT,
            cache_write_tokens BIGINT,
            thinking_tokens BIGINT
        )""",
    # ----------------------------------------------------------- dimensions
    # Grain: one transcript (Claude Code, root or agent) or one conversation
    # (Antigravity, root or child). Parent, root and depth are what the
    # session itself states; nothing here is walked. No project column: a
    # project depends on what other sessions state (semantic_session).
    "dim_session": f"""
        CREATE TABLE IF NOT EXISTS dim_session (
            {_LINEAGE}
            unit_key VARCHAR NOT NULL,
            session_key VARCHAR NOT NULL,
            machine VARCHAR NOT NULL,
            harness VARCHAR NOT NULL,
            store VARCHAR,
            session_native_id VARCHAR NOT NULL,
            native_uuid VARCHAR,
            session_kind VARCHAR NOT NULL,
            is_fork BOOLEAN,
            parent_session_key VARCHAR,
            parent_native_id VARCHAR,
            root_session_key VARCHAR,
            root_native_id VARCHAR,
            depth INTEGER,
            spawn_call_native_id VARCHAR,
            agent_type VARCHAR,
            agent_description VARCHAR,
            title VARCHAR,
            surface VARCHAR,
            app_version VARCHAR,
            git_branch VARCHAR,
            workspace_key VARCHAR,
            first_event_at TIMESTAMP,
            last_event_at TIMESTAMP,
            line_count BIGINT,
            state_line_count BIGINT,
            unparsed_line_count BIGINT,
            source_present BOOLEAN,
            is_pruned BOOLEAN,
            in_index BOOLEAN,
            status_native VARCHAR
        )""",
    # Grain: one directory on one machine. Holds only what the path itself
    # says; what a session states about it is on the bridge.
    "dim_workspace": f"""
        CREATE TABLE IF NOT EXISTS dim_workspace (
            {_LINEAGE}
            workspace_key VARCHAR NOT NULL,
            machine VARCHAR NOT NULL,
            path VARCHAR NOT NULL,
            path_class VARCHAR NOT NULL,
            dir_name VARCHAR,
            worktree_of_path VARCHAR
        )""",
    "dim_tool": f"""
        CREATE TABLE IF NOT EXISTS dim_tool (
            {_LINEAGE}
            tool_key VARCHAR NOT NULL,
            harness VARCHAR NOT NULL,
            tool_name VARCHAR NOT NULL,
            tool_category VARCHAR NOT NULL,
            is_spawn_tool BOOLEAN NOT NULL
        )""",
    # `model_ref` is what the harness states: an id string, or for
    # Antigravity an enum number until its generation metadata is decoded
    # (then `model_name` is NULL and `model_enum` holds the number).
    "dim_model": f"""
        CREATE TABLE IF NOT EXISTS dim_model (
            {_LINEAGE}
            model_key VARCHAR NOT NULL,
            model_ref VARCHAR NOT NULL,
            model_name VARCHAR,
            model_enum BIGINT,
            provider VARCHAR,
            model_family VARCHAR,
            model_base VARCHAR
        )""",
    "dim_date": """
        CREATE TABLE IF NOT EXISTS dim_date (
            date_key INTEGER NOT NULL,
            full_date DATE NOT NULL,
            year INTEGER,
            month INTEGER,
            day INTEGER,
            day_of_week INTEGER,
            day_name VARCHAR,
            month_name VARCHAR,
            quarter INTEGER,
            is_weekend BOOLEAN,
            week_of_year INTEGER
        )""",
    "dim_time": """
        CREATE TABLE IF NOT EXISTS dim_time (
            time_key INTEGER NOT NULL,
            hour INTEGER NOT NULL,
            minute INTEGER NOT NULL,
            time_of_day VARCHAR
        )""",
    # --------------------------------------------------------------- bridge
    # Grain: one workspace a session states. What is stated about a workspace
    # stays with the session that stated it: two conversations can state
    # different remotes for one path.
    "bridge_session_workspace": f"""
        CREATE TABLE IF NOT EXISTS bridge_session_workspace (
            {_LINEAGE}
            unit_key VARCHAR NOT NULL,
            session_workspace_key VARCHAR NOT NULL,
            session_key VARCHAR NOT NULL,
            workspace_key VARCHAR NOT NULL,
            ordinal INTEGER,
            stated_by VARCHAR NOT NULL,
            git_root_path VARCHAR,
            repo_slug VARCHAR,
            git_remote VARCHAR,
            git_branch VARCHAR,
            event_count BIGINT,
            first_seen_at TIMESTAMP
        )""",
    # ---------------------------------------------------------------- facts
    # Grain: one thing a session's transcript states happened. A Claude Code
    # content block, or a line that states a time; an Antigravity step. Never
    # split into rows the source does not state, never merged.
    "fact_event": f"""
        CREATE TABLE IF NOT EXISTS fact_event (
            {_LINEAGE}
            unit_key VARCHAR NOT NULL,
            event_key VARCHAR NOT NULL,
            session_key VARCHAR NOT NULL,
            turn_key VARCHAR,
            model_key VARCHAR,
            date_key INTEGER,
            time_key INTEGER,
            native_event_id VARCHAR NOT NULL,
            ordinal BIGINT NOT NULL,
            sub_ordinal INTEGER NOT NULL DEFAULT 0,
            event_ts TIMESTAMP,
            event_kind VARCHAR NOT NULL,
            native_type VARCHAR,
            native_subtype VARCHAR,
            actor VARCHAR,
            turn_id VARCHAR,
            response_id VARCHAR,
            native_uuid VARCHAR,
            native_parent_uuid VARCHAR,
            text VARCHAR,
            text_source VARCHAR,
            thinking_text VARCHAR,
            has_thinking BOOLEAN,
            is_meta BOOLEAN,
            is_inherited BOOLEAN,
            owner_native_session_id VARCHAR,
            owner_session_key VARCHAR,
            status_native VARCHAR,
            is_cleared BOOLEAN,
            source_present BOOLEAN,
            payload_json VARCHAR
        )""",
    # Grain: one tool call with its result, keyed on the call's event. Which
    # session a call spawned is not here: the child states the call that
    # started it (dim_session.spawn_call_native_id), and that edge is a view.
    # `is_inherited` repeats the event's, so counting a session's own calls
    # needs no join; both come from the same staging rows in one transaction.
    "fact_tool_call": f"""
        CREATE TABLE IF NOT EXISTS fact_tool_call (
            {_LINEAGE}
            unit_key VARCHAR NOT NULL,
            event_key VARCHAR NOT NULL,
            session_key VARCHAR NOT NULL,
            turn_key VARCHAR,
            tool_key VARCHAR NOT NULL,
            date_key INTEGER,
            time_key INTEGER,
            native_call_id VARCHAR,
            tool_name VARCHAR NOT NULL,
            args_json VARCHAR,
            called_at TIMESTAMP,
            result_at TIMESTAMP,
            has_result BOOLEAN NOT NULL,
            is_error BOOLEAN,
            result_text VARCHAR,
            result_text_source VARCHAR,
            result_payload_json VARCHAR,
            result_native_event_id VARCHAR,
            status_native VARCHAR,
            is_inherited BOOLEAN
        )""",
    # Grain: one model response that states usage (Antigravity: one step
    # that does, a checkpoint included). `input_tokens` is uncached input in
    # both harnesses.
    "fact_usage": f"""
        CREATE TABLE IF NOT EXISTS fact_usage (
            {_LINEAGE}
            unit_key VARCHAR NOT NULL,
            usage_key VARCHAR NOT NULL,
            session_key VARCHAR NOT NULL,
            turn_key VARCHAR,
            event_key VARCHAR,
            model_key VARCHAR,
            date_key INTEGER,
            time_key INTEGER,
            native_usage_id VARCHAR NOT NULL,
            response_id VARCHAR,
            usage_kind VARCHAR NOT NULL,
            usage_ts TIMESTAMP,
            input_tokens BIGINT,
            output_tokens BIGINT,
            cache_read_tokens BIGINT,
            cache_write_tokens BIGINT,
            thinking_tokens BIGINT,
            is_inherited BOOLEAN
        )""",
}

# Table -> the column its merge matches rows on. Single source of truth for
# the loaders (`load.py` reads it) and for any audit.
NATURAL_KEYS: dict[str, str] = {
    "dim_session": "session_key",
    "dim_workspace": "workspace_key",
    "dim_tool": "tool_key",
    "dim_model": "model_key",
    "bridge_session_workspace": "session_workspace_key",
    "fact_event": "event_key",
    "fact_tool_call": "event_key",
    "fact_usage": "usage_key",
}

# Tables whose rows belong to one source unit. Only these are soft-deleted
# (a row its unit no longer produces), and only within the units of a batch.
UNIT_SCOPED = ("dim_session", "bridge_session_workspace", "fact_event", "fact_tool_call", "fact_usage")

STAGING_TABLES = tuple(t for t in TABLES if t.startswith("stg."))


@dataclass(frozen=True)
class Relationship:
    """A reference one table holds to another, declared instead of constrained.

    `required`: the parent row is written by the same batch from the same
    staging rows, so an unresolved reference is a defect and fails the batch.
    Otherwise the parent may sit in a unit that is not loaded or was pruned
    upstream; the reference is counted and never enforced."""

    child: str
    child_column: str
    parent: str
    parent_column: str
    required: bool
    why: str


_SAME_BATCH = "written by the same batch from the same staging rows"
RELATIONSHIPS: tuple[Relationship, ...] = (
    Relationship("dim_session", "workspace_key", "dim_workspace", "workspace_key", True, _SAME_BATCH),
    Relationship("dim_session", "parent_session_key", "dim_session", "session_key", False,
                 "a subagent is loaded before or without its parent, and Claude Code prunes parent transcripts"),
    Relationship("dim_session", "root_session_key", "dim_session", "session_key", False,
                 "the root may be pruned upstream or not loaded"),
    Relationship("bridge_session_workspace", "session_key", "dim_session", "session_key", True, _SAME_BATCH),
    Relationship("bridge_session_workspace", "workspace_key", "dim_workspace", "workspace_key", True, _SAME_BATCH),
    Relationship("fact_event", "session_key", "dim_session", "session_key", True, _SAME_BATCH),
    Relationship("fact_event", "model_key", "dim_model", "model_key", True, _SAME_BATCH),
    Relationship("fact_event", "date_key", "dim_date", "date_key", True, _SAME_BATCH),
    Relationship("fact_event", "time_key", "dim_time", "time_key", True, "seeded with every minute"),
    Relationship("fact_event", "owner_session_key", "dim_session", "session_key", False,
                 "an inherited event names the session it came from, which may not be loaded"),
    Relationship("fact_tool_call", "event_key", "fact_event", "event_key", True, _SAME_BATCH),
    Relationship("fact_tool_call", "session_key", "dim_session", "session_key", True, _SAME_BATCH),
    Relationship("fact_tool_call", "tool_key", "dim_tool", "tool_key", True, _SAME_BATCH),
    Relationship("fact_usage", "session_key", "dim_session", "session_key", True, _SAME_BATCH),
    Relationship("fact_usage", "event_key", "fact_event", "event_key", True, _SAME_BATCH),
    Relationship("fact_usage", "model_key", "dim_model", "model_key", True, _SAME_BATCH),
    Relationship("fact_usage", "date_key", "dim_date", "date_key", True, _SAME_BATCH),
)

for _rel in RELATIONSHIPS:
    # The batch check scopes on unit_key, so a required reference can only
    # be declared on a table that has one.
    if _rel.required and _rel.child not in UNIT_SCOPED:
        raise AssertionError(f"required relationship on a table with no unit scope: {_rel}")


def _has_lineage(table: str) -> bool:
    return table in NATURAL_KEYS


def _unresolved_sql(rel: Relationship, scope: str = "") -> str:
    """Rows of `rel.child` whose stated reference has no live parent row."""
    live = " AND NOT p.is_deleted" if _has_lineage(rel.parent) else ""
    return (
        f"FROM {rel.child} c WHERE NOT c.is_deleted AND c.{rel.child_column} IS NOT NULL {scope} "
        f"AND NOT EXISTS (SELECT 1 FROM {rel.parent} p "
        f"WHERE p.{rel.parent_column} = c.{rel.child_column}{live})"
    )


def _violations_view_sql() -> str:
    arms = [
        f"SELECT '{r.child}' AS child_table, '{r.child_column}' AS child_column, "
        f"'{r.parent}' AS parent_table, '{r.parent_column}' AS parent_column, "
        f"{'TRUE' if r.required else 'FALSE'} AS is_required, "
        f"CAST(c.{r.child_column} AS VARCHAR) AS child_value, count(*) AS child_rows "
        f"{_unresolved_sql(r)} GROUP BY ALL"
        for r in RELATIONSHIPS
    ]
    return "CREATE OR REPLACE VIEW etl.relationship_violations AS\n" + "\nUNION ALL\n".join(arms)


def check_required_relationships(conn, unit_keys: list[str]) -> None:
    """Raise `RelationshipViolation` when a required reference held by a row of
    `unit_keys` does not resolve. Called inside a batch's transaction, after
    its merges and before its commit, so a violation rolls the batch back."""
    broken = []
    for rel in RELATIONSHIPS:
        if not rel.required:
            continue
        count = fetch_scalar(
            conn, f"SELECT count(*) {_unresolved_sql(rel, 'AND c.unit_key = ANY(?)')}", [unit_keys]
        )
        if count:
            broken.append(f"{rel.child}.{rel.child_column} -> {rel.parent}.{rel.parent_column}: {count} row(s)")
    if broken:
        raise RelationshipViolation("required references do not resolve: " + "; ".join(broken))


def schema_fingerprint(conn) -> str:
    """Hash of every base table's shape (name, columns, types, order). Views
    and data are not part of a schema's shape."""
    rows = conn.execute(
        """
        SELECT c.table_schema, c.table_name, c.ordinal_position, c.column_name, c.data_type
        FROM information_schema.columns c
        JOIN information_schema.tables t
          ON t.table_schema = c.table_schema AND t.table_name = c.table_name
        WHERE t.table_type = 'BASE TABLE' AND c.table_schema IN ('main', 'etl', 'stg')
        ORDER BY c.table_schema, c.table_name, c.ordinal_position
        """
    ).fetchall()
    return fetch_scalar(conn, "SELECT md5(?)", ["\n".join("|".join(map(str, r)) for r in rows)])


_EXPECTED: str | None = None


def expected_fingerprint() -> str:
    global _EXPECTED
    if _EXPECTED is None:
        conn = duckdb.connect(":memory:")
        _create_tables(conn)
        _EXPECTED = schema_fingerprint(conn)
        conn.close()
    return _EXPECTED


def _create_tables(conn) -> None:
    conn.execute("CREATE SCHEMA IF NOT EXISTS etl")
    conn.execute("CREATE SCHEMA IF NOT EXISTS stg")
    for statement in TABLES.values():
        conn.execute(statement)


def time_of_day(hour: int) -> str:
    """The label of an hour of the day, the one definition `dim_time` is seeded from."""
    if hour < 6:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _seed_dim_time(conn) -> None:
    """The 1,440 minutes, in one set-based INSERT (CLAUDE.md: `executemany`
    runs a row at a time). The labels are passed in as values, so no second
    copy of `time_of_day`'s thresholds lives in SQL."""
    if fetch_scalar(conn, "SELECT count(*) FROM dim_time") >= 1440:
        return
    labels = [(hour, time_of_day(hour)) for hour in range(24)]
    conn.execute(
        f"""
        INSERT INTO dim_time
        SELECT h.hour * 100 + m.minute, h.hour, m.minute, h.time_of_day
        FROM (VALUES {", ".join("(?, ?)" for _ in labels)}) AS h(hour, time_of_day)
        CROSS JOIN (SELECT range AS minute FROM range(60)) m
        WHERE NOT EXISTS (SELECT 1 FROM dim_time t WHERE t.time_key = h.hour * 100 + m.minute)
        """,
        [value for pair in labels for value in pair],
    )


def open_warehouse(path):
    """Open or create the warehouse at `path` and return its connection.

    A file that already holds tables must match this DDL exactly, or
    `WarehouseSchemaMismatch` is raised before anything is created."""
    from ccutils.warehouse import views

    conn = duckdb.connect(str(path))
    existing = fetch_scalar(
        conn,
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_type = 'BASE TABLE' AND table_schema IN ('main', 'etl', 'stg')",
    )
    if existing and schema_fingerprint(conn) != expected_fingerprint():
        try:
            row = conn.execute("SELECT ccutils_version FROM etl.schema_stamp LIMIT 1").fetchone()
        except duckdb.Error:
            row = None
        conn.close()
        who = f"written by ccutils {row[0]}" if row else "not written by ccutils warehouse 2.0"
        raise WarehouseSchemaMismatch(
            f"{path} holds a schema this version ({PARSER_VERSION}) did not write ({who}). "
            "There is no upgrade path: rebuild it by deleting the file and running "
            "`ccutils warehouse build` again."
        )
    _create_tables(conn)
    _seed_dim_time(conn)
    if fetch_scalar(conn, "SELECT count(*) FROM etl.schema_stamp") == 0:
        conn.execute(
            "INSERT INTO etl.schema_stamp (schema_fingerprint, ccutils_version) VALUES (?, ?)",
            [expected_fingerprint(), PARSER_VERSION],
        )
    conn.execute(_violations_view_sql())
    views.create_views(conn)
    return conn
