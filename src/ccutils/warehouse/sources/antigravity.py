"""The Antigravity adapter: the lake's decoded tree into staging, for every machine.

It opens nothing but the lake. The data root, which holds OAuth tokens beside
the transcripts, is the lake runner's business (`ccutils lake antigravity`),
and this adapter never sees it.

What a step is, which of several archived rows is current, and where a
cleared step's text can still be read are decided once, by the
`antigravity_*` views in `parsers/antigravity/shaped.py`. The adapter reads
those views through a connection of its own and maps their rows onto the
neutral staging tables; it re-decides none of it. Each reading is a claim in
docs/ANTIGRAVITY_CONTRACT.md.

A unit is one conversation on one machine. Its fingerprint covers what the
decoded unit was derived from and the conversation's index row, so a
conversation that was only retitled or re-parented is a change.

Conversations are discovered from two places, because neither is complete.
The app's index lists conversations the lake never read: such a one is a
session with no events, which is what is known about it. And the lake holds
conversations the index does not list, which `antigravity_conversations`
(driven by the index) leaves out: such a one is a session of kind `unknown`
with its events, since its parent and depth are stated only in the index.

A machine is read only when its decoded tree is at the current format. One
that is not decoded, or decoded by an older version, is skipped whole and
named in `skipped_machines`; nothing of it is marked missing.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa

from ccutils.parsers.antigravity import shaped
from ccutils.parsers.lake import MACHINE_PREFIX
from ccutils.warehouse import keys, vocab
from ccutils.warehouse.cdc import Unit, registered

UNIT_KIND = "conversation"

# A Parquet file is a fraction of what its rows take in memory; the batch
# bound is in source bytes, so a decoded unit counts for more than its file.
# Reasoned, not measured.
_SIZE_FACTOR = 4

_BATCH = pa.schema([("unit_key", pa.string()), ("machine", pa.string()), ("store", pa.string()),
                    ("conversation_id", pa.string())])

# A workspace or git-root URI as a normalised absolute path.
_URI_PATH = "NULLIF(rtrim(url_decode(regexp_replace({uri}, '^file://', '')), '/'), '')"
# A remote as stated, minus whatever user or password it carries.
_REMOTE = keys.sanitize_remote_sql("{remote}")

_EVENT_KIND = f"""CASE
    WHEN s.is_tool_call THEN 'tool_call'
    WHEN s.step_type = {shaped.USER_INPUT} THEN 'user_message'
    WHEN s.step_type = {shaped.PLANNER_RESPONSE} THEN 'assistant_message'
    WHEN s.step_type = {shaped.SYSTEM_MESSAGE} THEN 'system'
    WHEN s.step_type = {shaped.CHECKPOINT} THEN 'checkpoint'
    WHEN s.step_type = {shaped.ERROR_MESSAGE} THEN 'error'
    ELSE 'harness_event' END"""

# A step's identity is its index and its creation second: a revert re-uses
# indices (contract claim 14).
_EVENT_ID = "'S' || s.idx || '@' || COALESCE(CAST(epoch_us(s.created_at) // 1000000 AS VARCHAR), '')"

_STAGE_EVENT_SQL = f"""
INSERT INTO stg.event (unit_key, native_event_id, ordinal, sub_ordinal, event_ts, event_kind, native_type, actor,
                       turn_id, response_id, model_ref, text, text_source, thinking_text, has_thinking,
                       is_inherited, owner_native_session_id, status_native, is_cleared, source_present)
SELECT s.unit_key, {_EVENT_ID}, s.idx, 0, make_timestamp(epoch_us(s.created_at)), {_EVENT_KIND},
       COALESCE(s.step_type_name, 'TYPE_' || s.step_type),
       CASE s.source_name WHEN 'MODEL' THEN 'assistant' WHEN 'USER_EXPLICIT' THEN 'user'
                          WHEN 'SYSTEM' THEN 'harness' WHEN 'SYSTEM_SDK' THEN 'harness' END,
       s.execution_id, CAST(s.generation_idx AS VARCHAR),
       'antigravity/enum:' || s.model_enum,
       -- A tool step's text is its call's result, or the error that answered
       -- it; both are on the call's row.
       CASE WHEN NOT s.is_tool_call THEN s.text END,
       CASE WHEN NOT s.is_tool_call THEN s.text_source END,
       CASE WHEN {{include_thinking}} THEN s.thinking END,
       s.thinking IS NOT NULL OR COALESCE(s.thinking_tokens, 0) > 0,
       s.is_inherited,
       CASE WHEN s.is_inherited THEN s.owner_conversation_id END,
       COALESCE(s.status_name, 'STATUS_' || s.status), s.is_cleared, s.in_source
FROM _agy_step s
"""

_STAGE_TOOL_SQL = f"""
INSERT INTO stg.tool_call (unit_key, native_event_id, native_call_id, tool_name, args_json, has_result, is_error,
                           result_text, result_text_source, status_native)
SELECT s.unit_key, {_EVENT_ID}, s.tool_call_id, COALESCE(s.tool_name, '(not stated)'), s.tool_args,
       COALESCE(s.tool_output, c.error_text) IS NOT NULL, c.is_error,
       COALESCE(s.tool_output, c.error_text),
       CASE WHEN s.tool_output IS NOT NULL THEN s.tool_output_source
            WHEN c.error_text IS NOT NULL THEN 'error_message' END,
       COALESCE(s.status_name, 'STATUS_' || s.status)
FROM _agy_step s
JOIN _agy_call c ON c.unit_key = s.unit_key AND c.idx = s.idx
WHERE s.is_tool_call
"""

# One row per step that states usage, a checkpoint's own call included. A
# fork's replayed steps are rows too, marked inherited by their event.
_STAGE_USAGE_SQL = f"""
INSERT INTO stg.usage (unit_key, native_usage_id, native_event_id, response_id, model_ref, usage_kind, usage_ts,
                       input_tokens, output_tokens, cache_read_tokens, thinking_tokens)
SELECT s.unit_key, {_EVENT_ID}, {_EVENT_ID}, CAST(s.generation_idx AS VARCHAR), 'antigravity/enum:' || s.model_enum,
       CASE WHEN s.step_type = {shaped.CHECKPOINT} THEN 'checkpoint' ELSE 'response' END,
       make_timestamp(epoch_us(s.created_at)),
       s.input_tokens, s.output_tokens, s.cache_read_tokens, s.thinking_tokens
FROM _agy_step s
WHERE s.input_tokens IS NOT NULL
"""

_STAGE_WORKSPACE_SQL = f"""
INSERT INTO stg.session_workspace (unit_key, ordinal, path, stated_by, git_root_path, repo_slug, git_remote, git_branch)
WITH stated AS (
    SELECT unit_key, CAST(ordinal AS INTEGER) AS ordinal, {_URI_PATH.format(uri='workspace_uri')} AS path,
           'workspace_metadata' AS stated_by, {_URI_PATH.format(uri='git_root_uri')} AS git_root_path,
           repo_slug, {_REMOTE.format(remote='git_remote')} AS git_remote, git_branch
    FROM _agy_workspace WHERE decode_error IS NULL
    UNION ALL
    -- A conversation whose metadata states no workspace still has the one
    -- its index row names.
    SELECT c.unit_key, 0, {_URI_PATH.format(uri='c.workspace_uri')}, 'conversation_index', NULL, NULL, NULL, NULL
    FROM _agy_conv c
    WHERE NOT EXISTS (SELECT 1 FROM _agy_workspace w WHERE w.unit_key = c.unit_key AND w.decode_error IS NULL)
)
SELECT * FROM stated WHERE path IS NOT NULL
-- A conversation can state one path twice; the first statement is kept.
QUALIFY row_number() OVER (PARTITION BY unit_key, path ORDER BY ordinal) = 1
"""

_STAGE_SESSION_SQL = """
INSERT INTO stg.session (unit_key, session_native_id, native_uuid, session_kind, parent_native_id, root_native_id,
                         depth, agent_type, title, surface, git_branch, primary_workspace_path, first_event_at,
                         last_event_at, line_count, source_present, is_pruned, in_index, status_native)
WITH times AS (
    SELECT unit_key, min(event_ts) AS first_event_at, max(event_ts) AS last_event_at FROM stg.event GROUP BY unit_key
),
home AS (
    SELECT unit_key, arg_min(path, ordinal) AS path, arg_min(git_branch, ordinal) AS git_branch
    FROM stg.session_workspace GROUP BY unit_key
)
SELECT c.unit_key, c.conversation_id, c.conversation_id,
       -- Parent and depth are stated by the index row. Without one, whether
       -- this is a root is not known, and it is not called one.
       CASE WHEN c.parent_conversation_id IS NOT NULL THEN 'subagent'
            WHEN c.has_index_row THEN 'root' ELSE 'unknown' END,
       c.parent_conversation_id,
       -- The root is stated only through the parent chain: a conversation
       -- with no parent is its own, one at depth 1 has its parent's. Deeper
       -- ones state it in a field nothing reads yet, so it is not guessed.
       CASE WHEN NOT c.has_index_row THEN NULL
            WHEN c.parent_conversation_id IS NULL THEN c.conversation_id
            WHEN c.nesting_depth = 1 THEN c.parent_conversation_id END,
       CAST(c.nesting_depth AS INTEGER), c.agent_name, c.title, c.store, h.git_branch, h.path,
       t.first_event_at, t.last_event_at, c.step_count,
       -- The app still has it: the lake read it and has not seen it go.
       c.is_archived AND c.is_pruned IS NOT TRUE,
       c.is_pruned, c.in_index, c.status
FROM _agy_conv c
LEFT JOIN times t ON t.unit_key = c.unit_key
LEFT JOIN home h ON h.unit_key = c.unit_key
"""


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class AntigravityAdapter:
    harness = vocab.ANTIGRAVITY
    record_source = "antigravity_conversation_db"
    # 2: a remote's user part runs to its last @, and one left unclear is NULL (2026-12-05).
    extractor_version = 2

    def __init__(self, lake_base: Path | str):
        self.lake_base = Path(lake_base)
        self.skipped_machines: dict[str, str] = {}
        self._conn: duckdb.DuckDBPyConnection | None = None
        self._tmp: tempfile.TemporaryDirectory | None = None
        self._machines: list[str] | None = None

    # -- the lake ------------------------------------------------------------

    def _shaped_manifest(self, machine: str) -> Path:
        return self.lake_base / f"{MACHINE_PREFIX}{machine}" / shaped.SHAPED_DIR / shaped.SHAPED_MANIFEST

    def _readable_machines(self) -> list[str]:
        """Machines whose decoded tree is at the current format."""
        if self._machines is not None:
            return self._machines
        self.skipped_machines = {}
        readable = []
        if self.lake_base.is_dir():
            for directory in sorted(self.lake_base.glob(f"{MACHINE_PREFIX}*")):
                machine = directory.name[len(MACHINE_PREFIX):]
                if not (directory / shaped.HARNESS_DIR).is_dir():
                    continue
                manifest = self._shaped_manifest(machine)
                if not manifest.exists():
                    self.skipped_machines[machine] = "not decoded"
                    continue
                reader = duckdb.connect(":memory:")
                try:
                    versions = reader.execute(
                        "SELECT DISTINCT shaped_format_version FROM read_parquet(?) WHERE status = 'written'",
                        [str(manifest)]).fetchall()
                finally:
                    reader.close()
                if any(v[0] != shaped.SHAPED_FORMAT_VERSION for v in versions):
                    self.skipped_machines[machine] = "decoded by an older format"
                    continue
                readable.append(machine)
        self._machines = readable
        return readable

    def _helper(self) -> duckdb.DuckDBPyConnection:
        """A connection of the adapter's own, holding the lake's views. An
        in-memory DuckDB spills into the working directory unless told
        otherwise, so it is given a directory of its own. The directory goes
        on `close`, and when the adapter is dropped without one."""
        if self._conn is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="ccutils-agy-", ignore_cleanup_errors=True)
            conn = duckdb.connect(":memory:")
            conn.execute(f"SET temp_directory = {_literal(self._tmp.name)}")
            shaped.create_views(conn, self.lake_base)
            manifests = self.lake_base / f"{MACHINE_PREFIX}*" / shaped.HARNESS_DIR / "_manifest.parquet"
            conn.execute(
                f"""
                CREATE TEMP VIEW _agy_conversation AS
                SELECT c.*, TRUE AS has_index_row FROM antigravity_conversations c
                UNION ALL BY NAME
                SELECT m.machine, m.unit_id AS conversation_id, m.store, m.status = 'source_missing' AS is_pruned,
                       TRUE AS is_archived, FALSE AS in_index, FALSE AS has_index_row
                FROM read_parquet({_literal(str(manifests))}, hive_partitioning = true,
                                  hive_types = {{'machine': VARCHAR}}) m
                WHERE m.unit_kind = 'conversation'
                  AND NOT EXISTS (SELECT 1 FROM antigravity_conversations c
                                  WHERE c.machine = m.machine AND c.conversation_id = m.unit_id)
                """
            )
            self._conn = conn
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    # -- the adapter contract ------------------------------------------------

    def scanned(self) -> set[tuple[str, str]]:
        return {(machine, self.harness) for machine in self._readable_machines()}

    def discover(self) -> list[Unit]:
        self._machines = None
        machines = self._readable_machines()
        if not machines:
            return []
        manifests = ", ".join(_literal(str(self._shaped_manifest(m))) for m in machines)
        rows = self._helper().execute(
            f"""
            WITH derived AS (
                SELECT * FROM read_parquet([{manifests}], hive_partitioning = true, hive_types = {{'machine': VARCHAR}})
            )
            SELECT c.machine, c.store, c.conversation_id, d.out_relpath,
                   md5(concat_ws(chr(31), COALESCE(d.derived_from, ''), COALESCE(d.status, ''),
                                 COALESCE(CAST(d.shaped_format_version AS VARCHAR), ''),
                                 COALESCE(CAST(d.include_thinking AS VARCHAR), ''),
                                 CAST(to_json(c) AS VARCHAR)))
            FROM _agy_conversation c
            LEFT JOIN derived d ON d.machine = c.machine AND d.store = c.store AND d.conversation_id = c.conversation_id
            WHERE c.machine IN ({", ".join(_literal(m) for m in machines)})
            """
        ).fetchall()
        units = []
        for machine, store, conversation, relpath, fingerprint in rows:
            size = 0
            if relpath:
                directory = self.lake_base / f"{MACHINE_PREFIX}{machine}" / shaped.SHAPED_DIR / relpath
                for name in ("step.parquet", "transcript_line.parquet"):
                    with contextlib.suppress(OSError):
                        size += (directory / name).stat().st_size
            units.append(Unit(machine=machine, harness=self.harness, unit_kind=UNIT_KIND, unit_id=conversation,
                              store=store, locator=relpath, size_bytes=size * _SIZE_FACTOR, fingerprint=fingerprint))
        return units

    def stage(self, conn, units: list[Unit], *, include_thinking: bool) -> None:
        helper = self._helper()
        batch = pa.Table.from_pylist(
            [{"unit_key": u.unit_key, "machine": u.machine, "store": u.store, "conversation_id": u.unit_id}
             for u in units], schema=_BATCH)
        # A constant filter reaches the files; the join then keeps exactly
        # the batch's (machine, conversation) pairs.
        narrow = (f"x.machine IN ({', '.join(sorted({_literal(u.machine) for u in units}))}) "
                  f"AND x.conversation_id IN ({', '.join(_literal(u.unit_id) for u in units)})")
        on = "b.machine = x.machine AND b.conversation_id = x.conversation_id"
        workspaces = self.lake_base / f"{MACHINE_PREFIX}*" / shaped.SHAPED_DIR / "*" / "conversations" / "*" / "workspace.parquet"
        with registered(helper, "_batch", batch):
            tables = {
                "_agy_conv": helper.sql(
                    f"SELECT b.unit_key, x.* FROM _agy_conversation x JOIN _batch b ON {on} WHERE {narrow}"
                ).to_arrow_table(),
                "_agy_step": helper.sql(
                    f"SELECT b.unit_key, x.* FROM antigravity_steps x JOIN _batch b ON {on} AND b.store = x.store "
                    f"WHERE {narrow}"
                ).to_arrow_table(),
                # Whether a call failed is the view's rule; it is read, not restated.
                "_agy_call": helper.sql(
                    f"SELECT b.unit_key, x.idx, x.is_error, x.error_text FROM antigravity_tool_calls x "
                    f"JOIN _batch b ON {on} AND b.store = x.store WHERE {narrow}"
                ).to_arrow_table(),
                "_agy_workspace": helper.sql(
                    f"SELECT b.unit_key, x.* FROM read_parquet({_literal(str(workspaces))}, union_by_name = true, "
                    f"hive_partitioning = true, hive_types = {{'machine': VARCHAR}}) x "
                    f"JOIN _batch b ON {on} AND b.store = x.store WHERE {narrow}"
                ).to_arrow_table(),
            }
        with contextlib.ExitStack() as stack:
            for name, table in tables.items():
                stack.enter_context(registered(conn, name, table))
            conn.execute(_STAGE_EVENT_SQL.replace("{include_thinking}", "TRUE" if include_thinking else "FALSE"))
            conn.execute(_STAGE_TOOL_SQL)
            conn.execute(_STAGE_USAGE_SQL)
            conn.execute(_STAGE_WORKSPACE_SQL)
            conn.execute(_STAGE_SESSION_SQL)
