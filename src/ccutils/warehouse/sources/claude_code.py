# path-privacy: skip-file -- references universal Claude Code data paths (not personal)
"""The Claude Code adapter: transcripts under a projects directory into staging.

Read in place for now. A unit is one transcript file, root or agent, and its
id is the file's place below the projects directory without the extension:

    <project-dir>/<session-uuid>
    <project-dir>/<session-uuid>/subagents/[<group>/...]agent-<id>

That is the whole identity. Neither part is unique alone: an agent id repeats
under different parents, and a session uuid can sit in two project
directories (docs/JSONL_CONTRACT.md claims 14 and 15). Every line of an
agent's file carries the PARENT's `sessionId`, so no embedded id is ever used.

Lines are read in Python, so each keeps its physical line number, and parsed
in DuckDB. A line number is the event's identity because an entry uuid
repeats inside a file and across files. What the adapter reads from an entry
is named in `_ENTRY_SQL`; every reading is a claim in docs/JSONL_CONTRACT.md.

What becomes an event is structural, not a list of entry types: a line that
states a timestamp. The lines that state none restate session state (title,
mode, last prompt) and are counted on the session.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from ccutils.etl.utils import SUBAGENT_PATH_RE
from ccutils.warehouse import keys, vocab
from ccutils.warehouse.cdc import Unit, registered

UNIT_KIND = "transcript"

_LINES = pa.schema([("unit_key", pa.string()), ("line_no", pa.int64()), ("raw", pa.large_string())])
_INFO = pa.schema([
    ("unit_key", pa.string()), ("unit_id", pa.string()), ("project_dir", pa.string()), ("stem", pa.string()),
    ("is_agent", pa.bool_()), ("root_native_id", pa.string()), ("parent_native_id", pa.string()),
    ("line_count", pa.int64()), ("has_sidecar", pa.bool_()), ("agent_type", pa.string()),
    ("agent_description", pa.string()), ("spawn_depth", pa.int32()), ("spawn_tool_use_id", pa.string()),
    ("sidecar_is_fork", pa.bool_()),
])

# One pass over the batch's lines: what each entry states, read once.
_ENTRY_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_e AS
WITH parsed AS (
    SELECT unit_key, line_no,
           CASE WHEN json_valid(raw) AND json_type(raw) = 'OBJECT' THEN CAST(raw AS JSON) END AS j
    FROM _cc_line
)
SELECT unit_key, line_no, j,
       json_extract_string(j, '$.type') AS type,
       {ts} AS ts,
       json_extract_string(j, '$.uuid') AS uuid,
       json_extract_string(j, '$.parentUuid') AS parent_uuid,
       json_extract_string(j, '$.subtype') AS subtype,
       -- A user entry states the prompt that started its turn; the entries
       -- after it belong to that turn until the next one is stated (claim 16).
       last_value(json_extract_string(j, '$.promptId') IGNORE NULLS) OVER (
           PARTITION BY unit_key ORDER BY line_no ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS turn_id,
       CASE WHEN json_extract_string(j, '$.cwd') = '/' THEN '/'
            ELSE NULLIF(rtrim(json_extract_string(j, '$.cwd'), '/'), '') END AS cwd,
       json_extract_string(j, '$.gitBranch') AS git_branch,
       json_extract_string(j, '$.version') AS version,
       json_extract_string(j, '$.entrypoint') AS entrypoint,
       COALESCE(json_extract_string(j, '$.isMeta') = 'true', FALSE) AS is_meta,
       COALESCE(json_extract_string(j, '$.isCompactSummary') = 'true', FALSE) AS is_compact,
       json_extract_string(j, '$.message.id') AS msg_id,
       json_extract_string(j, '$.message.model') AS model,
       CASE WHEN json_type(j, '$.message.usage') = 'OBJECT' THEN json_extract(j, '$.message.usage') END AS usage,
       json_type(j, '$.message.content') AS content_type,
       -- The guard is inside the cast: a filter beside it is applied after
       -- the cast on DuckDB 2.0, which raises on string content.
       CASE WHEN json_type(j, '$.message.content') = 'ARRAY'
            THEN json_extract(j, '$.message.content')::JSON[] END AS blocks,
       json_extract_string(j, '$.forkedFrom.sessionId') AS forked_from_session
FROM parsed
""".replace("{ts}", keys.utc_timestamp_sql("json_extract_string(j, '$.timestamp')"))

_BLOCK_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_block AS
SELECT e.unit_key, e.line_no, e.type, e.ts, CAST(b.bi - 1 AS INTEGER) AS bi, b.blk,
       json_extract_string(b.blk, '$.type') AS btype
FROM _cc_e e, unnest(e.blocks) WITH ORDINALITY AS b(blk, bi)
WHERE e.ts IS NOT NULL AND e.type IN ('user', 'assistant')
"""

# Where a fork's own work starts: the call that created it, which its sidecar
# names and its own transcript holds (docs/JSONL_CONTRACT.md claim 12).
_CUT_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_cut AS
SELECT i.unit_key, min(b.ts) AS cut_ts
FROM _cc_info i
JOIN _cc_block b ON b.unit_key = i.unit_key AND b.type = 'assistant' AND b.btype = 'tool_use'
                AND json_extract_string(b.blk, '$.id') = i.spawn_tool_use_id
WHERE i.sidecar_is_fork
GROUP BY i.unit_key
"""

# Text of a list of content blocks: its text blocks, in order, a line each.
_BLOCK_TEXT = (
    "NULLIF(array_to_string(list_transform(list_filter({blocks}, "
    "lambda x: json_extract_string(x, '$.type') = 'text'), "
    "lambda x: json_extract_string(x, '$.text')), chr(10)), '')"
)

_USE_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_use AS
SELECT unit_key, line_no, bi, ts,
       json_extract_string(blk, '$.id') AS call_id,
       COALESCE(json_extract_string(blk, '$.name'), '(not stated)') AS tool_name,
       CAST(json_extract(blk, '$.input') AS VARCHAR) AS args_json,
       -- A call id repeats when a transcript replays a stretch of itself;
       -- the nth call of an id is paired with the nth result of it.
       row_number() OVER (PARTITION BY unit_key, json_extract_string(blk, '$.id') ORDER BY line_no, bi) AS n
FROM _cc_block
WHERE type = 'assistant' AND btype IN ('tool_use', 'server_tool_use')
"""

_RESULT_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_result AS
WITH r AS (
    SELECT b.unit_key, b.line_no, b.bi, b.ts, b.blk,
           json_extract_string(b.blk, '$.tool_use_id') AS call_id,
           CASE WHEN json_type(b.blk, '$.content') = 'ARRAY'
                THEN json_extract(b.blk, '$.content')::JSON[] END AS parts,
           count(*) OVER (PARTITION BY b.unit_key, b.line_no) AS results_in_entry
    FROM _cc_block b
    WHERE b.type = 'user' AND b.btype = 'tool_result'
)
SELECT r.unit_key, r.line_no, r.bi, r.ts, r.call_id,
       -- Absent means success: the block states `is_error` only sometimes.
       COALESCE(json_extract_string(r.blk, '$.is_error') = 'true', FALSE) AS is_error,
       CASE WHEN json_type(r.blk, '$.content') = 'VARCHAR' THEN json_extract_string(r.blk, '$.content')
            ELSE {parts_text} END AS result_text,
       -- The payload sits on the entry, beside the block. It is this block's
       -- only when the entry holds one result.
       CASE WHEN r.results_in_entry = 1 AND json_extract(e.j, '$.toolUseResult') IS NOT NULL
            THEN CAST(json_extract(e.j, '$.toolUseResult') AS VARCHAR) END AS payload_json,
       row_number() OVER (PARTITION BY r.unit_key, r.call_id ORDER BY r.line_no, r.bi) AS n
FROM r JOIN _cc_e e ON e.unit_key = r.unit_key AND e.line_no = r.line_no
""".replace("{parts_text}", _BLOCK_TEXT.format(blocks="r.parts"))

# Every event of the batch, before the fork cut is applied. One row per
# stated unit: a content block, or a line that states a time.
_EVENT_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_event AS
-- An assistant entry's blocks, one event each.
SELECT b.unit_key, b.line_no, b.bi AS sub,
       CASE WHEN b.btype = 'text' THEN 'assistant_message'
            WHEN b.btype IN ('thinking', 'redacted_thinking') THEN 'thinking'
            WHEN b.btype IN ('tool_use', 'server_tool_use') THEN 'tool_call'
            ELSE 'other' END AS event_kind,
       b.btype AS native_subtype, 'assistant' AS actor,
       CASE WHEN b.btype = 'text' THEN json_extract_string(b.blk, '$.text') END AS text,
       CASE WHEN b.btype = 'thinking' AND {include_thinking}
            THEN NULLIF(json_extract_string(b.blk, '$.thinking'), '') END AS thinking_text,
       b.btype IN ('thinking', 'redacted_thinking') AS has_thinking,
       CASE WHEN b.btype NOT IN ('text', 'thinking', 'redacted_thinking', 'tool_use', 'server_tool_use')
            THEN CAST(b.blk AS VARCHAR) END AS payload_json
FROM _cc_block b WHERE b.type = 'assistant'
UNION ALL
-- A user entry's own words: its string content, or its text and image
-- blocks together as one message at the first of them.
SELECT e.unit_key, e.line_no,
       CASE WHEN e.content_type = 'ARRAY' THEN CAST(list_position(list_transform(
                e.blocks, lambda x: json_extract_string(x, '$.type') IN ('text', 'image')), TRUE) - 1 AS INTEGER)
            ELSE 0 END AS sub,
       CASE WHEN e.is_compact THEN 'checkpoint' ELSE 'user_message' END AS event_kind,
       CASE WHEN e.is_compact THEN 'compact_summary' END AS native_subtype, 'user' AS actor,
       CASE WHEN e.content_type = 'VARCHAR' THEN json_extract_string(e.j, '$.message.content')
            ELSE {entry_text} END AS text,
       NULL AS thinking_text, FALSE AS has_thinking, NULL AS payload_json
FROM _cc_e e
WHERE e.ts IS NOT NULL AND e.type = 'user'
  AND (e.content_type = 'VARCHAR'
       OR list_contains(list_transform(e.blocks, lambda x: json_extract_string(x, '$.type') IN ('text', 'image')), TRUE))
UNION ALL
-- A user block that is neither words nor a tool result.
SELECT b.unit_key, b.line_no, b.bi, 'other', b.btype, 'user', NULL, NULL, FALSE, CAST(b.blk AS VARCHAR)
FROM _cc_block b
WHERE b.type = 'user' AND (b.btype IS NULL OR b.btype NOT IN ('text', 'image', 'tool_result'))
UNION ALL
-- A result whose call this transcript does not hold. A paired result is on
-- its call's row and is not an event of its own.
SELECT r.unit_key, r.line_no, r.bi, 'tool_result', 'tool_result', 'tool', r.result_text, NULL, FALSE, NULL
FROM _cc_result r
WHERE NOT EXISTS (SELECT 1 FROM _cc_use u WHERE u.unit_key = r.unit_key AND u.call_id = r.call_id AND u.n = r.n)
UNION ALL
-- Every other line that states a time. The type is kept, not interpreted,
-- so a type that appears tomorrow is a row and not a silence.
SELECT e.unit_key, e.line_no, 0,
       CASE e.type WHEN 'system' THEN 'system' WHEN 'attachment' THEN 'attachment' ELSE 'harness_event' END,
       CASE e.type WHEN 'system' THEN e.subtype
                   WHEN 'attachment' THEN json_extract_string(e.j, '$.attachment.type') END,
       'harness',
       CASE WHEN e.type = 'system' AND json_type(e.j, '$.content') = 'VARCHAR'
            THEN json_extract_string(e.j, '$.content') END,
       NULL, FALSE,
       CASE WHEN e.type = 'attachment' THEN CAST(json_extract(e.j, '$.attachment') AS VARCHAR)
            ELSE CAST(e.j AS VARCHAR) END
FROM _cc_e e
WHERE e.ts IS NOT NULL AND (e.type IS NULL OR e.type NOT IN ('user', 'assistant'))
""".replace("{entry_text}", _BLOCK_TEXT.format(blocks="e.blocks"))

# A user or assistant entry that yielded nothing above (no content, an empty
# list) still happened.
_LEFTOVER_SQL = """
INSERT INTO _cc_event
SELECT e.unit_key, e.line_no, 0, 'other', NULL, e.type, NULL, NULL, FALSE, CAST(json_extract(e.j, '$.message') AS VARCHAR)
FROM _cc_e e
WHERE e.ts IS NOT NULL AND e.type IN ('user', 'assistant')
  AND NOT EXISTS (SELECT 1 FROM _cc_event v WHERE v.unit_key = e.unit_key AND v.line_no = e.line_no)
  AND NOT EXISTS (SELECT 1 FROM _cc_result r WHERE r.unit_key = e.unit_key AND r.line_no = e.line_no)
"""

_STAGE_EVENT_SQL = """
INSERT INTO stg.event (unit_key, native_event_id, ordinal, sub_ordinal, event_ts, event_kind, native_type,
                       native_subtype, actor, turn_id, response_id, model_ref, native_uuid, native_parent_uuid,
                       text, text_source, thinking_text, has_thinking, is_meta, is_inherited,
                       owner_native_session_id, source_present, payload_json)
SELECT v.unit_key, 'L' || v.line_no || '.' || v.sub, v.line_no, v.sub, e.ts, v.event_kind, e.type,
       v.native_subtype, v.actor, e.turn_id,
       CASE WHEN e.type = 'assistant' THEN e.msg_id END,
       CASE WHEN e.type = 'assistant' THEN e.model END,
       e.uuid, e.parent_uuid, v.text, CASE WHEN v.text IS NOT NULL THEN 'transcript' END,
       v.thinking_text, v.has_thinking, e.is_meta,
       e.forked_from_session IS NOT NULL OR COALESCE(e.ts <= c.cut_ts, FALSE),
       -- An entry that states where it was copied from names that session;
       -- a fork's prefix is its stated spawner's.
       CASE WHEN e.forked_from_session IS NOT NULL THEN i.project_dir || '/' || e.forked_from_session
            WHEN e.ts <= c.cut_ts THEN i.parent_native_id END,
       TRUE, v.payload_json
FROM _cc_event v
JOIN _cc_e e ON e.unit_key = v.unit_key AND e.line_no = v.line_no
JOIN _cc_info i ON i.unit_key = v.unit_key
LEFT JOIN _cc_cut c ON c.unit_key = v.unit_key
"""

_STAGE_TOOL_SQL = """
INSERT INTO stg.tool_call (unit_key, native_event_id, native_call_id, tool_name, args_json, result_at, has_result,
                           is_error, result_text, result_text_source, result_payload_json, result_native_event_id)
SELECT u.unit_key, 'L' || u.line_no || '.' || u.bi, u.call_id, u.tool_name, u.args_json, r.ts,
       r.unit_key IS NOT NULL, r.is_error, r.result_text,
       CASE WHEN r.result_text IS NOT NULL THEN 'transcript' END, r.payload_json,
       'L' || r.line_no || '.' || r.bi
FROM _cc_use u
LEFT JOIN _cc_result r ON r.unit_key = u.unit_key AND r.call_id = u.call_id AND r.n = u.n
"""

# One row per response. Each entry of a response restates its usage, and the
# last one is final (claim 17), so the last is the one read.
_STAGE_USAGE_SQL = """
INSERT INTO stg.usage (unit_key, native_usage_id, native_event_id, response_id, model_ref, usage_kind, usage_ts,
                       input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
WITH last AS (
    SELECT e.*, COALESCE(e.msg_id, 'L' || e.line_no) AS usage_id
    FROM _cc_e e WHERE e.ts IS NOT NULL AND e.type = 'assistant' AND e.usage IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY e.unit_key, COALESCE(e.msg_id, 'L' || e.line_no) ORDER BY e.line_no DESC) = 1
),
anchor AS (
    SELECT unit_key, ordinal, arg_min(native_event_id, sub_ordinal) AS native_event_id
    FROM stg.event GROUP BY unit_key, ordinal
)
SELECT l.unit_key, l.usage_id, a.native_event_id, l.msg_id, l.model, 'response', l.ts,
       TRY_CAST(json_extract_string(l.usage, '$.input_tokens') AS BIGINT),
       TRY_CAST(json_extract_string(l.usage, '$.output_tokens') AS BIGINT),
       TRY_CAST(json_extract_string(l.usage, '$.cache_read_input_tokens') AS BIGINT),
       COALESCE(TRY_CAST(json_extract_string(l.usage, '$.cache_creation_input_tokens') AS BIGINT),
                TRY_CAST(json_extract_string(l.usage, '$.cache_creation.ephemeral_5m_input_tokens') AS BIGINT)
                + TRY_CAST(json_extract_string(l.usage, '$.cache_creation.ephemeral_1h_input_tokens') AS BIGINT))
FROM last l LEFT JOIN anchor a ON a.unit_key = l.unit_key AND a.ordinal = l.line_no
"""

_STAGE_SESSION_SQL = """
INSERT INTO stg.session (unit_key, session_native_id, native_uuid, session_kind, is_fork, parent_native_id,
                         root_native_id, depth, spawn_call_native_id, agent_type, agent_description, title, surface,
                         app_version, git_branch, primary_workspace_path, first_event_at, last_event_at, line_count,
                         state_line_count, unparsed_line_count, source_present)
WITH stated AS (
    SELECT unit_key,
           COALESCE(arg_max(json_extract_string(j, '$.customTitle'), line_no) FILTER (WHERE type = 'custom-title'),
                    arg_max(json_extract_string(j, '$.aiTitle'), line_no) FILTER (WHERE type = 'ai-title')) AS title,
           arg_min(entrypoint, line_no) FILTER (WHERE entrypoint IS NOT NULL) AS surface,
           arg_min(version, line_no) FILTER (WHERE version IS NOT NULL) AS app_version,
           arg_min(git_branch, line_no) FILTER (WHERE git_branch IS NOT NULL) AS git_branch,
           arg_min(cwd, line_no) FILTER (WHERE cwd IS NOT NULL) AS first_cwd,
           min(ts) AS first_event_at, max(ts) AS last_event_at,
           count(*) FILTER (WHERE j IS NOT NULL AND ts IS NULL) AS state_lines,
           count(*) FILTER (WHERE j IS NULL) AS unparsed_lines,
           bool_or(forked_from_session IS NOT NULL) AS states_a_copy
    FROM _cc_e GROUP BY unit_key
)
SELECT i.unit_key, i.unit_id, i.stem,
       CASE WHEN i.is_agent THEN 'subagent' ELSE 'root' END,
       -- Absence means false inside a sidecar that is there; with no sidecar
       -- nothing is stated. A root is a fork when an entry says it was copied.
       CASE WHEN i.is_agent THEN CASE WHEN i.has_sidecar THEN COALESCE(i.sidecar_is_fork, FALSE) END
            WHEN s.states_a_copy THEN TRUE END,
       i.parent_native_id, i.root_native_id,
       CASE WHEN i.is_agent THEN i.spawn_depth ELSE 0 END,
       i.spawn_tool_use_id, i.agent_type, i.agent_description, s.title, s.surface, s.app_version, s.git_branch,
       s.first_cwd, s.first_event_at, s.last_event_at, i.line_count,
       COALESCE(s.state_lines, 0), COALESCE(s.unparsed_lines, 0), TRUE
FROM _cc_info i LEFT JOIN stated s ON s.unit_key = i.unit_key
"""

_STAGE_WORKSPACE_SQL = """
INSERT INTO stg.session_workspace (unit_key, ordinal, path, stated_by, git_branch, event_count, first_seen_at)
SELECT unit_key, CAST(row_number() OVER (PARTITION BY unit_key ORDER BY min(line_no)) - 1 AS INTEGER), cwd, 'cwd',
       arg_min(git_branch, line_no) FILTER (WHERE git_branch IS NOT NULL), count(*), min(ts)
FROM _cc_e WHERE ts IS NOT NULL AND cwd IS NOT NULL
GROUP BY unit_key, cwd
"""

_TEMP_TABLES = ("_cc_e", "_cc_block", "_cc_cut", "_cc_use", "_cc_result", "_cc_event")


class ClaudeCodeAdapter:
    harness = vocab.CLAUDE_CODE
    record_source = "claude_code_jsonl"
    extractor_version = 1

    def __init__(self, projects_dir: Path | str, *, machine: str):
        self.projects_dir = Path(projects_dir)
        self.machine = machine

    def _path(self, unit_id: str) -> Path:
        return self.projects_dir / f"{unit_id}.jsonl"

    @staticmethod
    def _sidecar(path: Path) -> Path:
        return path.with_name(path.stem + ".meta.json")

    def discover(self) -> list[Unit]:
        units = []
        if not self.projects_dir.is_dir():
            return units
        for path in sorted(self.projects_dir.rglob("*.jsonl")):
            rel = path.relative_to(self.projects_dir).as_posix()
            is_root = rel.count("/") == 1
            is_agent = SUBAGENT_PATH_RE.search("/" + rel) is not None
            if not (is_root or is_agent):
                continue  # a workflow journal, or anything else that is not a transcript
            try:
                stat = path.stat()
            except OSError:
                continue  # removed while the tree was being walked
            fingerprint = f"{stat.st_size}:{stat.st_mtime_ns}"
            if is_agent:
                # An agent's sidecar states its depth and parent and can be
                # written after the transcript, so it is part of the unit.
                try:
                    side = self._sidecar(path).stat()
                    fingerprint += f"|{side.st_size}:{side.st_mtime_ns}"
                except OSError:
                    fingerprint += "|-"
            units.append(Unit(machine=self.machine, harness=self.harness, unit_kind=UNIT_KIND,
                              unit_id=rel[: -len(".jsonl")], locator=rel, size_bytes=stat.st_size,
                              fingerprint=fingerprint))
        return units

    def scanned(self) -> set[tuple[str, str]]:
        return {(self.machine, self.harness)}

    def _read(self, units: list[Unit]) -> tuple[pa.Table, pa.Table]:
        lines: list[dict] = []
        info: list[dict] = []
        for unit in units:
            path = self._path(unit.unit_id)
            parts = unit.unit_id.split("/")
            project_dir, root_uuid, stem = parts[0], parts[1], parts[-1]
            is_agent = len(parts) > 2
            count = 0
            with path.open("rb") as f:
                for line_no, raw in enumerate(f, 1):
                    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not text.strip():
                        continue
                    count += 1
                    lines.append({"unit_key": unit.unit_key, "line_no": line_no, "raw": text})
            row = {
                "unit_key": unit.unit_key, "unit_id": unit.unit_id, "project_dir": project_dir, "stem": stem,
                "is_agent": is_agent, "line_count": count, "has_sidecar": False,
                "root_native_id": f"{project_dir}/{root_uuid}",
                "parent_native_id": f"{project_dir}/{root_uuid}" if is_agent else None,
                "agent_type": None, "agent_description": None, "spawn_depth": None, "spawn_tool_use_id": None,
                "sidecar_is_fork": None,
            }
            sidecar = self._sidecar(path)
            if is_agent and sidecar.exists():
                stated = json.loads(sidecar.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(stated, dict):
                    raise ValueError(f"sidecar of {unit.unit_id} is not a JSON object")
                depth = stated.get("spawnDepth")
                parent_agent = stated.get("parentAgentId")
                row.update(
                    has_sidecar=True, agent_type=_text(stated.get("agentType")),
                    agent_description=_text(stated.get("description")),
                    spawn_depth=depth if isinstance(depth, int) and not isinstance(depth, bool) else None,
                    spawn_tool_use_id=_text(stated.get("toolUseId")),
                    sidecar_is_fork=stated.get("isFork") if isinstance(stated.get("isFork"), bool) else None,
                )
                if isinstance(parent_agent, str) and parent_agent:
                    # Nested agents are flat siblings in one directory.
                    row["parent_native_id"] = "/".join([*parts[:-1], f"agent-{parent_agent}"])
            info.append(row)
        return pa.Table.from_pylist(lines, schema=_LINES), pa.Table.from_pylist(info, schema=_INFO)

    def stage(self, conn, units: list[Unit], *, include_thinking: bool) -> None:
        lines, info = self._read(units)
        with registered(conn, "_cc_line", lines), registered(conn, "_cc_info", info):
            conn.execute(_ENTRY_SQL)
            conn.execute(_BLOCK_SQL)
            conn.execute(_CUT_SQL)
            conn.execute(_USE_SQL)
            conn.execute(_RESULT_SQL)
            conn.execute(_EVENT_SQL.replace("{include_thinking}", "TRUE" if include_thinking else "FALSE"))
            conn.execute(_LEFTOVER_SQL)
            conn.execute(_STAGE_EVENT_SQL)
            conn.execute(_STAGE_TOOL_SQL)
            conn.execute(_STAGE_USAGE_SQL)
            conn.execute(_STAGE_SESSION_SQL)
            conn.execute(_STAGE_WORKSPACE_SQL)
            # Reached only when every statement ran; a failure rolls the
            # batch back, and the temp tables with it.
            for table in _TEMP_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None
