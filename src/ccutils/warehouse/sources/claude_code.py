# path-privacy: skip-file -- references universal Claude Code data paths (not personal)
"""The Claude Code adapter: the lake's transcripts into staging, for every machine.

It reads the lake (`ccutils lake claude_code`), never Claude Code's own
directory. Claude Code removes transcripts (docs/JSONL_CONTRACT.md claim 15),
so only the archive can rebuild a warehouse, and only the lake carries
another machine's sessions and what was observed about its directories.

A unit is one transcript file, root or agent, and its id is the file's place
below the projects directory without the extension:

    <project-dir>/<session-uuid>
    <project-dir>/<session-uuid>/subagents/[<group>/...]agent-<id>

That is the whole identity. Neither part is unique alone: an agent id repeats
under different parents, and a session uuid can sit in two project
directories (claims 14 and 15). Every line of an agent's file carries the
PARENT's `sessionId`, so no embedded id is ever used.

The lake holds each line as bytes with its physical line number, and that
number is the event's identity, because an entry uuid repeats inside a file
and across files. What the adapter reads from an entry is named in
`_ENTRY_SQL`; every reading is a claim in docs/JSONL_CONTRACT.md.

What becomes an event is structural, not a list of entry types: a line that
states a timestamp. The lines that state none restate session state (title,
mode, last prompt) and are counted on the session.

Which repository a working directory was in is not stated by any transcript.
The lake run looked and archived what it saw (`workspace.parquet`); it is
read here beside the directory, and `stated_by` says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ccutils.parsers.claude_code import HARNESS as LAKE_HARNESS
from ccutils.parsers.claude_code import UNIT_KIND as LAKE_UNIT_KIND
from ccutils.parsers.claude_code import is_agent
from ccutils.parsers.lake import MACHINE_PREFIX, read_manifest
from ccutils.warehouse import keys, vocab
from ccutils.warehouse.cdc import Unit, registered

UNIT_KIND = "transcript"
# The most bytes of transcript lines handed to DuckDB in one record batch.
RAW_BATCH_BYTES = 8 * 1024 * 1024

_RAW = pa.schema([("unit_key", pa.string()), ("line_no", pa.int64()), ("raw", pa.large_binary())])
_INFO = pa.schema([
    ("unit_key", pa.string()), ("unit_id", pa.string()), ("project_dir", pa.string()), ("stem", pa.string()),
    ("is_agent", pa.bool_()), ("root_native_id", pa.string()), ("parent_native_id", pa.string()),
    ("source_present", pa.bool_()), ("has_sidecar", pa.bool_()), ("agent_type", pa.string()),
    ("agent_description", pa.string()), ("spawn_depth", pa.int32()), ("spawn_tool_use_id", pa.string()),
    ("sidecar_is_fork", pa.bool_()),
])
_OBSERVED = pa.schema([
    ("unit_key", pa.string()), ("path", pa.string()), ("git_root_path", pa.string()), ("git_remote", pa.string()),
    ("repo_slug", pa.string()), ("git_branch", pa.string()),
])

# One pass over the batch's lines: what each entry states, read once.
#
# Read once in the literal sense. Each JSON function holds a parse of its whole
# input vector (up to 2,048 lines) while the vector is projected, so the cost
# of this statement is the number of JSON functions times the bytes of a
# vector. With a function per field (22 of them) one 95 MB transcript needed
# more than 2 GB and a 3.3 GB one more than 100 GB. Every scalar is now one
# multi-path extraction, the two type checks a second, and `_bounded_batches`
# bounds the bytes of a vector.
_ENTRY_PATHS = (
    "$.type", "$.timestamp", "$.uuid", "$.parentUuid", "$.subtype", "$.promptId", "$.cwd", "$.gitBranch",
    "$.version", "$.entrypoint", "$.isMeta", "$.isCompactSummary", "$.message.id", "$.message.model",
    "$.forkedFrom.sessionId",
)


def _field(path: str) -> str:
    return f"f[{_ENTRY_PATHS.index(path) + 1}]"


_ENTRY_SQL = """
CREATE OR REPLACE TEMP TABLE _cc_e AS
WITH decoded AS (
    -- A line that is not UTF-8 decodes to NULL and is counted as unparsed.
    SELECT unit_key, line_no, try(decode(raw)) AS text FROM _cc_raw
),
parsed AS (
    SELECT unit_key, line_no,
           CASE WHEN json_valid(text) AND json_type(text) = 'OBJECT' THEN CAST(text AS JSON) END AS j
    FROM decoded
    WHERE text IS NULL OR NOT regexp_full_match(text, '\\s*')   -- a blank line is not a line of the transcript
),
read AS (
    SELECT unit_key, line_no, j,
           json_extract_string(j, [{paths}]) AS f,
           json_type(j, ['$.message.usage', '$.message.content']) AS ft
    FROM parsed
)
SELECT unit_key, line_no, j,
       {type} AS type,
       {ts} AS ts,
       {uuid} AS uuid,
       {parent} AS parent_uuid,
       {subtype} AS subtype,
       {prompt} AS prompt_id,
       CAST(NULL AS VARCHAR) AS turn_id,   -- _TURN_SQL
       CASE WHEN {cwd} = '/' THEN '/' ELSE NULLIF(rtrim({cwd}, '/'), '') END AS cwd,
       {branch} AS git_branch,
       {version} AS version,
       {entrypoint} AS entrypoint,
       COALESCE({meta} = 'true', FALSE) AS is_meta,
       COALESCE({compact} = 'true', FALSE) AS is_compact,
       {msg_id} AS msg_id,
       {model} AS model,
       CASE WHEN ft[1] = 'OBJECT' THEN json_extract(j, '$.message.usage') END AS usage,
       ft[2] AS content_type,
       -- The guard is inside the CASE: a filter beside it is applied after
       -- the extraction on DuckDB 2.0. The wildcard path and not a cast to
       -- JSON[], which held more memory; the path writes a null element as
       -- JSON null, mapped back to NULL as the cast did.
       CASE WHEN ft[2] = 'ARRAY'
            THEN list_transform(json_extract(j, '$.message.content[*]'),
                                lambda x: CASE WHEN x = 'null' THEN NULL ELSE x END) END AS blocks,
       {forked} AS forked_from_session
FROM read
"""
for _name, _path in {
    "type": "$.type", "uuid": "$.uuid", "parent": "$.parentUuid", "subtype": "$.subtype", "prompt": "$.promptId",
    "cwd": "$.cwd", "branch": "$.gitBranch", "version": "$.version", "entrypoint": "$.entrypoint",
    "meta": "$.isMeta", "compact": "$.isCompactSummary", "msg_id": "$.message.id", "model": "$.message.model",
    "forked": "$.forkedFrom.sessionId",
}.items():
    _ENTRY_SQL = _ENTRY_SQL.replace("{" + _name + "}", _field(_path))
_ENTRY_SQL = (_ENTRY_SQL.replace("{paths}", ", ".join(f"'{p}'" for p in _ENTRY_PATHS))
              .replace("{ts}", keys.utc_timestamp_sql(_field("$.timestamp"))))

# A user entry states the prompt that started its turn; the entries after it
# belong to that turn until the next one is stated (claim 16). A statement of
# its own so the window sees three narrow columns: over the whole entry row it
# held every line's JSON at once, more than 16 GB for one 3.3 GB transcript.
_TURN_SQL = """
UPDATE _cc_e SET turn_id = t.turn_id
FROM (
    SELECT unit_key, line_no, last_value(prompt_id IGNORE NULLS) OVER (
               PARTITION BY unit_key ORDER BY line_no ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS turn_id
    FROM _cc_e
) t
WHERE t.unit_key = _cc_e.unit_key AND t.line_no = _cc_e.line_no AND t.turn_id IS NOT NULL
"""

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
-- blocks together as one message at the first of them. The text is the
-- text blocks; the images, as stated and in order, are the payload.
SELECT e.unit_key, e.line_no,
       CASE WHEN e.content_type = 'ARRAY' THEN CAST(list_position(list_transform(
                e.blocks, lambda x: json_extract_string(x, '$.type') IN ('text', 'image')), TRUE) - 1 AS INTEGER)
            ELSE 0 END AS sub,
       CASE WHEN e.is_compact THEN 'checkpoint' ELSE 'user_message' END AS event_kind,
       CASE WHEN e.is_compact THEN 'compact_summary' END AS native_subtype, 'user' AS actor,
       CASE WHEN e.content_type = 'VARCHAR' THEN json_extract_string(e.j, '$.message.content')
            ELSE {entry_text} END AS text,
       NULL AS thinking_text, FALSE AS has_thinking,
       CAST(NULLIF(list_filter(e.blocks, lambda x: json_extract_string(x, '$.type') = 'image'), []) AS VARCHAR)
           AS payload_json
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
                         state_line_count, unparsed_line_count, source_present, is_pruned)
WITH stated AS (
    SELECT unit_key,
           COALESCE(arg_max(json_extract_string(j, '$.customTitle'), line_no) FILTER (WHERE type = 'custom-title'),
                    arg_max(json_extract_string(j, '$.aiTitle'), line_no) FILTER (WHERE type = 'ai-title')) AS title,
           arg_min(entrypoint, line_no) FILTER (WHERE entrypoint IS NOT NULL) AS surface,
           arg_min(version, line_no) FILTER (WHERE version IS NOT NULL) AS app_version,
           arg_min(git_branch, line_no) FILTER (WHERE git_branch IS NOT NULL) AS git_branch,
           arg_min(cwd, line_no) FILTER (WHERE cwd IS NOT NULL) AS first_cwd,
           min(ts) AS first_event_at, max(ts) AS last_event_at,
           count(*) AS lines,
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
       s.first_cwd, s.first_event_at, s.last_event_at, COALESCE(s.lines, 0),
       COALESCE(s.state_lines, 0), COALESCE(s.unparsed_lines, 0),
       -- False when Claude Code has removed the file and the lake kept it.
       i.source_present, NOT i.source_present
FROM _cc_info i LEFT JOIN stated s ON s.unit_key = i.unit_key
"""

# A directory is stated by the transcript (`cwd`); its repository is what the
# lake run saw there. The branch is the transcript's own, stated per entry.
# The remote is stripped again: a lake row written before the reader cut a
# URL's user part at its last @ is carried forward as it was, and its slug was
# read from what that left, so a remote that is dropped takes its slug along.
_STAGE_WORKSPACE_SQL = """
INSERT INTO stg.session_workspace (unit_key, ordinal, path, stated_by, git_root_path, repo_slug, git_remote,
                                   git_branch, event_count, first_seen_at)
WITH stated AS (
    SELECT unit_key, CAST(row_number() OVER (PARTITION BY unit_key ORDER BY min(line_no)) - 1 AS INTEGER) AS ordinal,
           cwd, arg_min(git_branch, line_no) FILTER (WHERE git_branch IS NOT NULL) AS git_branch,
           count(*) AS event_count, min(ts) AS first_seen_at
    FROM _cc_e WHERE ts IS NOT NULL AND cwd IS NOT NULL
    GROUP BY unit_key, cwd
),
observed AS (
    SELECT unit_key, CASE WHEN path = '/' THEN '/' ELSE NULLIF(rtrim(path, '/'), '') END AS path,
           any_value(git_root_path) AS git_root_path, any_value(repo_slug) AS repo_slug,
           any_value(git_remote) AS git_remote, any_value(git_branch) AS observed_branch
    FROM _cc_obs GROUP BY 1, 2
)
SELECT s.unit_key, s.ordinal, s.cwd,
       CASE WHEN o.path IS NOT NULL THEN 'cwd_and_lake_observation' ELSE 'cwd' END,
       CASE WHEN o.git_root_path = '/' THEN '/' ELSE NULLIF(rtrim(o.git_root_path, '/'), '') END,
       CASE WHEN o.git_remote IS NULL OR o.clean_remote IS NOT NULL THEN o.repo_slug END,
       o.clean_remote, COALESCE(s.git_branch, o.observed_branch), s.event_count, s.first_seen_at
FROM stated s LEFT JOIN (SELECT *, {clean} AS clean_remote FROM observed) o
    ON o.unit_key = s.unit_key AND o.path = s.cwd
""".replace("{clean}", keys.sanitize_remote_sql("git_remote"))

_TEMP_TABLES = ("_cc_e", "_cc_block", "_cc_cut", "_cc_use", "_cc_result", "_cc_event")


class ClaudeCodeAdapter:
    harness = vocab.CLAUDE_CODE
    record_source = "claude_code_jsonl"
    # 3: a user message's images are its payload (2026-12-05).
    # 4: a remote the lake holds is stripped again, to its last @ (2026-12-05).
    extractor_version = 4

    def __init__(self, lake_base: Path | str):
        self.lake_base = Path(lake_base)

    def _harness_dir(self, machine: str) -> Path:
        return self.lake_base / f"{MACHINE_PREFIX}{machine}" / LAKE_HARNESS

    def _machines(self) -> list[str]:
        if not self.lake_base.is_dir():
            return []
        return sorted(
            d.name[len(MACHINE_PREFIX):] for d in self.lake_base.glob(f"{MACHINE_PREFIX}*")
            if (d / LAKE_HARNESS / "_manifest.parquet").exists()
        )

    def scanned(self) -> set[tuple[str, str]]:
        return {(machine, self.harness) for machine in self._machines()}

    def discover(self) -> list[Unit]:
        units = []
        for machine in self._machines():
            harness_dir = self._harness_dir(machine)
            for row in read_manifest(harness_dir):
                directory = harness_dir / row["out_relpath"]
                if row["unit_kind"] != LAKE_UNIT_KIND or not (directory / "lines.parquet").exists():
                    continue  # never mirrored: the lake's own manifest holds the error
                # What the lake last wrote for the unit, and whether its
                # source is still there, are what decide its rows. The
                # manifest's status is not part of it: a unit goes from
                # `written` to `unchanged` on the next run with nothing new.
                fingerprint = "|".join(str(v) for v in (
                    row["fingerprint"], row["last_ingested_at"], row["lake_format_version"],
                    row["status"] == "source_missing"))
                units.append(Unit(machine=machine, harness=self.harness, unit_kind=UNIT_KIND, unit_id=row["unit_id"],
                                  store=row["store"], locator=row["out_relpath"], fingerprint=fingerprint))
        return units

    def size_bytes(self, unit: Unit) -> int:
        """What a unit's lines take in memory: their uncompressed size, read
        from the Parquet footer. The file's own size says little, since
        transcript text compresses many times over, and a batch is bounded by
        what it has to hold. Asked only for units a build will load."""
        path = self._harness_dir(unit.machine) / (unit.locator or "") / "lines.parquet"
        metadata = pq.ParquetFile(path).metadata
        return sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))

    def _read(self, units: list[Unit]) -> tuple[pa.Table, pa.Table, pa.Table]:
        lines: list[pa.Table] = []
        observed: list[pa.Table] = []
        info: list[dict] = []
        missing = {
            (machine, row["unit_id"]) for machine in {u.machine for u in units}
            for row in read_manifest(self._harness_dir(machine)) if row["status"] == "source_missing"
        }
        for unit in units:
            directory = self._harness_dir(unit.machine) / (unit.locator or "")
            table = pq.read_table(directory / "lines.parquet", columns=["line_no", "raw"])
            lines.append(table.append_column("unit_key", pa.array([unit.unit_key] * table.num_rows, pa.string()))
                         .select(["unit_key", "line_no", "raw"]).cast(_RAW))
            if (directory / "workspace.parquet").exists():
                seen = pq.read_table(directory / "workspace.parquet",
                                     columns=["path", "git_root_path", "git_remote", "repo_slug", "git_branch"])
                observed.append(seen.append_column("unit_key", pa.array([unit.unit_key] * seen.num_rows, pa.string()))
                                .select(_OBSERVED.names).cast(_OBSERVED))
            parts = unit.unit_id.split("/")
            project_dir, root_uuid, stem = parts[0], parts[1], parts[-1]
            agent = is_agent(unit.unit_id)
            row = {
                "unit_key": unit.unit_key, "unit_id": unit.unit_id, "project_dir": project_dir, "stem": stem,
                "is_agent": agent, "source_present": (unit.machine, unit.unit_id) not in missing,
                "has_sidecar": False, "root_native_id": f"{project_dir}/{root_uuid}",
                "parent_native_id": f"{project_dir}/{root_uuid}" if agent else None,
                "agent_type": None, "agent_description": None, "spawn_depth": None, "spawn_tool_use_id": None,
                "sidecar_is_fork": None,
            }
            sidecars = (pq.read_table(directory / "sidecar.parquet", columns=["content"]).to_pylist()
                        if (directory / "sidecar.parquet").exists() else [])
            if agent and sidecars:
                stated = json.loads(sidecars[0]["content"].decode("utf-8", errors="replace"))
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
        return (_bounded_batches(pa.concat_tables(lines), RAW_BATCH_BYTES) if lines else _RAW.empty_table(),
                pa.Table.from_pylist(info, schema=_INFO),
                pa.concat_tables(observed) if observed else _OBSERVED.empty_table())

    def stage(self, conn, units: list[Unit], *, include_thinking: bool) -> None:
        raw, info, observed = self._read(units)
        with registered(conn, "_cc_raw", raw), registered(conn, "_cc_info", info), \
                registered(conn, "_cc_obs", observed):
            conn.execute(_ENTRY_SQL)
            conn.execute(_TURN_SQL)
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


def _bounded_batches(table: pa.Table, max_bytes: int) -> pa.Table:
    """The same rows in order, in record batches of at most `max_bytes` of lines.

    DuckDB scans an Arrow table a record batch at a time, up to 2,048 rows per
    vector, and a JSON function holds a parse of its whole vector (see
    `_ENTRY_SQL`). A line larger than the bound is a batch of its own."""
    sizes = pc.binary_length(table.column("raw")).to_pylist()
    table = table.combine_chunks()
    batches: list[pa.RecordBatch] = []
    start = held = 0
    for i, size in enumerate(sizes):
        if i > start and held + (size or 0) > max_bytes:
            batches.extend(table.slice(start, i - start).to_batches())
            start, held = i, 0
        held += size or 0
    batches.extend(table.slice(start).to_batches())
    return pa.Table.from_batches(batches, schema=table.schema)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None
