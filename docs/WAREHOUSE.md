# The warehouse: one star schema for Claude Code and Antigravity

last updated: 2026-11-23

> **Status: EXPERIMENTAL, built, on the branch `feat/warehouse-v2`.** This is
> the only warehouse. The v1 star schema, its ETL, its audit and its guide
> were removed on 2026-11-23 on the owner's decision ("v2 replaces v1. v1 is
> gone."). The command and the schema are outside semver until declared
> stable. It has been built from one machine's data only.

Code: `src/ccutils/warehouse/`. Commands: `ccutils lake`, `ccutils warehouse
build`. The DDL is the ground truth for columns (`warehouse/ddl.py`); this
document says why each object exists and how the pipeline keeps it right.

## What was measured before anything was drawn

No harness was to be modelled alone (`docs/UNIFIED_ANALYSIS_PLAN.md`). Both
were measured on one machine on 2026-11-23, Claude Code from the raw
transcripts and Antigravity from the lake's decoded tree. The scripts are in
the local-only `internal/unified_analysis_2026-11-23/`, and the counts with
their conditions are in `CHANGELOG.md` under "Unified analysis, first
machine". What they found is in the two contract documents as claims
(`docs/JSONL_CONTRACT.md` claims 14 to 18, `docs/ANTIGRAVITY_CONTRACT.md`
claims 21 to 24). Not measured: the second machine. Every rate here is one
machine's, and the design rests only on what both harnesses state
structurally.

The correspondence, as it was settled:

| Concept | Claude Code | Antigravity | In the warehouse |
|---|---|---|---|
| Machine | not stated | a directory of the lake | part of every session's identity, read from the lake path for both harnesses |
| Unit of work | a transcript file, root or agent | a conversation, root or child | `dim_session`, one row each |
| Session identity | the file's place under the projects directory: neither the uuid nor the agent id is unique alone (JSONL claims 14, 15) | the conversation id (contract claim 2) | `session_key` over machine, harness and the native id |
| Subagent | a file under its parent; depth and parent agent in the sidecar | parent and depth stated by the child | stated parent, root and depth on `dim_session`; the edge is a view |
| Turn | `promptId` on user entries, carried by the entries after it (claim 16) | `execution_id` on every step (claim 21) | `turn_id` on every event; the turn is a view |
| Event | an entry, nearly always one content block | a step | `fact_event`, one row per stated unit, never split or merged |
| Model response | several entries sharing `message.id` | one response step, and the tool steps of its generation | `response_id` on events; usage is its own fact |
| Tool call | a `tool_use` block and a later `tool_result` | one step holding both | `fact_tool_call`, keyed on the call's event |
| Usage | per response, restated on each entry, final on the last (claim 17) | per step that states it (claim 22) | `fact_usage` |
| Inherited history | a fork's prefix, cut at its spawn call; `forkedFrom` on some root copies (claim 18) | a step names the conversation that owns it | `is_inherited` and the owner's native id on the event |
| Workspace | `cwd` per entry, no repository | workspaces with git root and remote | `dim_workspace` and `bridge_session_workspace` |
| Project | not stated | the repository's name (claim 20) | resolved in a view from every statement on the machine |
| What disappears | parent transcripts, while their agents' files stay (claim 15) | pruning, clearing in place | `source_present`; nothing is deleted because its source went away |

## Tiers and the form of the build

```
Tier 0  native stores      Claude Code JSONL + sidecars | Antigravity SQLite + brain files
Tier 1  lake (archive)     <base>/machine=<m>/<harness>/      per harness, native grain
        derived tree       <base>/machine=<m>/antigravity-decoded/
Tier 2  staging  stg.*     neutral shapes, one bounded batch of changed units, cleared per batch
Tier 3  dims and facts     read staging only, compute their own keys, merged with lineage
Tier 4  views              whatever depends on rows another unit holds, and rollups
etl.*   control            builds, steps, and one watermark row per source unit
```

**The warehouse is built from the lake and from nothing else.** Both
harnesses' own stores lose data: Antigravity prunes and empties
conversations, and Claude Code removes a session's transcript while its
agents' files stay (JSONL claim 15). So each has a lake source that archives
it, and the warehouse reads the archive. That is also what puts a second
machine's sessions in one warehouse: its `machine=<name>` directory is copied
into the base. One source per harness means one code path; reading Claude
Code in place as well would be a second one to keep right.

The unified layer is tables an ETL build writes, not views over the lake.
The reason is the reader: an agent given one DuckDB file, scoped to named
projects, cannot be handed a lake that spans the machine.

An adapter per harness turns its lake into the same `stg.*` tables and
nothing else (`warehouse/sources/`, which states the contract). Everything
after staging is harness-blind: one loader per table. Harness vocabulary
(tool categories, event kinds) is declared data (`warehouse/vocab.py`), not
logic in a loader.

- **Claude Code** (`ccutils lake claude_code`): every transcript line as
  bytes with its physical line number, each agent's sidecar, and what the
  lake run saw of each working directory's repository (below). A transcript
  that got shorter or was rewritten is superseded whole; lines are never
  carried forward one by one, which would leave a unit holding lines of two
  conversations.
- **Antigravity** (`ccutils lake antigravity --decode`): read through the
  `antigravity_*` views, which stay the one place that decides which
  archived row is a step and where its text was read from. A machine whose
  decoded tree is missing or older than the current format is skipped whole
  and named. Conversations are discovered from the index and from the lake
  manifest, because neither is complete (contract claim 24).

## Rules for adding to it

These decide where a new table, view or loader belongs. They were written
for the v1 schema after it broke each of them; this warehouse was born
conforming.

1. **A loader reads staging, never another table.** Not another fact, not a
   dimension consulted to resolve a key. Reading another fact creates a
   dependency that is invisible in the schema and enforced only by loader
   order. Extraction happens once, in the adapter that fills staging.
2. **A fact computes its own keys**, inline from the natural key, with the
   one formula in `warehouse/keys.py`. A fact may then reference a row that
   does not exist yet; that is declared (`ddl.RELATIONSHIPS`), not hidden.
3. **An object earns its existence by encoding something a consumer would
   get wrong**, never by saving a join. No view carries an `ORDER BY`.

And one that decides storage: **a value that depends on rows another unit
holds is a view, never a stored column.** A unit can load before the unit
that explains it (an agent before its parent, a session before the
conversation that states its repository), so a stored copy would depend on
load order. A session's project is the worked example.

## Identity and keys

Every key is an md5 over the whole identity, parts joined with a unit
separator and prefixed with the entity's name. One formula per key, in a
Python and a SQL form that a test holds equal (`warehouse/keys.py`).

| Key | Identity | Why not something shorter |
|---|---|---|
| `unit_key` | machine, harness, unit kind, unit id | the CDC watermark and the soft-delete scope |
| `session_key` | machine, harness, native session id | a Claude Code root session id is the transcript's path below the projects directory without its extension, an agent's is its file's; an agent id repeats under different parents and a session uuid can sit in two project directories |
| `event_key` | session, native event id | Claude Code: line number and block index, because an entry uuid repeats inside a file and across files. Antigravity: step index and creation second, because a revert re-uses indices |
| `turn_key` | session, stated turn id | the same `promptId` is carried into agent transcripts, the same execution id into forks |
| `tool_key` | harness, tool name | two harnesses name different tools alike |
| `model_key` | the stated model reference | Antigravity states an enum number until its generation metadata is decoded; that is its reference, prefixed with the harness |
| `workspace_key` | machine, path | one path means different checkouts on different machines |

`date_key` and `time_key` are the UTC integers the v1 schema uses.

## The star schema

No table declares a primary or foreign key. "Relationships without foreign
keys" below is what holds them instead.

### Dimensions

| Table | Grain | Type | What it settles |
|---|---|---|---|
| `dim_session` | a transcript or a conversation | 1, overwritten | identity across harnesses and machines; the stated tree (parent, root, depth, the call that spawned it); `source_present` and why a session has no events. No project column: see `semantic_session` |
| `dim_workspace` | a directory on a machine | 1 | one normalised path for a `cwd` and a workspace URI, and its class (home, temp, worktree) |
| `dim_tool` | a tool name in a harness | 1, recomputed for every row once per build | the shared category for tools that are named differently for the same act |
| `dim_model` | a stated model reference | 1, recomputed for every row once per build | provider and family parsed from the id, and which references are still enum numbers |
| `dim_date`, `dim_time` | a day, a minute | seeded | as in v1 |

### Bridge

`bridge_session_workspace`: one row per workspace a session states, with
what it states about it (git root, remote, repository slug, branch, how many
of its events ran there). A statement is stored where it is stated and never
copied onto the workspace, because two conversations can state different
remotes for one path and which one a dimension row kept would depend on load
order.

### Facts

| Table | Grain | Natural key | What it settles |
|---|---|---|---|
| `fact_event` | one thing a session's transcript states happened | `event_key` | one ordered timeline for both harnesses: kind, time, turn, response, text, thinking as its own column, where each text was read from, and whether the row is the session's own |
| `fact_tool_call` | one tool call with its result | `event_key` of the call | the call and its result as one row in both harnesses; `is_error` never NULL when a result exists; a result is paired to its call by occurrence order, since a call id repeats inside a transcript |
| `fact_usage` | one model response that states usage | `usage_key` | the final usage of a response, not its first restatement; uncached input, cache read and cache write as separate columns in both harnesses |

An entry or step is never split into rows the source does not state, and
never merged. A Claude Code thinking block is an event with thinking and no
text; an Antigravity response is one event with both. A Claude Code user
message is its text and image blocks together: `text` is the text blocks and
`payload_json` the image blocks as stated. A consumer reads the columns, and
`event_kind` says what the row is.

Event kinds are a small shared vocabulary (`warehouse/vocab.py`):
`user_message`, `assistant_message`, `thinking`, `tool_call`, `tool_result`
(only a result whose call the transcript does not hold), `system`,
`checkpoint`, `error`, `attachment`, `harness_event`, `other`. The native
type and subtype stay beside it on every row.

A Claude Code line that states no timestamp is not an event. Those lines
restate session state (title, mode, the last prompt) and are read into
`dim_session` or counted there as `state_line_count`. The rule is structural,
so an entry type that appears tomorrow with a timestamp becomes a
`harness_event` row instead of being ignored.

### Views

| View | What a query would get wrong without it |
|---|---|
| `semantic_workspace` | which project a directory belongs to. Claude Code states a directory and no repository, so the name is resolved from every statement any session on that machine made: the nearest stated git root at or above the path (named by its repository, else by its directory), then the worktree layout, then the directory's own name, with `project_source` saying which. A scratch directory has no project |
| `semantic_session` | a session's project: its workspace's, or for an agent that ran in a scratch directory its root session's |
| `semantic_turn` | where a turn starts and ends, what started it, and that inherited events are not its own |
| `semantic_project` | which machines and harnesses a project was worked on in |
| `etl.relationship_violations` | every reference that does not resolve, from the declared relationship list |

Not built yet and views by rule, because each depends on rows another unit
holds: which rows are copies of another session's history, a delegation with
its outcome, a background task.

## Relationships without foreign keys

A foreign key in DuckDB would reject a child loaded before its parent, and a
subagent's transcript is routinely loaded before or without its parent's.
The relationships are declared once as data (`ddl.RELATIONSHIPS`), each
either `required` or `optional`:

- **Required** means the parent row is written by the same batch from the
  same staging rows with the same key formula: an event's session, a tool
  call's event, a usage row's session. After every batch's merge and before
  its commit the build counts unresolved required references among the rows
  that batch wrote, and a non-zero count fails the batch and rolls it back.
- **Optional** means the parent may be in a unit that is not loaded, was
  pruned, or never existed on this machine: a session's parent and root, an
  event's owner, a turn started in another transcript. These are counted,
  never enforced, and joined with `LEFT JOIN`.
- `etl.relationship_violations` is generated from the same list, so the
  check a build runs and the query an auditor runs cannot drift apart.
- Natural-key uniqueness is asserted by the merge, which raises on a
  duplicate inbound key instead of collapsing it (the v1 rule).

## The CDC pipeline

Change is captured twice, and both times at two grains.

**Into the lake** (`parsers/lake.py`). A lake unit is skipped when the stat
of every file it reads and the source's lake format version are unchanged.
What the harness deleted is kept and marked; what it rewrote is superseded.

**Into the warehouse.** A source unit says whether anything has to be read at
all; a row's hash says what changed inside it.

1. **Discover.** Each adapter lists its units with a fingerprint. Claude
   Code: one unit per transcript, fingerprinted on what the lake last wrote
   for it and whether its source is gone. Antigravity: one unit per
   conversation per machine, fingerprinted on what the decoded tree was
   derived from, its format version, and the conversation's index row, so a
   retitled or re-parented conversation is a change. A fingerprint must not
   move when nothing did: the lake's own run status is not part of it.
2. **Plan.** Fingerprints are compared with `etl.source_unit`. A unit is
   `new`, `changed`, `reprocess` (the adapter's `extractor_version` or the
   thinking setting differs from what loaded it), `unchanged`, or `missing`
   (was loaded, no longer in the lake). A hash guards content and nothing
   derived from it, which is why the extractor version is part of the
   watermark: a widened reading reaches rows whose source never changed.
3. **Stage.** Units to load are cut into batches bounded by what they take in
   memory (an adapter can say; Claude Code reads it from the Parquet footer).
   A unit is staged whole, never a tail: both harnesses rewrite history.
4. **Merge.** Per table, one row per natural key, in one transaction per
   batch: update where `hash_diff` differs (which also revives a soft-deleted
   row), insert what is new, and soft-delete rows that belong to the batch's
   units (`unit_key`) and that the batch no longer produces. Dimensions
   shared across units (workspace, tool, model) are inserted and updated,
   never soft-deleted.
5. **Check and commit.** Required relationships, then the watermarks of the
   batch's units, then commit. A batch that fails is rolled back and retried
   one unit at a time, so one bad transcript costs one unit; the unit's
   watermark records the error and the next build tries it again. The retry
   is itself a row (`etl.build_step.status = 'retried'`), because a batch
   that only loads unit by unit is a defect a successful build would
   otherwise hide.
6. **Units that left the lake.** They keep every row. Three states are never
   conflated: `is_deleted` (this reading of the unit no longer produces the
   row; an Antigravity branch the user reverted ends up here),
   `source_present = false` (the harness dropped it and the archive kept
   it), and a unit marked `missing`.

Once per build, after the batches, `dim_tool` and `dim_model` re-derive
their columns for every row from the row's own name, so a change to the
vocabulary reaches tools no changed unit mentions.

Run metadata is `etl.build` (one invocation) and `etl.build_step` (one batch
step or table merge, with rows read, inserted, updated and soft-deleted, each
taken from the statement that did it). Every row carries `etl_build_id`,
`created_at` and `last_updated_at`, so "what changed since build X" is a
filter, and a build that found nothing new stages no unit and merges no
table. `tests/test_warehouse_cdc.py` holds that.

`ccutils warehouse build --archive` runs the lake for this machine first and
then builds, so one command reads only what changed at both stages.

## The repository read

A Claude Code transcript states a working directory and no repository, and
most sessions are started inside a repository, not at its root, so the
directory's name is the wrong project. Which repository a directory was in
can only be read on the machine that has it, and only while it is there. So
the Claude Code lake run looks, once per directory, and archives what it saw
(`workspace.parquet`). The warehouse reads the archived observation; it
never looks at a directory itself.

The directory comes from a transcript, which is untrusted input, so the look
(`parsers/claude_code/git_observe.py`) is built for that:

- Nothing is executed. No `git`, no subprocess: a repository's own
  configuration can make `git` run commands.
- Two files are read, by name, inside a directory named `.git`: `config` and
  `HEAD`.
- No symlink is followed, and a `.git` that is a file (a worktree, a
  submodule) is followed only when it points inside a directory named
  `.git`, so it cannot be aimed at some other file called `config`.
- Reads are bounded.
- A remote's user and password are dropped before anything is written: the
  config value is read as git reads it (quotes, escapes, a trailing
  comment), and a URL's user part runs to the last `@` before its path,
  since a password can hold one. A remote whose remainder is not a plain
  host or still holds an `@` (a `?` or `#` inside a password ends the host
  early), or a form with an `@` that is neither `user@host:path` nor a local
  path, is NULL, with its slug. Both harnesses' remotes go through the same
  rule (`keys.sanitize_remote_sql` shares the reader's patterns), and the
  Claude Code adapter applies it again to what the lake holds, since a lake
  row is carried forward as an older run wrote it.

`tests/test_git_observe.py` holds each. `--no-repo-read` turns the look off.
A directory with no repository gets no row, and an earlier observation of it
is carried forward: it was a repository when the lake last saw it.

## Reading it

Every statement here is bound against the DDL by
`tests/test_warehouse_recipes.py`, so a rename cannot leave it behind.

```sql
-- What the last build read, and what it changed.
SELECT status, units_discovered, units_new, units_changed, units_reprocess, units_unchanged, units_missing,
       units_loaded, units_failed, rows_inserted, rows_updated, rows_soft_deleted
FROM etl.build WHERE started_at = (SELECT max(started_at) FROM etl.build);

-- The rows a given build wrote or changed, per table. Every keyed table carries etl_build_id.
SELECT table_name, sum(rows_inserted) AS inserted, sum(rows_updated) AS updated, sum(rows_soft_deleted) AS soft_deleted
FROM etl.build_step
WHERE step_kind = 'merge' AND etl_build_id = (SELECT etl_build_id FROM etl.build WHERE started_at = (SELECT max(started_at) FROM etl.build))
GROUP BY table_name;

-- Units that could not be loaded, and batches that only loaded unit by unit.
SELECT harness, unit_id, error_message FROM etl.source_unit WHERE status = 'failed';
SELECT etl_build_id, batch_no, harness, error_message FROM etl.build_step WHERE status = 'retried';

-- Every reference that does not resolve. A required one here is a defect; an optional one is a
-- parent that is not loaded or was removed upstream.
SELECT child_table, child_column, parent_table, is_required, count(*) AS distinct_values, sum(child_rows) AS child_rows
FROM etl.relationship_violations GROUP BY ALL;

-- One project across harnesses and machines, and how each session's project was decided.
SELECT project_name, harness, machine, project_source, count(*) AS sessions
FROM semantic_session WHERE project_name IS NOT NULL GROUP BY ALL;

-- A session's own timeline: what happened, in order, with the turn each event belongs to.
SELECT e.ordinal, e.sub_ordinal, e.event_ts, e.event_kind, e.native_type, e.turn_id, e.text
FROM fact_event e
WHERE e.session_key = (SELECT session_key FROM dim_session WHERE NOT is_deleted LIMIT 1)
  AND NOT e.is_deleted AND e.is_inherited IS NOT TRUE;

-- A session's own tool calls by category, errors counted. is_inherited marks history another
-- session made; a soft-deleted row is one its unit no longer produces.
SELECT s.harness, t.tool_category, count(*) AS calls, count(*) FILTER (WHERE c.is_error) AS errors
FROM fact_tool_call c
JOIN dim_tool t ON t.tool_key = c.tool_key
JOIN dim_session s ON s.session_key = c.session_key
WHERE NOT c.is_deleted AND c.is_inherited IS NOT TRUE
GROUP BY ALL;

-- Usage per model. input_tokens is uncached input in both harnesses; thinking_tokens is stated
-- by Antigravity only, and model_name is NULL where the harness states an enum number.
SELECT s.harness, COALESCE(m.model_name, m.model_ref) AS model, count(*) AS responses,
       sum(u.input_tokens) AS input_tokens, sum(u.output_tokens) AS output_tokens,
       sum(u.cache_read_tokens) AS cache_read_tokens, sum(u.cache_write_tokens) AS cache_write_tokens
FROM fact_usage u
JOIN dim_session s ON s.session_key = u.session_key
LEFT JOIN dim_model m ON m.model_key = u.model_key
WHERE NOT u.is_deleted AND u.is_inherited IS NOT TRUE
GROUP BY ALL;

-- Turns of a session: what started each, and how much it took.
SELECT t.turn_id, t.started_at, t.ended_at, t.first_event_kind, t.user_message_count, t.tool_call_count
FROM semantic_turn t
WHERE t.session_key = (SELECT session_key FROM dim_session WHERE NOT is_deleted LIMIT 1) AND NOT t.is_inherited;

-- The subagents of a session, by what each child states. A parent that is not loaded leaves
-- parent_session_key pointing at no row, so join from the child.
SELECT c.session_native_id, c.depth, c.agent_type, c.spawn_call_native_id, p.session_native_id AS parent
FROM dim_session c LEFT JOIN dim_session p ON p.session_key = c.parent_session_key
WHERE c.session_kind = 'subagent' AND NOT c.is_deleted;
```

Three things a query gets wrong without being told:

- `is_deleted` and `is_inherited` are different filters and most questions
  need both. The first is a row this reading of the source no longer
  produces; the second is history another session made.
- A session's project is in `semantic_session`, not `dim_session`.
- `source_present = FALSE` is a session whose source is gone and whose rows
  are kept. It is not a deleted session.

## Privacy

- The lake and the warehouse are written under home-anchored directories,
  never the working directory, and are never tracked.
- `--no-thinking` is enforced in both adapters at staging, so thinking text
  never reaches a table, and the setting is part of each unit's watermark, so
  turning it on re-reads every unit instead of leaving old text behind. The
  lake keeps thinking text: it is the archive.
- A scoped build for handing over (named projects only) is not built. Until
  it is, a warehouse file spans every project on every machine in the lake
  and stays on the machine.
- The Antigravity adapter opens only the lake, never the data root, which
  holds OAuth tokens beside the transcripts.

## What the v1 warehouse had that this one does not yet

Removed with v1 on 2026-11-23 and not rebuilt. Each is recoverable from git
history; none is here in another form unless it says so.

- File operations and `dim_file`, plan revisions, diagnostics, system-event
  typed columns. The events are all in `fact_event` with their payloads;
  nothing types them.
- The delegation view with derived outcomes, and the view marking which rows
  are copies of another session's history. The stated edge is here
  (`dim_session.parent_session_key`, `spawn_call_native_id`); the derived
  parts are slice 5. A downstream project reads delegation data and has
  nothing to read until then.
- Prompt history and the auto-memory tables (`dim_prompt`, `dim_memory`,
  `bridge_memory_link`).
- `ccutils audit` and the generated reader's guide. What is here instead:
  `etl.relationship_violations`, and the queries in "Reading it".
- The `duckdb` and `json` conversion formats, and the JSON export.

## Slices

| Slice | State |
|---|---|
| 1. Keys, DDL, relationships, merge, CDC control | built 2026-11-23 |
| 2. Claude Code adapter | built 2026-11-23 |
| 3. Antigravity adapter, every machine in the lake | built 2026-11-23 |
| 4. `ccutils warehouse build`, the four views | built 2026-11-23 |
| 7. Claude Code as a lake source, the repository read, `lake all`, `--archive` | built 2026-11-23 |
| 5. Copies of another session's history as a view; delegation edge with outcome; background tasks | next |
| 6. Files touched and `dim_file`; commits | after 5 |
| 8. Scoped build, generated guide, an audit over this schema | after 5 |

## Decisions

Taken by the owner on 2026-11-23:

1. **v2 replaces v1, and v1 is gone.** Done the same day.
2. **Claude Code is archived into the machine lake**, by the CLI, with change
   capture. Done: `ccutils lake claude_code`, `ccutils lake all`,
   `ccutils warehouse build --archive`.
3. **A build may read a live repository to name a project, provided nothing
   unsafe.** Done as "The repository read" above.
4. **Antigravity is loaded into the one warehouse, and nothing more is owed
   for it alone.** Reverted branches are not loaded. The owner's words,
   clarified the same day: "we support loading it and nothing more", because
   what is wanted is a unified warehouse and nothing unified or
   Antigravity-specific existed for the change to break. So Antigravity gets
   no feature of its own: whatever comes next is built for both harnesses.
   A revert is still held by
   `tests/test_warehouse_antigravity.py::TestARevertedBranch`, because it is
   part of loading correctly: the new branch replaces the old under the same
   indices without merging, and rows of the abandoned branch that were
   already loaded stay, marked `is_deleted`. A warehouse built after a revert
   does not hold the abandoned branch; it survives in the lake.

## Known gaps

- Nothing here has met the second machine's data, and no new contract claim
  has a canary.
- A Claude Code session in a scratch directory under the temp dir has no
  project, and on the measured machine that is most root sessions (SDK and
  plugin runs). Rolling them up to the session that spawned them needs a
  stated link nobody has measured yet.
- The warehouse file is about the size of the transcripts it was built from
  (`du -h` on `warehouse.duckdb`): the bottom level is the whole thing, and a
  tool result is stored as its text and again as its typed payload, as the
  source states both.
- Staging a Claude Code transcript still needs memory in proportion to the
  largest transcript of a batch, and DuckDB does not spill it. The 3.3 GB agent
  transcript on the measured machine builds at the default limit and fails
  under a 16 GB cap: `_cc_e` holds each line's JSON and its block list (5.8 GB
  for it), and `_RESULT_SQL` runs two windows and a join over the full result
  blocks. Narrowing those as `_TURN_SQL` narrowed the turn is the next step.
  Typical transcripts are far below it: a 95 MB one stages in under 1 GB.
- Antigravity models are enum numbers until `gen_metadata` is decoded.
- A copy of history between two Claude Code root sessions is marked only
  where the entry states `forkedFrom`; everywhere else it is a row like any
  other until slice 5, so sums across a continuation count it twice.
- Claude Code state lines other than the title are counted, not read.
- The project skills under `.claude/skills/` (`etl-dev`, `query-warehouse`,
  `release`) still describe the v1 warehouse.
