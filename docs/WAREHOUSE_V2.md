# Warehouse 2.0: one star schema for Claude Code and Antigravity

last updated: 2026-11-23

> **Status: EXPERIMENTAL, the pipeline core and the Claude Code adapter are built.** The owner started this on
> 2026-11-23 ("implement our ETL for warehouse 2.0 that is agy+claude"), which
> is the unified phase `docs/UNIFIED_ANALYSIS_PLAN.md` planned. This document
> is that phase's schema proposal, the form of the build and the decisions
> for the owner. What is built is marked in "Slices"; everything else is
> design. The command and the schema are outside semver until declared
> stable, and the v1 star schema (`docs/STAR_SCHEMA.md`) is untouched.

Code: `src/ccutils/warehouse/`. Command: `ccutils warehouse build`. The DDL
is the ground truth for columns (`warehouse/ddl.py`); this document says why
each object exists and how the pipeline keeps it right.

## What was measured before anything was drawn

The plan's rule was that no harness is modelled alone. Both harnesses were
measured on one machine on 2026-11-23, Claude Code from the raw transcripts
and Antigravity from the lake's decoded tree. The scripts are in the
local-only `internal/unified_analysis_2026-11-23/`, and the counts with their
conditions are in `CHANGELOG.md` under "Unified analysis, first machine".
What they found is in the two contract documents as claims
(`docs/JSONL_CONTRACT.md` claims 14 to 18, `docs/ANTIGRAVITY_CONTRACT.md`
claims 21 to 23). Not measured: the second machine. Its Claude Code
transcripts and its lake are not on the machine this was written on, so every
rate here is one machine's and the design rests only on what both harnesses
state structurally.

The correspondence, as it was settled:

| Concept | Claude Code | Antigravity | In the warehouse |
|---|---|---|---|
| Machine | not stated | a directory of the lake | part of every session's identity; read from the lake path, or named by the build for a source read in place |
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

The unified layer is tables an ETL build writes, not views over the lake.
The reason is the reader: an agent given one DuckDB file and a guide, scoped
to named projects, cannot be handed a lake that spans the machine.

An adapter per harness turns its source into the same `stg.*` tables and
nothing else. Everything after staging is harness-blind: one loader per
table, reading staging only (`docs/ETL_ARCHITECTURE.md` rules 1 and 2).
Harness vocabulary (tool categories, event kinds) is declared data in the
adapter, not logic in a loader.

Claude Code is read in place from the projects directory for now, through
the same line relation (`unit, line_no, raw`) a Claude Code lake would give.
Antigravity is read from the lake's decoded tree through the
`antigravity_*` views, which stay the one place that decides which archived
row is a step and where its text was read from.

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
| `dim_session` | a transcript or a conversation | 1, overwritten | identity across harnesses and machines; the stated tree (parent, root, depth, the call that spawned it); `source_present` and why a session has no events |
| `dim_workspace` | a directory on a machine | 1 | one normalised path for a `cwd` and a workspace URI, and its class (home, temp, worktree) |
| `dim_tool` | a tool name in a harness | 1, recomputed | the shared category for tools that are named differently for the same act |
| `dim_model` | a stated model reference | 1, recomputed | provider and family parsed from the id, and which references are still enum numbers |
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
text; an Antigravity response is one event with both. A consumer reads the
columns, and `event_kind` says what the row is.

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
| `semantic_session` | a session's project. Claude Code states no repository, so the name is resolved from every statement on that machine: the session's own stated remote, a stated git root at or above its directory, the worktree layout, then the directory name, with `project_source` saying which |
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

Change is captured at two grains. A source unit says whether anything has to
be read at all; a row's hash says what changed inside it.

1. **Discover.** Each adapter lists its units with a fingerprint.
   Claude Code: one unit per transcript file, fingerprinted on the size and
   mtime of the file and of its sidecar, so an agent that grows under an
   unchanged parent is its own changed unit. Antigravity: one unit per
   conversation per machine, fingerprinted on what the decoded tree was
   derived from, its format version, and a hash of the conversation's index
   row, so a retitled or re-parented conversation is a change.
2. **Plan.** Fingerprints are compared with `etl.source_unit`. A unit is
   `new`, `changed`, `reprocess` (the adapter's `EXTRACTOR_VERSION` or the
   thinking setting differs from what loaded it), `unchanged`, or `missing`
   (was loaded, no longer discovered). A hash guards content and nothing
   derived from it, which is why the extractor version is part of the
   watermark: a widened reading reaches rows whose source never changed.
3. **Stage.** Units to load are cut into batches bounded by source bytes.
   A batch is staged whole: the unit's entire current content, not a tail.
   Antigravity mutates steps in place and Claude Code replays and rewrites,
   so an offset watermark would be wrong for both.
4. **Merge.** Per table, one row per natural key, in one transaction per
   batch: update where `hash_diff` differs (which also revives a soft-deleted
   row), insert what is new, and soft-delete rows that belong to the batch's
   units (`unit_key`) and that the batch no longer produces. Dimensions
   shared across units (workspace, tool, model) are inserted and updated,
   never soft-deleted.
5. **Check and commit.** Required relationships, then the watermarks of the
   batch's units, then commit. A batch that fails is rolled back and retried
   one unit at a time, so one bad transcript costs one unit; the unit's
   watermark records the error and the next build tries it again.
6. **Missing units.** A unit that is no longer discovered keeps every row.
   Its watermark and its `dim_session.source_present` say the source is
   gone. Three states are never conflated: `is_deleted` (this reading of the
   unit no longer produces the row), `source_present = false` (the harness
   dropped it and the archive kept it), and a unit marked `missing`.

Run metadata is `etl.build` (one invocation) and `etl.build_step` (one batch
step or table merge, with rows read, inserted, updated and soft-deleted, each
taken from the statement that did it). Every row carries `etl_build_id`,
`created_at` and `last_updated_at`, so "what changed since build X" is a
filter, and a build that found nothing new stages no unit and merges no
table. That is the gate from the v1 roadmap's incremental item, and
`tests/test_warehouse_cdc.py` holds it.

## Privacy

- The warehouse is written under the home-anchored output directory, never
  the working directory, and is never tracked.
- `--no-thinking` is enforced in both adapters at staging, so thinking text
  never reaches a table, and the setting is part of each unit's watermark, so
  turning it on re-reads every unit instead of leaving old text behind.
- A scoped build for handing over (named projects only) is not built. Until
  it is, a warehouse 2.0 file spans every project on every machine in the
  lake and stays on the machine.
- The Antigravity adapter opens only the lake, never the data root.

## Slices

| Slice | State |
|---|---|
| 1. Keys, DDL, relationships, merge, CDC control | built 2026-11-23 |
| 2. Claude Code adapter: sessions, workspaces, events, tool calls, usage | built 2026-11-23 |
| 3. Antigravity adapter over the decoded tree, every machine in the lake | next |
| 4. `ccutils warehouse build`, the three views | next |
| 5. Copies of another session's history as a view; delegation edge with outcome; background tasks | next |
| 6. Files touched and `dim_file`; commits | after 5 |
| 7. Claude Code as a lake source, so the build reads one lake for every machine | needs the owner's decision below |
| 8. Scoped build, generated guide, `ccutils audit` over the new schema | after 5 |

## Decisions for the owner

Each has a default the code already follows, chosen to be reversible.

1. **Does v2 replace the v1 star schema?** Default: v1 is left as it is and
   nothing of the 1.0.0 gate that only makes sense if v1 survives is
   started. Recommendation: freeze v1, move the guide, the audit and the
   query skill to v2 once slice 5 is validated on both machines, then delete
   v1 in one release.
2. **Is Claude Code archived into the machine lake?** Recommendation: yes,
   as slice 7. It is the only way the second machine's Claude Code sessions
   reach one warehouse, and JSONL claim 15 shows Claude Code removes parent
   transcripts, so "rebuild instead of migrate" loses history on every
   rebuild without an archive. Default until decided: read in place, this
   machine only.
3. **May a build read a live repository to name a Claude Code project?**
   A transcript states a directory and no repository, and most distinct
   working directories on the measured machine are inside a repository, not
   at its root, so the directory name is the wrong project for them.
   Default: no live read. The view resolves from what Antigravity states
   about the same paths, then from path rules, and says so in
   `project_source`. Recommendation: record the git root and the remote's
   repository name, credentials stripped, as a lake observation in slice 7.
4. **Reverted Antigravity branches.** The decoded tree holds the current
   branch; an abandoned branch survives as transcript lines and superseded
   units. Default: not loaded, stated here as a gap.

## Known gaps

- Antigravity models are enum numbers until `gen_metadata` is decoded.
- A copy of history between two Claude Code root sessions is marked only
  where the entry states `forkedFrom`; everywhere else it is a row like any
  other until slice 5, so sums across a continuation count it twice, as v1
  does for messages and usage.
- Claude Code state lines other than the title are counted, not read.
- Nothing here has met the second machine's data.
