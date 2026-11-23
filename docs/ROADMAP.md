# Roadmap and open items

Last updated: 2026-11-23

This is the one git-tracked status board. It consolidates what used to live
only in gitignored `internal/` notes: the release sequence, the next
concrete steps, and every known defect or open question that has been found
but not fixed. When a session ends, update this file, not a scratch note.

Detail that is deliberately not tracked (corpus measurements, per-session
logs, the external audit transcripts) stays under `internal/`. Where an item
below has a longer write-up there, the file is named so it can be found on a
machine that has it; nothing here depends on it.

## Vision: an agent can reconstruct what happened

Stated by the owner on 2026-11-20. Any agent (Claude, Gemini, another)
should be able to read this project's structured data and either replay a
session in full or, more often, go to whatever depth a question needs:
patterns across sessions, or what went wrong in one, or what happened in a
project over many days and across projects, written up as a report at the
level of detail the owner asks for. Asking an agent for that is easy. It
succeeds only if the data lets it go as granular as needed, with subagents
opening the actual code and commits of a repository when the question
reaches them.

That makes the reader an agent opening the data cold, and it sets what the
data owes that reader. Each line is a requirement new work is checked
against; where it stands is as of that date.

1. **Nothing is silently missing.** Every event of a session is a row, or
   its absence is stated with the reason (emptied by the app, pruned,
   truncated, not decoded). A NULL an agent cannot explain becomes a guess
   in its report. Standing: the Antigravity views name where each text was
   read and flag emptied and pruned rows; the undecoded parts are listed
   under "Antigravity lake: known gaps".
2. **Levels, each with a key into the next.** Project, conversation, turn,
   step, tool call or task, file, commit. An agent starts wide and narrows
   by key, never by re-reading everything. Standing: Antigravity has
   conversation, step, tool call and task. It has no project level, no
   turn level, no file level (paths are inside tool arguments) and no
   commit.
3. **The bottom level is the whole thing.** Full prompt, reply, thinking,
   tool arguments, tool output and log text are reachable by key, not a
   preview of them. Standing: yes where decoded; older tool calls' bodies
   and emptied steps' arguments are not.
4. **Trees are stated.** Which call started which subagent conversation and
   how it ended; which steps a fork inherited. Standing: the warehouse has
   `semantic_agent_delegations`. Antigravity states parent and depth per
   conversation and marks inherited steps, and does not tie a spawning call
   to its child.
5. **One project across harnesses and machines.** A project worked on in
   Claude Code and in Antigravity, on two machines, is one thing to ask
   about. Standing, 2026-11-20: done for Antigravity across machines. The
   lake is one base with a `machine=<name>` directory per machine, every
   view carries `machine`, and `antigravity_conversations.project` is the
   repository's name (contract claim 20). Both machines' lakes sit in the
   Linux machine's base, and the owner's example repository reads as one
   project there. The name is the key because the owner keeps several
   remotes (a LAN git server, GitHub, usually both, sometimes only one) and
   checks repositories out at different paths per machine, so the path,
   the remote and the `owner/repo` all differ and only the name agrees.
   Not done: Claude Code. Its warehouse has no machine and no such key, so
   the same repository's Claude Code sessions and Antigravity conversations
   on one machine still cannot be asked about together. What that takes,
   from looking at that repository on the Linux machine: a Claude Code
   transcript states `cwd` and a branch and no remote, so the name has to
   come from the directory, and the repository's work is spread over
   several transcript directories (the repository itself, a subdirectory,
   worktrees under `.claude/worktrees/`, scratch directories under the
   temp dir) that must roll up to it. Phase 3 (harness identity) is where
   it lands, on the same two things: a machine directory and `project`.
6. **Tied to the code.** The files a session read and changed, and the
   commits it made, with enough to check out that commit. Standing: the
   warehouse has file operations and the branch; neither side has commits.
7. **Self-describing.** A guide generated from the data it sits beside:
   grains, keys, joins, coverage, known gaps. Standing: `ccutils guide`
   does this for the warehouse; the Antigravity views have nothing.
8. **Scoped when handed over.** An agent gets the named projects and
   nothing else (the rule in `CLAUDE.md`); the vision does not loosen it.

How the remaining requirements get met is not decided here. The owner's
direction, the same day: the harnesses are not to be built in isolation, a
unified analysis of both comes first, and the schema that comes out of it
can be net new. The plan for that phase, what waits for it and what does
not, is `docs/UNIFIED_ANALYSIS_PLAN.md`. Until it has run, the levels both
harnesses have to share (turns, files, commits, delegations, a guide) are
not added to either side alone.

## Where things stand

- **Released:** 0.20.1, tagged 2026-08-28.
- **In progress toward 1.0.0 (resumed 2026-10-09).** All eight numbered
  steps landed, plus all four merges decided on 2026-09-10:
  `fact_tool_calls` (uses + results + chain steps + errors in one table),
  the summary and session-file bridge as views, delegations as a view with
  `--embed` retired, and (the fourth) the five thin entry facts as
  `fact_entry_events`. The five plain-join views are deleted too.
- **More landed on 2026-10-13 than the gate list expected.** Found while
  checking a one-project audit, each traced to the raw transcripts first:
  `fact_tool_calls` and `fact_file_operations` are keyed on the session and
  the call, so a replayed call is its own row; `semantic_tool_call_replay`
  marks the copies; `dim_session.fork_cut_timestamp` stores where a fork's
  own history starts, and every per-session fact and view that describes a
  fork reads only what came after it; a delegation finds its child through
  the spawned agent's sidecar; `semantic_sessions` and
  `semantic_cost_analysis` are deleted. `docs/JSONL_CONTRACT.md` gained
  claims 11 and 12, each with a canary. Two of these are schema changes, so
  every existing warehouse is refused and rebuilt. The test suite is about
  three times faster and no longer reads the developer's real prompt
  history.
- **What is left is the gate, and it now carries more.** The last
  full-corpus build and audit were on 2026-09-10, before the two table
  merges of 2026-10-09 and everything of 2026-10-13. Since then the work
  has been checked on one-project builds, and at the end of 2026-10-13 on a
  chosen cross-project sample: five projects, three root sessions each with
  their agent transcripts, picked to hold a fork, a payload-less nested
  launch, a root session that replays another, a Glob call in a parent
  session, a bridge event, a user-stopped agent, a worktree, an API error,
  a compaction and a plan. On it every call has exactly one row that is not
  a replay, the two facts agree on every call, no delegation is its own
  child, every fork's summary equals its usage after the cut, and the audit reports only two columns that sample never fills.
  Not exercised by it: a fork that inherited system events (none of the
  sample's forks did), and anything that only shows at scale. The
  full-corpus build in step 5 is still the first time any of this meets the
  whole corpus. Version is still 0.20.1;
  the tag waits on the list under "Next session".
- **A second harness, Tier 1 only (2026-09-22).** `ccutils lake
  antigravity` mirrors Google Antigravity's native store (SQLite files of
  protobuf blobs, brain files, encrypted legacy files) byte-for-byte into a
  Parquet archive under the home-anchored lake root (`default_lake_root()`),
  through a harness-generic lake runner. EXPERIMENTAL and outside semver:
  the command and the lake layout may change before they are declared
  stable. No warehouse change. Where this goes next: "Harnesses beyond
  Claude Code" below. Design: `docs/HARNESS_ARCHITECTURE.md`; store map and
  measured claims: `docs/ANTIGRAVITY_CONTRACT.md`.
- **Done and closed:** the JSONL contract doc (`docs/JSONL_CONTRACT.md`), the
  test audit, the CLI defect walk, the CLI restructure, every stated sidecar
  field, delegation outcomes, and the history-scoping leak. Their write-ups
  are in `CHANGELOG.md` under 0.19.1 through 0.20.1.

## Next session

**Warehouse 2.0 is where the work is** (`docs/WAREHOUSE_V2.md`). The owner
started it on 2026-11-23 ("implement our ETL for warehouse 2.0 that is
agy+claude", with no foreign keys), which is the unified phase
`docs/UNIFIED_ANALYSIS_PLAN.md` planned. Built that day, on the branch
`feat/warehouse-v2` and not merged: the measurement of both harnesses on one
machine, the schema, the unit-grain and row-grain CDC pipeline, an adapter
for each harness, four views and `ccutils warehouse build`. Next, in order:

1. **The owner's four decisions** in `docs/WAREHOUSE_V2.md`: whether v2
   replaces v1, whether Claude Code is archived into the machine lake,
   whether a build may read a live repository to name a Claude Code project,
   and what to do with reverted Antigravity branches. Each has a default the
   code follows.
2. **The second machine.** Nothing here has met its data. Decode its lake at
   the current format, bring its directory into one base, build, and run
   `internal/unified_analysis_2026-11-23/check_warehouse.py`. Its Claude Code
   sessions cannot reach the warehouse until decision 2 is taken.
3. **Slice 5**: which rows are copies of another session's history, the
   delegation edge with its outcome, and background tasks, each as a view.
4. **The acceptance test** the plan asks for: fixed questions about one
   repository, answered from git history and the raw transcripts first.

Nothing below that only makes sense if the v1 schema survives should be
started before decision 1. The archive keeps running by hand on both
machines.

**From the 2026-11-13 test audit, before anything below.** Fixes and
deletions landed (CHANGELOG, Unreleased); what is left:

- **Backfills, planned for next session.** Make the `dim_model` and
  `dim_tool` backfills recompute every row each run instead of only rows
  marked `unknown`, so a newer ccutils re-derives an existing warehouse's
  categories (a tool re-mapped from one category to another never updates
  today), and rewrite their two tests around that.
- **Rewrites.** The audit's REWRITE verdicts: chiefly the agent fixtures
  that give an agent its own `sessionId` (depth recompute, sidecar
  type/description), the Antigravity snapshot test (needs a fixture in WAL
  mode at rest; bypassing the snapshot leaves the suite green), the CSP
  directive set, `-j` / `--batch-size` / json outputs asserted by content,
  absence-only tests without a load control, and `test_provenance`'s label
  test (delete once each label is confirmed written by the lake).
- **A `corpus` marker** for the real-corpus canaries (`test_jsonl_contract.py`,
  `test_antigravity_contract.py`'s `test_corpus_holds`, the archive tests in
  `test_typed_parser.py` and `test_dim_model_v15.py`), so they run on demand.
- **`.claude/skills/render-exports/SKILL.md`** should name
  `tests/test_html_pre_escaped_channels.py` among the tests that hold the
  HTML security model (the sandbox could not write it).

Resume in this order. Each item was designed and its reads done on
2026-09-10; nothing below is open-ended.

1. **Step 4 committed on a green suite. DONE 2026-10-13.**
   `uv run pytest tests/ --confcutdir=tests` passed on the view deletion
   with the live-API test the only skip, and the deletion is committed. A
   one-project build was audited the same day: `ccutils audit` exits 1 on
   five column findings and nothing else. Never filled:
   `dim_session.stopped_by_user`, `fact_tool_calls.glob_num_files` and
   `glob_truncated`, `fact_system_events.bridge_url`. Single-valued:
   `fact_diagnostics.source`. Each was checked against that project's raw
   transcripts and sidecars, and the source states none of them there (its
   Glob calls are all inside agent transcripts, whose results carry no
   structured payload). So no build of this schema has exercised those four
   columns yet, and the last full-corpus audit on record (`CHANGELOG.md`,
   2026-09-10) predates steps 2 and 3. The gate build in step 5 is the
   first check of both. Next is the gate.
2. **Delegations become a view; `--embed` is retired. DONE 2026-10-09.**
   `fact_agent_delegations`, its populator, the completion pass,
   `run_post_session_reconciliation` and the `reconciliation` run kind are
   deleted. `semantic_agent_delegations` is a view over the Agent / Task
   rows of `fact_tool_calls`, joined to the child session and to
   `semantic_session_summary`. Stated and derived values are in separate
   columns, per "Agent rollup provenance" below, which this step brought
   forward from 1.3.0. `semantic_session_summary` gained
   `total_delegations`, `total_spawn_failures`, `max_child_depth` and
   `delegated_output_tokens`. `--embed`, `schemas/star/embeddings.py`,
   `fact_session_embeddings` and the `colbert` extra are gone. Verified on
   a one-project build of the real corpus against the 2026-09-18 warehouse
   of the same project: every value the old table held is in the view
   under its stated or derived name, on every delegation both hold; the
   record is in `CHANGELOG.md`. Still owed from this step:
   - The downstream consumer's queries. The view's columns changed
     (`docs/STAR_SCHEMA.md` lists what moved), and that repo was not
     touched from here.
   - Done 2026-10-09: the skills were brought in line. `new-fact`,
     `new-dimension` and `test-schema` are deleted (the dimension workflow
     is now `etl-dev/references/new-dimension.md`), `etl-dev` no longer
     repeats `CLAUDE.md`'s rules, and `tests/test_query_recipes.py` runs
     every SQL recipe in `query-warehouse` against the schema. That test
     will fail at step 4 on the recipes naming the views it deletes, which
     is the point.
   - The accepted cost, measured on the full corpus at the gate: how many
     synchronous delegations have a stated status and no agent transcript
     (the query is in `docs/STAR_SCHEMA.md`). It is zero on the
     one-project build.
   - Two readings of the step's text were settled by what the code already
     measured, and are the owner's to overrule. `spawn_failed` needs a
     stated error AND no agent id AND no status, not an error alone, so a
     launch that worked but named no agent is not counted as refused.
     `max_child_depth` is the deepest `spawn_depth` a directly spawned
     agent's sidecar states; it does not walk to descendants.
3. **Collapse the five thin entry facts. DONE 2026-10-09.**
   `fact_attachments`, `fact_meta_events`, `fact_queue_operations`,
   `fact_pr_links` and `fact_file_history_snapshots` are one table,
   `fact_entry_events(entry_id, entry_type, subtype, value_text,
   payload_json)`, written by one populator from a declared list of entry
   types. `semantic_session_summary`, `semantic_decisions`,
   and `fact_diagnostics` read it. Verified on a one-project build
   of the real corpus against the 2026-09-18 warehouse: every row of the
   five old tables is in the new one with the same values; the record is in
   `CHANGELOG.md`. The table also gained `sequence_num` and
   `derived_timestamp`, because the meta entries state no time at all, and
   the permission-mode transition count and `semantic_decisions` now keep
   changes of mode, not every restatement. Left as it was on purpose: only the eight entry types the
   five tables took are ingested. Other top-level types exist in the corpus
   (`cost-state`, `ai-title`, `mode` and more), and taking one in is a
   decision for the source profile work, not a side effect of this.
4. **Delete the five plain-join views. DONE 2026-10-09.**
   `semantic_messages`, `semantic_file_operations`, `semantic_session_chains`,
   `semantic_plan_revisions` and `semantic_project_context` are gone, with
   their `TABLE_COVERAGE` entries; nothing is left marked `delete`, and a
   test fails if something is. The query-warehouse skill's routing table and
   recipes name the facts instead, with the joins the views saved written
   out once.
5. **Gate and tag.** One full-corpus build (about 15 minutes), `ccutils
   audit` clean, then `docs/STAR_SCHEMA.md` table list, `README.md`,
   `CHANGELOG.md` promoted from Unreleased, `pyproject.toml` and
   `PARSER_VERSION` to 1.0.0, tag `v1.0.0`. Bump approved by the owner
   on 2026-09-10.

Working notes: verify with a one-project subset build
(`ccutils --source --format duckdb -o <dir> -p ccutils`, about 70
seconds) and `ccutils audit -o <dir>`; the full corpus is for the final
gate only. The two scratch warehouses this note used to name
(`audit-calibration`, `audit-subset`) are not under the ccutils archive root
as of 2026-10-09, so there is nothing to delete after the tag. If the schema
changes again, subset builds must be rebuilt, not reopened.

## Release map

Sequence settled in a design interview on 2026-08-28. The destination is a
warehouse the owner and agents can query and trust, whose end artifact is
the DuckDB file plus a generated reader's guide, scoped per project and never
git-tracked.

| Release | Contents | Gate |
|---|---|---|
| **1.0.0** | The warehouse break (below) | **Next.** `ccutils audit --strict` exits clean on a fresh full-corpus build |
| 1.1.0 | Decomposition + incremental CDC; Bash-derived file operations, skill and slash-command invocations, hook and permission denials; `tool-results/` index (path, size, type, never bodies) | Derived rows carry `derived_from`; a second run performs zero upsert steps |
| 1.2.0 | `fact_commits` + attribution view; `ccutils report`; reader's guide extended; behavior analytics folded into the report | The report answers every question it declares |
| pause | Use the tool for a while before rewriting under it | |
| 1.3.0 | The ETL layer rewrite (`docs/ETL_ARCHITECTURE.md`) | Report-output diff: every changed answer explained |

Behind the rewrite, unscheduled: `fact_file_backups`, memory history
backfill, the Cowork `audit.jsonl` ingester, comprehensive `--private`
hardening.

Harnesses other than Claude Code run on their own track, below
("Harnesses beyond Claude Code"): phase 0 is built, phases 1 and 1b add no
DDL and can land any time, phases 2 to 4 ride on 1.3.0.

Semver binds from 1.0.0 onward. No major bump without the owner's permission.

## 1.0.0: the warehouse break

One interlocking change, so one release. Warehouses written before it cannot
be read after it; that is the whole point of the major bump.

Do these in order. Steps 1 through 8 are DONE (2026-09-10); their text is
kept so the ordering argument survives.

1. **Delete `src/ccutils/schemas/migrations/` and `tests/test_migrations.py`.**
   The runner has zero call sites. It is also why `etl.schema_version` has
   never had a row.
2. **Delete `_COLUMN_MIGRATIONS`, `_apply_column_migrations` and its backfills**
   in `schemas/star/schema.py`. Every column on that list is already in its
   table's CREATE (`TestCreateTableIsSelfSufficient` guards this). The sync
   test goes with the list.
3. **Delete `_repair_duplicate_natural_keys` and
   `tests/test_natural_key_repair_v15.py` in the same change as step 4.** The
   repair is the current safety net for warehouses built before the
   natural-key raise. Never delete it before the replacement lands.
4. **`create_star_schema` refuses a schema it did not write** and tells the
   user to rebuild. No compatibility views, no upgrade path.
5. **Move metadata and staging to an `etl` schema**: `etl.runs`,
   `etl.batch_runs`, `etl.steps`, `etl.versions`, `etl.schema_version`,
   `etl.table_coverage`, `etl.audit_exceptions`, `etl.log_entries`. The main
   schema then holds only dims, facts and semantic views. The md5
   `version_key` becomes a plain version string (`0.20.1/1`: ccutils version
   and business-rules version).
6. **Coverage layer.** `etl.table_coverage` records per table whether it is
   populated, a declared stub, or conditionally populated, and why. This
   replaces the stub list in
   `.claude/skills/query-warehouse/references/gotchas.md`, which two external
   auditors failed to find. The reader's guide carries the note on reasoning
   text: not ingested, and `has_thinking` counts a block whether or not the
   source kept its text (`docs/JSONL_CONTRACT.md` claim 5, corrected
   2026-10-09 from "not on disk").
7. **`ccutils audit`.** Three check families, walking `NATURAL_KEYS` rather
   than a hand-kept list:
   - Structural invariants: no join key on a populated fact is 100% NULL; no
     column is uniformly single-valued unless declared; every FK resolves;
     only declared stubs are empty; views return rows when their sources do;
     every declared natural key is unique; `fact_token_usage` has one row per
     `api_message_id`.
   - Ground-truth scoring: where some rows state a value that others derive
     (sync delegations state the token rollup that async ones derive), score
     the derivation on the stated rows.
   - Coverage reconciliation against `etl.table_coverage`, which is also the
     allowlist, so an accepted exception is reviewable data rather than a
     deleted check.
   Exits nonzero on any unallowlisted finding. Calibrate against a
   full-corpus build, then delete that build.
8. **Reader's guide v1**, generated from the coverage tables.

Then: bump `pyproject.toml`, `CHANGELOG.md` and `PARSER_VERSION` together;
tag `v1.0.0`.

## Harnesses beyond Claude Code

Design and principles: `docs/HARNESS_ARCHITECTURE.md` (PROPOSED). Antigravity's
store map and measured claims: `docs/ANTIGRAVITY_CONTRACT.md`. This section is
the schedule and the concrete next steps.

**Read with `docs/UNIFIED_ANALYSIS_PLAN.md` (2026-11-20).** Phases 2 to 4
below were scheduled to ride the 1.3.0 rewrite of the current schema. The
owner has since said the unified schema can be net new, and that a unified
analysis of both harnesses comes before any of it. The phases stay here as
the earlier plan and an input to that analysis; they are not the schedule
until its output says so.

The destination is one warehouse that answers the same questions about every
agent harness on the machine, without pretending they are the same thing. The
ordering argument: Tier 1 is per-harness and native, so a new harness can be
captured today without touching the warehouse; harness-neutrality belongs to
the shaped staging that 1.3.0 builds, so everything that reshapes facts waits
for it. Building phases 2 to 4 on today's `log_entries` staging would be
building the layer 1.3.0 replaces.

### Phase 0 -- the raw Antigravity lake. DONE 2026-09-22, EXPERIMENTAL

`ccutils lake antigravity` mirrors the native store into
`<lake_root>/antigravity/` byte for byte: every SQLite table of every
conversation, the summaries index, brain text files, each brain `.git`
history, media as inventory, legacy `.pb` and `implicit/*.pb` as ciphertext.
Nothing is decoded. `parsers/lake.py` is the harness-generic runner;
`parsers/antigravity/` is the first `LakeSource`.

Measured on the first real run: 469 units, 0 errors, 8.4s; second run 1.5s,
everything unchanged, 0 files rewritten; 752 MB; 54,001 step payloads
sha256-identical to the source; a traced run opened 13,327 paths under the
data root and none outside the allowlist.

Revised the same day after review (lake format 2), because the first cut
could lose data it had archived: a `.db` deleted beside a surviving brain
dir wiped every step, a deleted conversation's summaries row (its only
stated parent and depth) vanished, a deleted brain file vanished, `--store`
marked every other store missing, and a revert, which re-uses step indices
(contract claim 14), overwrote the earlier branch. Now every row carries
`source_present`; dropped rows and tables are carried forward marked absent;
a lost or re-created step supersedes; missing-unit detection covers only the
stores scanned; files open `O_NOFOLLOW`; and `brain/<id>/.git` is archived
as its own `brain_git` unit. Each fix was checked by breaking it and watching
its test fail, and replayed against a copy of the real CLI store (a deleted
conversation kept 1,780 steps, its summary row and a deleted brain file; a
revert superseded; the next run was all unchanged). Real run at format 2:
654 units, 0 errors, 22.8s; unchanged re-run 3.1s; 1.5 GB (780 MB of it git
history); 77,102 paths opened under the data root, none outside the
allowlist.

First run at the default lake root, 2026-10-09 (the earlier runs wrote
elsewhere and no lake was on disk): it lost the hub's summaries unit, because
app 2.21.1 had added a full-text index whose untyped columns the writer
assumed were blobs (contract claim 15). Fixed as lake format 3 and re-run
over the format 2 lake just written: 677 units, 0 errors, every row count
equal to the first run's plus the summaries unit, and the mixed-storage
columns' class counts equal to the source's.

Lake format 4, 2026-11-20, after the audit of a CLI-only machine
("Antigravity lake: known gaps" has what it found and what is still open).
Two ways the archive could lose what it held are closed. The manifest is
checkpointed after every unit that changes the lake, and a unit directory no
manifest lists is adopted (`unit_dirs`), because the only run on that machine
had been interrupted and the CLI then pruned conversations it wrote. And a
step the CLI empties in place keeps its full row (`schema.VERSION_KEYS`,
contract claim 16), because neither the idx set nor the creation time shows
that loss. The same bump names the `subagents/`, `swarm/` and task-inbox
brain files, which were `unclassified` and capped, and declares
`conversation_parents`. Checked by breaking each rule and watching its test
fail, and then on a copy of that machine's real lake before the real one;
the run's numbers are in `_runs.parquet` and `_manifest.parquet` there.

The command and the lake layout are outside semver until declared stable.
Declaring them stable is a decision for after phase 1, when a consumer exists.

### Phase 1 -- decode Antigravity. FIRST SLICE BUILT 2026-11-20, no DDL

The owner parked this on 2026-09-22 after the format 2 fix: start it later.
It waits on one decision, step 1's go-ahead to extract the schema from the
app's binary or to decode by field number instead. Everything else below is
settled.

The lake is opaque without this: everything interesting (text, thinking,
tool calls, tokens, models, timestamps) is inside protobuf blobs. The schema
is stated by the app's own binaries, so the decoder reads it rather than
hard-coding field numbers.

New on 2026-10-09, and relevant to the decision above: since app 2.21.1 the
hub's summaries database carries a full-text index holding each
conversation's user and agent text as plain chunks (contract claim 15), and
the lake now mirrors it. That is text without any decoding, for hub
conversations only, with completeness against the steps unmeasured. It does
not replace the decode (no tool calls, tokens or models), but it may be
enough for a first reading surface while the decision stays parked.

**Re-scoped on 2026-11-20 by an audit of the CLI store; not yet agreed in
detail with the owner.** Three things changed the plan below.

- *No one source is complete.* The database is the record of steps but has
  lost the body of every cleared step and never held a reverted branch. The
  brain transcript is plain JSON with text, thinking, tool calls and token
  counts, keeps most cleared bodies and every reverted branch, and omits a
  share of steps. The summaries index is the only record of a pruned
  conversation. A shaped layer reads all three and says which one each value
  came from.
- *Decoding by field number is evidenced.* Text, thinking, tool calls with
  their ids and arguments, exit codes, usage, model ids, parent, root, depth
  and the fork owner were read by field number and checked against the
  transcript over the whole store (`FINDINGS.md` sections 3 and 4). The
  app's descriptors would add names for a few enums. Step 1 below is
  therefore optional, and the recommendation is to skip it.
- *The grains are known.* A step is (conversation, idx, creation time),
  because a revert re-uses indices. A tool call and its result are one
  step, keyed on the step, never on the call id, which repeats within a
  conversation and across forks. Usage is one row per generation, and a
  step states its generation. Parent, depth and root are stated by the
  conversation itself and are read, never walked. A fork's replayed steps
  name their owner, which is this harness's `fork_cut_timestamp`.

The shaped tables, in the derived tree, at the grains of phase 2's `stg_*`
so they become the adapter's output at 1.3.0: `conversation`, `step`,
`transcript_line`, `message`, `tool_call` (call and result), `usage`,
`delegation` (keyed from the child, whose side is complete),
`agent_message`, `background_task`, `artifact_version`, `media_ref`,
`prompt_history`, and Antigravity-only `execution` (a turn and why it
ended) and `checkpoint`. Whatever depends on another conversation's rows
(a delegation's outcome, which steps are replays) is a view. Thinking text
is its own column. Swarm files stay lake-only until more than a handful of
conversations use them.

Order: the two lake fixes (done, lake format 4), a complete run and a
schedule, then the shaped layer from the plain-JSON and plain-column
sources, then the field-number decode for what those lack.

**Built 2026-11-20: `ccutils lake antigravity --decode`.** The derived tree
is `<lake_root>/antigravity-decoded/`, per conversation a `step.parquet`
and a `transcript_line.parquet`, with its own manifest and format version
(`shaped.SHAPED_FORMAT_VERSION`) and a DuckDB file of views. Decoding is by
field number (`parsers/antigravity/decode.py`, `shaped.py`); the owner
went with that route on 2026-11-20, so step 1 below is not needed and
stays only as the fallback if a field number moves. Each reading is
contract claim 17 or 18, measured over the whole store against the brain
transcript and held by `TestStepFieldReadings`. Views:
`antigravity_conversations`, `antigravity_steps`, `antigravity_tool_calls`,
`antigravity_usage`; `README.md` says what each one settles. Of the gates
below, the decode-failure one is met (a row with `decode_error`, counted in
the manifest) and the text-equals-transcript one is the canary; the
unknown-field walk is not built.

Still to build, in the order they unblock questions:

- `gen_metadata`: the model id string, time to first token, retry attempts,
  context window. Usage today comes from the step's own copy, which has the
  model only as an enum number.
- The typed tool payload: a command's exit code, file paths for reads and
  edits. Lost on a cleared step, so the kept fuller row matters here.
- `trajectory_metadata_blob`: the stated root conversation, workspace, git
  branch. `executor_metadata`: a turn and why it ended. Checkpoints.
- The brain files that are already JSON: agent-to-agent messages with read
  state, the `subagents/` records (child type and role), background tasks,
  artifact versions, media references, prompt history.
- A view of a delegation with its outcome, from the child's side.
- Unknown-field logging per message, as the drift canary for the field map.
- **Per-tool steps are tool calls, with their bodies not decoded.** Before
  tool calls moved into `GENERIC` (contract claim 11) each tool had its own
  step type. They are named (derived format 2) and, since they state the
  call in metadata `5.4` like a `GENERIC` step (claim 18), they are in
  `antigravity_tool_calls`, with their output read from the transcript.
  Their own bodies (the command, the path, the exit code) are unread. The
  Linux store holds none, so that is built against the Mac's lake, or from
  the old step a `GENERIC` step wraps.
- **What a NULL audit of the views found, Linux, 2026-11-20** (per column
  and step type; the counts are that day's):
  - 18,190 tool calls have no arguments: the app emptied the step before
    the lake read it. The model response's transcript line lists its calls
    with arguments, so they are recoverable by position (the transcript
    states no call id). Not built.
  - 23,447 of the 54,647 uncleared responses that state thinking tokens
    have no thinking text, in the database reading or the transcript. Not
    known whether it is elsewhere in the payload.
  - 21,181 uncleared responses have no text and no thinking because they
    are only tool calls. The response's own list of calls (body `20.7`) is
    not a column, so the link from a response to its calls is by order.
  - Status numbers 1 and 8 have no name: no transcript line states one for
    a step in either. 1 is seen on tool steps of live conversations.
  - 5 uncleared user inputs have no text: their body holds fields 4, 7 or
    9, 12, 13 and 18 and no text field. Unread.
  - 98 tool steps in status `ERROR` have no output. `error_details` (Step
    field 31) is not decoded.
  - 54 conversations exist only as an index row (`is_pruned` NULL: the lake
    never read them), and 29 archived ones have no steps.
  - `EPHEMERAL_MESSAGE` and `CONVERSATION_HISTORY` bodies are unread.
- **On the Mac the same audit, 2026-11-20:** about half of the older
  per-tool calls have no output, and exactly those have no transcript line
  (1,700 of 3,432 `VIEW_FILE`, 1,046 of 2,083 `RUN_COMMAND`), so their
  output is only in the undecoded body. 132 `ERROR_MESSAGE` steps state a
  tool call; they are in `antigravity_tool_calls` as errors with
  `error_text`. No other step of their conversation states the same call
  id (0 of 132), so each is the only record of its call and none is
  counted twice. 3 `BROWSER_SUBAGENT` steps state usage.
- **Background tasks: built** (`antigravity_tasks`, contract claim 19):
  the tool step that started one, `tasks/task-<idx>.log`, and the system
  message that reports its exit code. Left open: the outcome is parsed
  from the message's wording, which has no canary; a `schedule` task's
  ticks are not counted; whether the Mac's older `RUN_COMMAND` steps start
  tasks under the same tool name is what the claim's canary will say there.
- Step types the name map does not know are kept by number with a NULL
  name.

1. **Capture the schema into the lake.** Extract the `FileDescriptorSet` from
   the installed Go binary (rodata scan for `FileDescriptorProto` bytes, walk
   to each descriptor's end, keep the longest duplicate per name, check the
   dependency closure of `trajectory.proto`). Write it to
   `<lake_root>/antigravity/_schema/<app>-<version>/` with the manifest row
   that says which run captured it (archive-grade: it is what keeps old blobs
   decodable after the app updates). Never committed: it is extracted from a
   proprietary binary. **Open: the owner's go-ahead.** The first plan recorded
   that the owner had accepted this; asked on 2026-09-22, the owner was not
   sure what it entailed, so it is explained there and awaits a decision.
   The alternative is to decode by field number only and establish each
   field's meaning by measurement (the brain transcript states step names,
   claim 6), which touches nothing in the binary but states less.
2. **Add the `protobuf` dependency** and build a descriptor pool from the
   captured set; no generated code in the repo.
3. **Decode into a derived tree**, `<lake_root>/antigravity-decoded/`, never
   inside the archive's unit directories (decided 2026-09-22): a
   re-derivable cache mixed into the archive would ride along on unit swaps
   and supersedes, and re-deriving it would mean deleting inside the archive.
   It has its own format version and decodes, per unit: `steps.step_payload`
   (`gemini_coder.Step`), `gen_metadata.data`, `raw_summary`,
   `trajectory_metadata_blob`, `executor_metadata`, `parent_references`, and
   the annotation `.pbtxt`. Derived from raw plus the captured schema, so it
   is re-derivable and never replaces the mirror.
4. **Read both tool encodings** (contract claim 11): per-tool step types, and
   step 132 `GENERIC`, which wraps the old step as an `Any`.
5. **Keep bytes as bytes.** Inline images and the one ~97 MB prompt-snapshot
   row per conversation must not become base64 in JSON.
6. **`antigravity_*` DuckDB views over the decoded layer**, marked unstable:
   steps with names and times, tool calls joined to their results on the
   stated call id, token usage, models, subagents.

Gates: an unknown-field walk over the whole corpus finds 0 (the survey's
number on 2.6M fields); decoded planner text equals the brain transcript's
content for joined lines within the measured rate; a decode failure is
recorded in the manifest, never a silent NULL.

### Phase 1b -- the 27 encrypted legacy conversations. Opt-in, after phase 1

20 hub and 7 CLI conversations (Nov 2025 to May 2026) are in the old encrypted
`.pb` format; the lake archives the ciphertext. Community tools report
AES-128-CTR with the first 16 bytes as the nonce and the key in the macOS
Keychain item `Antigravity Safe Storage`; unverified here.

- Verify the scheme against the local files first: does the plaintext decode
  as a `gemini_coder.Trajectory` with 0 unknown fields?
- `--decrypt-legacy`, macOS only. The key is read at runtime (the OS prompts),
  never stored, never logged, and its absence fails loudly rather than
  skipping. The ciphertext stays in the lake.
- Output goes into the same per-conversation tables with `record_source`
  `antigravity_legacy_pb`, so a decrypted conversation is queried like any
  other.
- Gate: each decrypted conversation's step count equals its summaries
  `step_count`, or the file is recorded as undecryptable with a reason.
- Fallback, only if decryption does not work: export through the running
  language server's local RPC. It needs the app running and a CSRF token from
  process arguments, so it is the second choice, not the first.

### Phase 2 -- harness-neutral staging. Rides 1.3.0

- Write the `stg_*` contract into `docs/ETL_ARCHITECTURE.md` as Tier 2's
  target: sessions, messages, tool calls, tool results, usage, delegations,
  artifacts, each carrying `harness`. Draft it from the measured shapes of at
  least two harnesses, ideally three with plain Gemini CLI, so it is not a
  generalization of one.
- Per-harness vocabulary maps, because facts encode Claude Code's today:
  `_AGENT_TOOL_NAMES`, `TOOL_CATEGORIES`, the `api_message_id` usage grain.
- **Claude Code becomes a `LakeSource`** (`ccutils lake claude_code`), its
  lake moves under `<lake_root>/claude_code/`, and staging reads the lake.
  That also makes true what `README.md` has claimed for a year: the warehouse
  can be rebuilt from Parquet without re-parsing JSONL. No code path does that
  today.
- Revise the `LakeSource` interface against that second real harness; it was
  designed against one and a test-only toy.
- Gate: a Claude Code warehouse rebuilt from the lake alone matches a build
  from JSONL, and both harnesses produce the same `stg_*` shapes.

### Phase 3 -- harness identity in the warehouse. Rides 1.3.0

- A `harness` column or dimension, and harness-namespaced keys in the
  key-formula module (a Claude Code `session_key` changes; that is a rebuild,
  not a migration).
- `record_source` carried from staging instead of `lineage_upsert`'s constant
  default. Of five allow-listed values, only two ever reach a row today.
- A per-harness parser version: one global `PARSER_VERSION` cannot say which
  contract wrote a row when two harnesses are in the file.
- A neutral project identity. Claude Code's project is the transcript
  directory; Antigravity states a workspace URI, a git root and a `project_id`
  named in `config/projects/*.json`.
- `dim_model` gains provider, and family comes from a structural parse of the
  stated id: the corpus holds `gemini-3.8-flash-tiered` and, through
  Antigravity, `claude-opus-4-6-thinking`.
- Gate: `ccutils audit` runs per harness and is clean; no key collides; no
  `record_source` is a constant.

### Phase 4 -- Antigravity populators. Rides 1.3.0

Neutral facts through the adapter: `PLANNER_RESPONSE` to messages and tool
calls; tool steps to results joined on the stated call id; `gen_metadata` to
usage; `INVOKE_SUBAGENT` plus the stated parent and depth to delegations;
brain artifacts, and later their `.git` snapshots, to plan revisions. Stated
values win: Antigravity states a command's exit code, where Claude Code's is
derived from output text.

Antigravity-only facts, which do not get forced into neutral columns:
checkpoints, agent-to-agent messages, forks and battle mode, browser
subagent.

Gate: audit clean per harness; delegation depth equals the stated
`nesting_depth` with no walking.

### Phase 5 -- render and privacy. After phase 4

HTML and markdown from neutral staging. `--no-thinking` must be wired and its
effect asserted on every new surface: Antigravity's thinking text is real,
and since 2026-09 so is a share of Claude Code's (`docs/JSONL_CONTRACT.md`
claim 5), so the flag is not a no-op that looks fine on either harness.
Anything built for a third party stays `include_thinking=False`.

### Further harnesses, unscheduled

Cowork's `audit.jsonl` (already on the list behind the rewrite), Claude.ai
exports (HTML-only today), plain Gemini CLI chats (`tmp/*/chats/*.json`,
found while surveying Antigravity). Each is a `LakeSource` plus a contract
doc; the third one is what proves the interface was not built around two.

## Known defects and open items

Found, verified against the code on 2026-09-10, not fixed. Grouped by where
they land.

### Fix at 1.0.0 or before

- **`fact_token_usage` reads a response's first entry, and the first
  understates output tokens.** Found 2026-11-23 (`docs/JSONL_CONTRACT.md`
  claim 17): each entry of a response restates its usage, and the last one
  is final. `etl/fact_token_usage.py` keeps the first by `sequence_num`.
  Measured on one machine's corpus, the first entries' output tokens sum to
  about four fifths of the last entries' (`CHANGELOG.md`, "Unified analysis,
  first machine"). Every v1 output-token and cost figure is low by that
  rule. Not fixed in v1: the fix is one `ORDER BY`, but it changes every
  number a consumer has seen, so it is the owner's call whether v1 gets it
  or is retired first. Warehouse 2.0 reads the last entry. Not verified
  against a v1 build: the measurement is from the raw transcripts, ordered
  by timestamp.
- **v1 keys an agent on `agent-<id>` and a session on its uuid, and neither
  is unique** (`docs/JSONL_CONTRACT.md` claims 14 and 15). Two agents that
  share an id under different parents are one `dim_session` row there.
  Warehouse 2.0 keys on the file's place. Not fixed in v1.

- **Thinking text reaches `dim_session.last_assistant_message` by default.**
  Found 2026-10-09 while correcting `docs/JSONL_CONTRACT.md` claim 5.
  `extract_text_from_content_json` defaults to including thinking, so a
  session whose last assistant entry is a thinking block that kept its text
  puts that text in `dim_session.last_assistant_message`. `--no-thinking`
  closes it, and the reader's guide states it. Left as is on purpose: the
  column stays on the machine and follows the flag. The other half of this
  finding (the Tier 2 facet inputs) went with the facet layer on 2026-11-13.

- **Replay is handled for tool calls and file operations only.** Done
  2026-10-13: both facts are keyed on `(session_id, tool_use_id)` so a
  copied call is its own row, and `semantic_tool_call_replay` marks the
  copies (`docs/JSONL_CONTRACT.md` claim 12, `docs/STAR_SCHEMA.md`). Every
  view that counts tool calls, file operations or delegations reads only
  the rows that are not replays. Left:
  - A fork's replayed prefix: done 2026-10-13 for the populated
    per-session facts and for the delegation views. The cut is stored once
    as `dim_session.fork_cut_timestamp` (the fork's own spawn call, from its
    sidecar and its own transcript) and the `dim_session` heuristics, `fact_plan_revisions`, and the derived
    figures of `semantic_agent_delegations` read only what came after it.
    Measured on two one-project builds before the change: about three
    quarters of forks' `derived_io_tokens` was their spawner's replayed
    usage, and every other child's figure was already its own.
  - A fork's message and token totals: done 2026-10-13. The message and
    token rollups of `semantic_session_summary` apply the cut, so the cost,
    sessions and behavior views that read it bill a fork for its own work
    and agree with its `F15` / `F30`. `semantic_token_usage` and
    `semantic_context_growth` keep a fork's inherited rows and mark them
    `in_fork_prefix`. The summary's event counts, its
    `permission_mode_transition_count` and `session_duration_seconds`, and
    `semantic_decisions` follow the cut too (done the same day): entries
    that state no time are placed by `derived_timestamp`, and a mode change
    is judged against the mode a fork inherited. Nothing a view reports
    about a fork is whole-transcript any more.
  - The populated facts are still not replay-aware for a copy between ROOT
    sessions: nothing states a cut there, and a populator cannot use the
    view's cross-session rule.
  - A copy between root sessions is marked by a rule (the session that ended
    first is the original). Two sessions that share a prefix and both
    continue do not say which came first; on the raw corpus that is two of
    the five clusters of root sessions that share calls. Accepted by the
    owner on 2026-10-13 as it stands, documented and not to be solved; see
    "Decisions that should not be relitigated".
  - Messages and token usage are the item below.
- **Continued sessions replay their history.** 706 `api_message_id`
  values recur across sessions in the same chain (1,403 rows), and the
  same is true of every replayed message and tool call. Nothing marks a
  replayed row, so per-project token sums double-count continuations.
  Belongs with 1.1.0 decomposition: a derived `is_replay` on the entry
  grain, computed from the chain, so aggregates can exclude it.
  Replay also happens inside a single file (measured 2026-09-18 on a
  320-session build of every non-temp project): 37 transcript uuids occur
  twice in the same session file, 1,036 to 4,017 lines apart, with identical
  timestamp and text (29 tool-result rows, 7 assistant, 1 meta; none typed
  by the user). So `(session_id, message_id)` is not unique either, and
  `is_replay` must be computed within a file as well as across a chain. The
  same build had 1,889 uuids spanning more than one session file (11
  sessions, 64 of them on typed messages).
- **`tests/test_fact_token_usage_v15.py` needs a grain oracle** asserting
  `count(*) = count(DISTINCT api_message_id)`. `lineage_upsert` cannot catch
  a grain regression there because the declared natural key is `entry_id`.
- **`TaskCreate` sits in the agent-rollup CASE** in `etl/fact_tool_calls.py`
  (nine branches). Its results carry no agent payload; it is the task-list
  tool. Harmless but misleading, and nothing asserts the extraction list and
  `_AGENT_TOOL_NAMES` agree.

### 1.1.0

- **Bash contributes nothing to file tracking.** `_FILE_TOOL_OPS` in
  `etl/fact_file_operations.py` covers the file tools only. In a repo whose
  house style reads and writes through the shell, that is most of the file
  activity. Inferred rows need a `derived_from` marker so they never mix
  with tool-level truth.
- **`fact_tool_input_params` is empty while `input_json` is fully
  populated.** Populate from staging or cull with the other stubs.
- **`tool-results/` sidecar files are unknown to the pipeline.** When a tool
  output is too large to inline, Claude Code writes the full result to
  `<project>/<session-uuid>/tool-results/<slug>.txt` and the transcript keeps
  a preview plus a dangling path. Index them (path, size, type, join on
  `tool_use_id` where the file is named by it); never ingest the bodies.
  Decide privacy, grain and retention before building.
- **CDC watermarks must consider the `subagents/` directory.** A parent
  transcript can be unchanged while its agent files grow, so a parent-only
  mtime/size check misses completions indefinitely.
- **`find_all_sessions` makes two full passes per file** and reads to EOF
  when `cwd` is absent. Correct, slow at corpus scale. Fold into one pass
  when discovery time matters.

### Behind the rewrite or conditional

- **DDL stubs.** `fact_content_blocks`, `fact_code_blocks`,
  `fact_entity_mentions`, `fact_tool_input_params`, `fact_facet_embeddings`
  have no populator; `fact_turn_durations` and `fact_stop_events` are
  subsumed by `fact_system_events`; `fact_tool_calls` by `fact_tool_uses` +
  `fact_tool_results`. Populate or cull each; the coverage layer records the
  decision.
- **Agent identity residue.** A handful of agent sessions carry a sidecar
  `agentType` yet land `agent_type IS NULL` (arithmetic on the corpus left
  roughly 42 unexplained). `fork` delegations are not distinguished from
  named subagents, and some delegations carry NULL `subagent_type`.
  Pre-2026 seven-hex agent ids can collide across parents; composite
  identity only if those sessions matter analytically.
- **Every `bridgeSessionId` target is absent from `dim_session` and the
  lake.** They point outside the ingested corpus entirely. Unexplained.
- **Temp-dir exclusion gap.** Sessions whose only entry type is `ai-title`
  never carry `cwd`, so `is_temp_dir_cwd` cannot exclude them. Root cause:
  `extract_session_metadata` prefilters lines on `"sessionId"`, so a line
  carrying `cwd` without it is never examined.
- **A third agent layout may exist upstream.** An external audit described
  sidechain transcripts at `tasks/*.output`. This pipeline knows
  `<uuid>/subagents/agent-*.jsonl` and `subagents/workflows/<wf-id>/`.
  Establish whether that layout is real before building against it.
- **`dim_session.first_user_message` and `last_assistant_message` may pick
  the wrong entry.** Measured 2026-09-18 for the Tier 2 facet inputs, which
  were built the same way: the last assistant entry is taken whether or not
  it carries text, so it is empty when a session ends on a tool call (11 of
  50 sampled sessions); the first user message is a slash-command wrapper in
  146 of 320 sessions and a paste longer than 800 characters in 73; and
  compaction summaries and tool results are user rows that the `is_meta`
  filter does not skip. Check the `dim_session` columns against those cases.
- **`--private` is best-effort on render formats only.** Known channels:
  message text, thinking, raw non-message entries, tool_use keys beyond the
  allowlist, list-form tool results, the batch search index, index and
  project-name surfaces, pasted foreign paths. Superseded in part by the
  scoping rule (a shared artifact is scoped by project, not scrubbed).
- **Behavior classifiers are untrustworthy.** Keyword `outcome` labels do not
  discriminate (sessions labeled `failure` committed cleanly about as often
  as `success`). Demote `outcome` to `keyword_outcome`, emit measured
  booleans (`had_clean_commit`, `ended_on_tool_error`) where the other
  per-session figures are, and decide whether `fact_agentic_runs` is
  materialized.

### 1.2.0: how agents consume the warehouse

Added 2026-09-10 at the owner's request. The primary consumer of ccutils
output is a Claude Code agent (or another agent), not a person at a SQL
prompt: the warehouse is a context database spanning projects, machines
and sessions. Explore, then decide, the best surfaces for that:

- **The reader's guide** (1.0.0 step 8) is the first piece: a generated
  markdown file beside the archive saying what this warehouse holds, what
  each table means, the join paths, and the questions it can answer, so an
  agent opening it cold does not have to reverse-engineer the schema.
- **Candidates to evaluate against real agent use:** a `ccutils report`
  that emits markdown answers to the declared questions (1.2.0); per-project
  markdown digests an agent can be pointed at; a skill or MCP-shaped query
  surface with the routing table and gotchas built in; templates a
  downstream repo can fill from `semantic_*` views. Measure by whether an
  agent given the surface answers a cross-session question correctly
  without hand-written SQL.
- **Constraints already decided:** output is scoped per project, never
  git-tracked, lives under the home-anchored archive directory; nothing is
  scrubbed after the fact.

### 1.2.0: commit attribution, as specified by a downstream consumer

Filed 2026-09-10 by a sibling research project that uses the warehouse as
evidence for "which session made this commit". Git cannot answer it: every
commit carries the same author, and commit trailers naming sessions are
out for public repos. The transcript is the only record, so the join lives
here and stays local.

- **`fact_commits` from transcripts alone.** One row per git commit
  invocation: session key (subagents included), tool use id, timestamp,
  subject, success, is_amend. Parse the command, do not grep: sessions
  commit as `git -c commit.gpgsign=false commit -F - <<'EOF'` with the
  subject on the heredoc's first line, so a naive match found 13 of about
  200 calls. Hash from the result when present (`-q` suppresses it). Flag
  pushes and force-pushes (`--force-with-lease` appears).
- **Optional `--git-repo <path>`.** Read that clone's reflog and log and
  bind each call to the hash it produced: subject match plus a small time
  window (author time at or just after the call; warehouse times are UTC,
  git's are local with offset). Reflog also yields amends, commits an amend
  replaced, and pushes no loaded transcript contains. An amended commit
  keeps its original author timestamp, so anchor on the last successful
  call that produced the landed hash, not the first.
- **Acceptance test with a known answer.** One day, one branch, 78 commits
  from 7 parallel sessions plus 19 subagent transcripts: per-session counts
  24/15/15/9/7/6/2, zero unattributed, zero double-claimed; one commit
  pushed by no loaded transcript, amended twice, then replaced on origin by
  a force-push. The consumer holds the fixture.
- **Depends on** the derived failure kind on tool calls (a hook-blocked
  commit must read as blocked, not as NULL).

### Open design questions

- **What to do about typed result columns that are NULL for much agent
  work.** `docs/JSONL_CONTRACT.md` claim 11 (2026-10-13) holds the fact, its
  corpus-wide measurement and its canary: a parent tool result always states
  `toolUseResult`, an agent one often does not, and
  `fact_tool_calls.result_payload_json` and the columns typed from it are
  NULL where it is missing. Nothing was changed in the schema or the
  populators. Open with the owner:
  - Whether to derive a value from `result_content_text` where the payload
    is missing, as `derived_exit_code` already does, in separate columns so
    stated and derived stay apart.
  - Whether `ccutils audit` or the reader's guide should report coverage
    (the share of results with a payload, by parent and agent), since the
    always-NULL check cannot see a column that parent rows fill.
  - Delegations: done 2026-10-13. `semantic_agent_delegations` and the
    `delegation_rollup` of `semantic_session_summary` read only calls a
    session made itself (`semantic_tool_call_replay`), and find the child
    from the spawned agent's sidecar when the payload names none
    (`docs/STAR_SCHEMA.md`). A first version re-attributed a copied call to
    its stated spawner; the key change made that unnecessary and it is
    gone, with `parent_link_source`. `tests/test_delegation_attribution.py`
    holds it in both load orders. The measurement behind it, on the raw
    corpus, counted per distinct call in a transcript: of 330 `Agent` calls
    inside agent transcripts that state no payload, 180 are background
    launches whose child a sidecar names with this agent as parent, 97 are
    a fork's copy of the call that created it, and 53 are calls an ancestor
    made; where a payload and a sidecar both name the child they agree on
    all 1,147 that have both. (An earlier count here, 354 and 204, was of
    result entries: a transcript can repeat one.) Verified on real rows in
    two one-project builds: one holds a forked delegation, the other 11
    payload-less nested launches, each resolved to the child whose sidecar
    states that session as its parent.
  - Not established: what decides presence inside one Claude Code version.
    The claim records the association with how the agent was spawned.
  A candidate for the source profile below, which is the general form of
  this.
- **A source profile: what each harness was asked for against what it gave.**
  Proposed 2026-10-09, not agreed. The claim 5 correction was a statement
  about the source frozen into prose and checked only by a test on one
  machine. The proposal is to measure the source's shape at run time, as
  counts of structure and never values: a declared list of what each parser
  reads, an observed profile of entry types, block kinds and field presence,
  and a view that sorts the two into asked-and-got, asked-and-missing,
  got-and-unasked, and declared-absent. The reader's guide and
  `ccutils audit` would read it. Open with the owner: the tier it is measured
  at, how undeclared key names are recorded without leaking data-bearing
  keys, whether an unasked arrival fails the audit, and whether it rides the
  1.0.0 break.
- **Whether to store reasoning text.** The rule "do not build a populator for
  it" rested on the text not being on disk. A minority of blocks carry it
  since Claude Code 2.1.257 (`docs/JSONL_CONTRACT.md` claim 5). Nothing
  ingests it today and the canary holds the "minority" reading; the decision
  is the owner's, and a column for it is a schema change, so it belongs with
  the 1.0.0 break or after it.
- **More than one harness.** What a project is across harnesses (Claude
  Code's transcript directory vs Antigravity's workspace URI, git root and
  `project_id`); whether `fact_messages` splits into neutral and
  harness-specific parts; how Antigravity forks and battle mode map; whether
  the lake archive should ever honour in-app deletions. Context in
  `docs/HARNESS_ARCHITECTURE.md`.

- **Agent rollup provenance: DECIDED 2026-09-10, BUILT 2026-10-09.**
  `fact_tool_calls` is the only home for the stated rollup (`status`,
  `totalDurationMs`, `totalTokens`, `totalToolUseCount`, `resolvedModel`).
  Every outcome value is derived from the agent's own transcript under a
  `derived_` name, in the view `semantic_agent_delegations`, so it cannot
  go stale or be skipped by one entry point. The view also carries the
  stated columns beside the derived ones, so a consumer does not have to
  join back for them; no column holds both. Known cost: synchronous
  delegations whose agent transcript was pruned have no derived outcome.
  It was planned for the 1.3.0 rewrite and landed with 1.0.0 step 2.
- **`recursive=` on `find_agent_sessions` is a documented no-op.** If a real
  depth selector is ever wanted, build it from the sidecar's stated
  `spawnDepth`.
- **Correction owed to `docs/ETL_ARCHITECTURE.md`**, to land with the item
  that touches it: the verification section names baseline assets that no
  longer exist and, by decision, will not be rebuilt. (The other one, about
  the reconciliation pass, was made on 2026-10-09 when the pass was removed.)

### Antigravity lake: known gaps

- **`antigravity_conversations` leaves out conversations the index does not
  list.** Found 2026-11-23 (contract claim 24): the view is built from the
  summaries index, so an archived conversation with no index row is absent
  from it while its steps are in `antigravity_steps`. The warehouse 2.0
  adapter discovers from the lake manifest as well. The view is not changed.

Found on 2026-11-20, auditing a machine that holds only the CLI store
(`agy` 1.5.13). Measurements and the scripts that produce them:
`internal/antigravity_audit_2026-11-20/` (local-only). Ordered by what can
lose data.

- **The CLI prunes old conversations, and nothing configures it.** The
  count on disk is capped; the oldest-modified conversation goes first, its
  brain directory with it, and subagent conversations take slots like roots.
  No settings key, flag or environment variable names a limit, and the
  vendor's docs state none. Contract claim 13 ("there is no retention
  setting ... conversations persist until deleted in the app") was measured
  on the hub and is false for the CLI. The summaries row outlives the
  conversation and is then its only trace. Consequence: the lake has to run
  on a schedule shorter than the window to keep everything. ccutils ships
  no scheduler; `README.md` shows a systemd user timer. Owner decision,
  2026-11-20: no schedule on either machine for now, and losing what the
  app prunes or empties between manual runs is acceptable. The timer
  installed on the Linux machine that day is disabled, its unit files left
  in place. Do not re-enable it or add one elsewhere without being asked.
- **Media is inventory only.** Generated images and video are recorded as
  path, size and hash. They are most of a brain directory by size, and a
  pruned conversation takes them with it. Open: archive the bytes,
  content-addressed by the hash already computed.
- **The installed version is not recorded on Linux.** `HUB_INFO_PLIST` is a
  macOS path, and the CLI's version is read from nowhere.
- **The contract still describes the hub corpus in places.** Claims 6, 13,
  14 and the new 16 carry the CLI correction. Still to rewrite for the CLI
  store: claim 9 (a parent's invoke step does not name every child), claim
  11 (three payload shapes, typed tool messages the majority), claim 15 (the
  CLI's index has the full-text tables, and there is no corpus canary), and
  the store map (no brain `.git`, no `.resolved` files, the new kinds). The
  list is section 8 of the audit's `FINDINGS.md`.
- **A top-level `brain/tempmediaStorage/` is not read.** A sibling of the
  conversation directories holding a few images; it matches no conversation
  id, so discovery notes it and skips it.
- **The prompt snapshot is not versioned.** One `gen_metadata` row per long
  conversation holds the whole prompt, and it appears to move to the newest
  generation. After a compaction the next snapshot's prompt is the shorter
  one and the lake keeps only that. Keeping each would store the prompt
  again on every run; unmeasured whether earlier rows shrink, and open
  whether to keep one per compaction.
- **Claim 13 and claim 16 have no corpus canary.** Pruning and clearing are
  held by fixture tests, not by a measurement that would go red if the CLI
  stopped doing either.

Found while building phase 0 (2026-09-22) or on the first default-root run
(2026-10-09), not fixed. None blocks the lake.
- **The lake has no self-check.** The manifest records what was written, and
  the contract canaries check the SOURCE, but nothing verifies the lake
  against the source after the fact the way `ccutils audit` checks the
  warehouse. A `lake --check` re-reading a sample of blobs and comparing
  sha256 would close it.
- **A kept path whose content changes is overwritten.** Carry-forward keys
  on the path, so a brain file rewritten in place (rather than deleted) keeps
  only its latest bytes in the current tree. The transcripts measured append;
  artifacts keep their revisions as `.resolved.N` files and in `.git`, which
  is archived. Revisit if a file kind turns out to be rewritten.
- **A `brain_git` unit is rewritten whole when one object lands.** Git
  objects are immutable, so an append-only unit would read only new ones;
  today an active conversation's repo (up to 223 MB) is re-read. And if the
  app ever runs `git gc`, the pruned loose objects would be carried forward
  beside the new pack (duplicates, not loss).
- **One lake, one data root.** Units are keyed by store, not by data root, so
  pointing `--source` at another machine's `.gemini` with the same lake root
  would mix the two archives. Refuse a root that differs from the last
  complete run, or key the lake by root.
- **The contract canaries read the app's live files with `immutable=1`**,
  which the contract itself says ignores the WAL and can read a torn page
  during a checkpoint: they measure checkpointed state only, and could flake
  while the app is writing. Reusing the lake's snapshot copy would fix both.
- **`implicit/*.pb` is archived without knowing what it is.** 46 encrypted
  files whose uuids match no conversation; the language server prunes them.
  Phase 1b may reveal them, or they stay a labelled unknown.
- **`antigravity-ide` duplicates 19 of the hub's legacy conversations.** It is
  ingested because it is the IDE app's live data-dir name, so it will hold
  real conversations if that app is used again; today it costs a second copy
  of 19 ciphertext files and their brain files.
- **Plain Gemini CLI chats are not ingested** (`tmp/*/chats/*.json`). A
  separate harness, found while surveying; listed under further harnesses.
- **One conversation's `cascade_id` is not its filename.** An empty database
  in the hub store carries an id found nowhere else on disk; the contract
  claim exempts empty files rather than explaining them.
- **The `.pb` encryption scheme is unverified here** -- community-reported
  only, and verifying it needs a Keychain credential. Phase 1b verifies
  before it decrypts.

### Environment and tooling

- `gh` fails with a TLS certificate error in the sandbox, so PR text on the
  remote is unverified from a session.
- The live-API smoke test needs a valid key in the `ccutils-anthropic`
  keychain entry; a 401 there is not a regression.
- `uv run` needs the sandbox disabled for its cache; calling the project
  venv directly (`.venv/bin/python -m pytest tests/ --confcutdir=tests`)
  runs inside it.
- Commits are signed through a 1Password agent whose socket is outside the
  sandbox, so `git commit` needs the sandbox off for that one command.
- **DuckDB and Python floors are 2.0 and 3.13 (decided 2026-11-13).** A
  1.5 floor with a 1.5 lock is how 2.0 emptied a Linux build while the
  suite stayed green; one supported DuckDB means the lock tests what a
  fresh install gets. No ceiling, deliberately: run the suite against a new
  DuckDB major before a release rather than pin it out.
- **Entry types a current Claude Code writes that no populator reads.** On
  one 2.1.323 session the lake holds `api-request`, `api-request-blob`,
  `api-request-shape`, `mode`, `atis-latch`, `session-owner`,
  `bridge-session`, `ai-title`, `file-history-delta` and `tools-used`
  entries; none reaches a fact (claim 9 says a new type is ignored
  silently, and claim 13 that the blobs are copies). The lake keeps them.
  Open: which of them states something a consumer would want, measured on
  the raw transcripts before any populator is written.

## What the test suite cannot see

Stated once so green is read correctly:

- **Corpus scale.** Fixtures are kilobytes; the corpus is gigabytes. Every
  structural bug this project has shipped was found by querying a real
  full-corpus build and asking whether the numbers were plausible. Re-run
  that after any ETL change (`uv run ccutils --source --format duckdb -o
  <scratch-dir>`), and delete the build afterwards.
- **Machine dependence.** Several tests skip when the local Claude data
  directory is absent, so a fresh machine reports green with fewer tests.
  The reverse was also true until 2026-10-13: tests that built a warehouse
  through a batch driver read the developer's real `history.jsonl` and auto
  memory, so their content and their run time depended on the machine.
  `tests/conftest.py` isolates that now (`default_claude_home`). What still
  reads real data, on purpose and read-only, is the corpus canaries.
- **No test holds every view to the fork cut or the replay view.** A
  view is held only by the fixture tests that name it
  (`tests/test_fork_cut.py`, `tests/test_fork_events.py`,
  `tests/test_tool_call_replay.py`), so a new or edited view that describes
  a session can read a fork's inherited prefix, or count a replayed call,
  and stay green. To write: a test that walks every `semantic_` view reading
  a session-grain fact and requires `fork_cut_timestamp` or
  `semantic_tool_call_replay` in its definition, or a named exemption with
  its reason. If it finds a view today that does neither, the statement
  under "Known defects and open items" that nothing a view reports about a fork is
  whole-transcript is wrong.
- **Tests that cost time and check little.** From a timing run of the
  suite on 2026-10-13:
  - Closed 2026-11-13: the two `test_typed_parser.py` archive scans that
    contained no `assert` were deleted with the dead parsers they ran; the
    DDL-copy tests in `test_star_schema_ddl.py` were deleted by the test
    audit; the suite runs in parallel (pytest-xdist).
  - Still open: a marker for the corpus canaries (listed under "Next
    session"), one shared corpus pass.
- **Concurrency.** Nothing tests two writers against one warehouse, and
  `ccutils --source -j N` writes in parallel.
- **One backend, one platform.** DuckDB, macOS, one Python.

Convention going forward: every new test carries one line naming what breaks
if it is deleted.

Not met by the tests added on 2026-10-13. `tests/test_tool_call_replay.py`,
`tests/test_fork_cut.py`, `tests/test_fork_events.py`,
`tests/test_delegation_attribution.py` and
`tests/test_global_sources_isolation.py` hold 70 test functions, and 2 of
them say in their own docstring what breaks if they are deleted (measured
that day by parsing the files). Each place those tests guard was shown to
turn a test red by a mutation control, but the controls were scratch
scripts and are gone: what remains is the commit messages of `67ca724`,
`525caa5`, `6c02b06`, `31abe4c` and `6c7e09c` saying they passed. To close:
add the line to each test, and derive it by breaking the code again, not
from the commit message.

## Decisions that should not be relitigated

- **Warehouse 2.0 declares no foreign keys.** The owner, 2026-11-23: "No
  FKs, please - enforce those in business rules in the ETL and SQL." No
  table declares a primary key, a foreign key or a unique constraint.
  References are declared as data and enforced by the build and by a view
  generated from the same list (`docs/WAREHOUSE_V2.md`, "Relationships
  without foreign keys").
- **Warehouse 2.0 is built by an ETL with change capture, as tables.** The
  owner, the same day, asked for a star schema and a CDC pipeline. That
  settles the form of the unified layer, which
  `docs/UNIFIED_ANALYSIS_PLAN.md` had left open between tables and views
  over the lake.
- **No harness is modelled alone, and the unified schema can be net new.**
  The owner, 2026-11-20: do not build the harnesses in isolation; a unified
  analysis of both comes first; the schema it produces does not have to
  fit the star schema, and nothing is carried over unless the analysis
  shows it is right. What that analysis must not throw away is what the two
  contract documents record about the sources. Plan:
  `docs/UNIFIED_ANALYSIS_PLAN.md`.
- **A machine is a directory of the lake, named in the path and in no row.**
  `<base>/machine=<name>/` holds one machine's whole lake. Decided
  2026-11-20 with the owner ("I want unified"), against a `machine` column
  in the row envelope: a column would have needed every archived unit
  rewritten, and rows of conversations the app had already pruned could
  never have been given one. A run writes only its own machine's
  directory, which is what makes copying another machine's in safe.
- **No migrations from the past unless the owner asks for one.** Rebuild
  instead. 1.0.0 deletes the machinery.
- **No baseline warehouse is built or pinned.** Current output is not
  trustworthy enough to be a reference; the rewrite is gated on a report
  diff. A calibration build for `ccutils audit` is made and deleted.
- **A shared artifact is scoped, not scrubbed.** Output is generated for
  named projects only. `--private` is a secondary pass inside that scope,
  never the boundary.
- **Hard CLI break, no aliases.** Removed names exit 2 with a pointer.
- **A `SubagentStop` hook writing its own telemetry is rejected.** Every
  delegation value is recoverable from files at rest.
- **The same value is stored once.** Stated values live where they are
  stated (`fact_tool_results`); derived values carry a `derived_` name and
  live in views. A fact never copies another fact's columns.
- **Tier 1 is per-harness and native; neutrality starts at Tier 2.** A
  second harness is mirrored at its own grain, byte-faithful, and is not
  reshaped into another harness's envelope. Decided 2026-09-22 while
  building the Antigravity lake, against the alternative of extending
  `etl.log_entries`.
- **A harness lake whose Tier 0 is not durable is an archive, not a cache.**
  Nothing it held leaves the current tree except into `_superseded/`: rows
  and tables the source dropped are carried forward with `source_present =
  false`, and a snapshot that is not a continuation (lost or re-created
  steps) supersedes. It lives apart from warehouse output dirs so that
  rebuilding a warehouse cannot delete it, and anything derived from it lives
  in a separate tree. Decided 2026-09-22.
- **Which of two root sessions holds the original of a shared call is
  picked by a rule, and that is accepted.** A resumed or backgrounded
  session's copy of earlier history is rewritten to name the file it sits
  in, so nothing states where it came from. `semantic_tool_call_replay`
  takes the session that ended first as the original (`later_copy`). That
  is right where one session stopped and another carried on, and a pick
  where two sessions share a prefix and both continue. The owner accepted
  this on 2026-10-13: it is documented wherever the flag is read
  (`docs/STAR_SCHEMA.md`, `docs/JSONL_CONTRACT.md` claim 12, the
  query-warehouse skill, the generated guide) and is not a defect to fix.
  Reopen it only if
  `tests/test_jsonl_contract.py::TestAReplayedCallAndWhatStatesIt::test_a_copy_names_the_file_it_sits_in`
  goes red, which would mean a copy has started stating its origin. A
  fork's copy is not part of this: its sidecar states the cut.
- **`TaskCreate` is not an agent spawn.** `Agent` is the only tool name in
  the corpus carrying an agent rollup; `Task` is kept for older transcripts.
- **The facet layer is removed (2026-11-13).** `fact_session_facets`,
  `dim_facet_type`, the Tier 1 SQL facets, the Tier 2 LLM extractor
  (`--llm-facets`, the Anthropic key path, `httpx`) and the design doc are
  gone. Nothing in the warehouse read the table; F01-F04 equalled
  `dim_session`'s intent, complexity, outcome and domain and F15/F30 the
  summary's token totals on 65 of 65 sessions; the clustering step it was
  built for never started; and Tier 2 sent transcript text off the machine
  unsanitized. If facets come back they are rebuilt from scratch, born
  conforming to `docs/ETL_ARCHITECTURE.md`, and anything that leaves the
  machine passes the egress allowlist in `CLAUDE.md`.
- **TypeSafe Jev for Tier 2 enum facets is closed.** The owner ended the
  exploration on 2026-10-09. It never ran against the service, and its
  untracked test harness and probe file are deleted. It no longer gates
  the 1.0.0 tag, and `fact_session_facets` gains no `confidence` or
  `probabilities_json` column for it. What it leaves behind is the egress
  rule in `CLAUDE.md`: anything that sends transcript text off the machine
  is an allowlist that fails closed, checked by probes its author has not
  seen.
- **`semantic_sessions` and `semantic_cost_analysis` stay deleted.**
  Confirmed by the owner on 2026-10-13. Neither encoded anything a query
  would get wrong; the join and the cache-read share are written out in the
  query-warehouse skill's recipes.

## Local-only references

Present only on the machine that wrote them; nothing above requires them.

- `internal/plans/etl_layer_rewrite.md`: per-item specs, estimates and gates
  for the 1.3.0 rewrite (populator disposition table, key-formula module,
  shaped staging, `--no-thinking` at staging load, step-grain CDC, view
  demotions).
- `internal/plans/post_018_roadmap.md`: the evidence and corpus numbers
  behind each item above.
- `internal/plans/test_audit_2026-08-28.md`: per-test verdicts and the
  mutation results.
- `internal/plans/behavior_analytics.md`, `private_hardening.md`,
  `2026-08-01_agent_delegation_capture_gap.md`: the longer plans for the
  items of the same names.
- `internal/log/`: per-session logs through 2026-08-05.
- `internal/antigravity_audit_2026-11-20/`: `FINDINGS.md` (the CLI store's
  file kinds, the protobuf field map by number, the mapping onto the star
  schema, where the contract is wrong) and the scripts that measured it.
