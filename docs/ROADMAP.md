# Roadmap and open items

Last updated: 2026-12-05

This is the one git-tracked status board: what is built, the next concrete
steps, every known defect or open question that has been found but not
fixed, and the decisions not to relitigate. When a session ends, update this
file, not a scratch note.

Detail that is deliberately not tracked (corpus measurements, per-session
logs) stays under `internal/`. Where an item below has a longer write-up
there, the file is named so it can be found on a machine that has it; nothing
here depends on it.

Before 2026-11-23 this document was mostly the plan for the v1 star schema
(the 1.0.0 break, the release map, its defect list). v1 was removed that day
and that plan went with it; it is in git history.

## Vision: an agent can reconstruct what happened

Stated by the owner on 2026-11-20. Any agent (Claude, Gemini, another)
should be able to read this project's structured data and either replay a
session in full or, more often, go to whatever depth a question needs:
patterns across sessions, or what went wrong in one, or what happened in a
project over many days and across projects, written up as a report at the
level of detail the owner asks for. It succeeds only if the data lets the
agent go as granular as needed, with subagents opening the actual code and
commits of a repository when the question reaches them.

That makes the reader an agent opening the data cold, and it sets what the
data owes that reader. Each line is a requirement new work is checked
against; where it stands is as of 2026-11-23, on one machine's data.

1. **Nothing is silently missing.** Every event of a session is a row, or
   its absence is stated with the reason. Standing: `fact_event` takes every
   Claude Code line that states a time, whatever its type, and every
   Antigravity step; lines that are not events are counted on the session;
   `source_present`, `is_deleted`, `is_cleared` and `text_source` say why
   something is gone or where it was read. Not stated: an Antigravity branch
   reverted before a build, and the undecoded parts under "Antigravity lake:
   known gaps".
2. **Levels, each with a key into the next.** Project, session, turn, event,
   tool call, file, commit. Standing: project, session, turn, event, tool
   call and usage, for both harnesses. No file level and no commit.
3. **The bottom level is the whole thing.** Standing: prompt, reply,
   thinking, tool arguments and tool output are on the row. Older
   Antigravity tool bodies and emptied steps' arguments are not decoded.
4. **Trees are stated.** Standing: parent, root and depth are on
   `dim_session` as each session states them, and a child names the call
   that spawned it where the harness states one. The delegation with its
   outcome, and which rows are copies of another session, are not built
   (slice 5 of `docs/WAREHOUSE.md`).
5. **One project across harnesses and machines.** Standing: `semantic_session`
   resolves a project for both harnesses from every statement on the
   machine, and the Claude Code lake archives which repository a working
   directory was in. Machines join by copying a lake directory. Not done:
   the second machine has not been brought in, and sessions in scratch
   directories have no project.
6. **Tied to the code.** Standing: the repository and branch per workspace.
   No files touched, no commits.
7. **Self-describing.** Standing: `docs/WAREHOUSE.md` and its tested
   queries. No guide generated from the data; the v1 guide went with v1.
8. **Scoped when handed over.** Standing: not built. The warehouse spans
   every project and stays on the machine.

## Where things stand

- **Released:** 0.20.1, tagged 2026-08-28. Everything below is unreleased
  and on the branch `feat/warehouse-v2`, not merged.
- **One warehouse, built from the lake (2026-11-23).** `docs/WAREHOUSE.md` is
  the design and the record of what was measured first. In one day: both
  harnesses measured on one machine; a star schema with no key constraints;
  a CDC pipeline at the unit and the row grain; a lake source for Claude
  Code beside Antigravity's; an adapter per harness reading only the lake;
  four views; `ccutils lake claude_code`, `ccutils lake all`,
  `ccutils warehouse build [--archive]`. The owner's four decisions that day
  are under "Decisions that should not be relitigated".
- **v1 is gone (2026-11-23).** The star schema, its ETL, `ccutils audit`,
  `ccutils guide`, the `duckdb` and `json` conversion formats, the Parquet
  cache and the memory and prompt-history imports are deleted. What v1 had
  that the warehouse does not yet is listed in `docs/WAREHOUSE.md`. The
  render formats (html, markdown) and the Claude.ai import are unchanged.
- **UAT of the Claude Code path (2026-12-05).** One project's sessions of
  the last 7 days (18 transcripts, 169 MB) through the lake, the warehouse
  and both render formats, checked against a re-derivation from the raw
  lines that imports nothing from ccutils: sessions, line and state-line
  counts, events, every text, tool calls and errors, thinking, usage and
  every token sum, subagent parentage and the project all agree. A no-op run
  reads nothing; a build from a truncated copy followed by the full one is
  identical row for row to a fresh build; `--no-thinking` removes stored
  text and restoring it brings it back. Found and fixed: a user message's
  pasted images were dropped from its row; staging needed memory in
  proportion to its JSON functions (a 3.3 GB agent transcript failed at
  100 GB); a test wrote the developer's real lake base. Then the whole
  corpus of the machine (4,214 transcripts, 19 GB): the lake wrote every
  unit with no error, the build loaded every unit with none failing (peak
  set by the 3.3 GB transcript), and per-session line, state-line, tool
  call, thinking, usage and output-token counts equal a raw re-count in
  every session but the one still being written. The scripts are not
  tracked; the method is in the `etl-dev` skill, "Checking a change on real
  data".
- **Not done, and it matters:** nothing has met the second machine's data.
  Every rate in the contracts' new claims is one machine's.

## Next session

In order:

1. **The second machine.** On it: `ccutils lake all --decode`. Copy its
   `machine=<name>` directory into one lake base, build, and run
   `internal/unified_analysis_2026-11-23/check_warehouse.py` against the
   result. Expect the claims of 2026-11-23 to need correcting: each earlier
   model drawn from one corpus was wrong on the next.
2. **Slice 5**: which rows are copies of another session's history, the
   delegation edge with its outcome, and background tasks, each as a view.
   The downstream project that reads delegation data has nothing to read
   until this lands (`docs/WAREHOUSE.md`, "What the v1 warehouse had").
3. **The acceptance test** `docs/UNIFIED_ANALYSIS_PLAN.md` asks for: fixed
   questions about one repository, answered from git history and the raw
   transcripts first.
4. **Canaries** for the claims of 2026-11-23 (JSONL 14 to 18, Antigravity 21
   to 24). Every one says it has none.
5. **Staging memory, the rest of it.** `_RESULT_SQL` runs two windows and a
   join over the full result blocks, and `_cc_e` holds every line's JSON and
   block list; neither spills. Narrow them as `_TURN_SQL` narrowed the turn,
   then lower `TestMemory`'s cap (`docs/WAREHOUSE.md`, "Known gaps").

Then slices 6 and 8: files and commits; a scoped build, a generated guide
and an audit over this schema.

## Antigravity decode backlog

The decoded tree is what the Antigravity adapter reads, so each item here is
something the warehouse cannot show yet.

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

## Known defects and open items

### Warehouse

- **Sessions in scratch directories have no project.** Most Claude Code root
  sessions on the measured machine run under the temp directory (SDK and
  plugin runs). What ties one to the session that spawned it is not
  measured.
- **A copy of history between two root sessions is not marked** unless the
  entry states `forkedFrom` (`docs/JSONL_CONTRACT.md` claims 12 and 18).
  Sums across a continuation count it twice until slice 5.
- **What `session_id` (snake case) means is not established** (claim 18). It
  may state a continuation.
- **Claude Code state lines are counted, not read**, except the title:
  permission mode, last prompt, cost state, worktree state and the rest.
- **The warehouse file is about as large as the transcripts**
  (`docs/WAREHOUSE.md`, "Known gaps").
- **Staging a Claude Code transcript needs memory in proportion to the
  largest transcript of a batch**, and DuckDB does not spill it. After the
  fix of 2026-12-05 a 95 MB transcript stages in under 1 GB and the 3.3 GB
  one builds at DuckDB's default limit but not under a 16 GB cap, so a
  machine with less memory than that cannot load it. The unit fails loudly
  and the rest loads. Next step 5.
- **`ccutils warehouse build` never closes the Antigravity adapter**, so its
  DuckDB spill directory (`ccutils-agy-*` under the temp dir) is removed only
  at process exit, with a `ResourceWarning`. Not fixed: in-process garbage
  collection removes it as soon as the adapter is dropped, so a test of the
  CLI could not fail on it.
- **No canary** for any claim added on 2026-11-23.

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
  while the app is writing. Reusing the lake's snapshot copy would fix both;
  copying only the conversations modified in the last hour through
  `writer.snapshot_sqlite` would cost little. A read error now names its database (`tests/failure_messages.py` prints
  every failure's message in full; pytest's summary line dropped it for a
  long test id).
- **`TestStepFieldReadings` fails whenever one conversation is in its sample.**
  Diagnosed 2026-12-05 from the message the summary now keeps
  (`response text: 661 of 665 agree`). Part way through, one hub
  conversation's response text names its brain directory under another
  conversation id, which no conversation and no brain directory on disk
  has; the transcript line for the same step names the conversation's own
  directory, and the texts are otherwise equal. The canary reads every
  twelfth database by size, so whether that conversation is sampled moves as
  others grow, which is why it looked intermittent. Undecided: whether the
  comparison treats a brain path as the conversation's own (and the claim
  says so), and whether the sample is chosen by a hash of the id, so it does
  not move. `TestFilenameIsTheConversationId` failed once the same day,
  before messages were kept; its cause is unknown.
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

- **Corpus scale.** Fixtures are kilobytes; the corpus is gigabytes. The
  build was checked against a raw scan of one machine's whole corpus on
  2026-11-23 (`CHANGELOG.md`, "Unified analysis, first machine"), by hand.
  Nothing re-runs that check.
- **The second machine.**
- **Machine dependence.** The corpus canaries skip when the local data
  directories are absent, so a fresh machine reports green with fewer tests.
- **Mutation controls are not kept.** Each rule of the warehouse, the lake
  source and the repository read was broken on purpose and its test watched
  go red, with scratch scripts that are gone. Every test class says what
  breaks if it is deleted; nothing re-proves it.
- **Concurrency.** Nothing tests two builds against one warehouse.
- **One backend, one platform.** DuckDB, macOS, one Python.

## Decisions that should not be relitigated

- **v2 replaces v1, and v1 is gone.** The owner, 2026-11-23. There is one
  warehouse; it is built from the lake.
- **The warehouse declares no foreign keys.** The owner, 2026-11-23: "No
  FKs, please - enforce those in business rules in the ETL and SQL." No
  table declares a primary key, a foreign key or a unique constraint.
  References are declared as data and enforced by the build and by a view
  generated from the same list.
- **The warehouse is an ETL with change capture, writing tables.** The
  owner, the same day, asked for a star schema and a CDC pipeline.
- **Claude Code is archived into the machine lake, by the CLI.** The owner,
  2026-11-23. The warehouse reads the lake and never Claude Code's own
  directory.
- **Antigravity is loaded into the one warehouse, and nothing more is owed
  for it alone.** The owner, 2026-11-23: "we support loading it and nothing
  more." Reverted branches are not loaded. No feature is built for
  Antigravity by itself; what comes next is built for both harnesses.
- **A lake run may read a live repository to name a project, provided
  nothing unsafe.** The owner, 2026-11-23. What "safe" was built as is in
  `docs/WAREHOUSE.md`, "The repository read": nothing executed, two files,
  no symlinks, bounded, credentials dropped. Do not add a `git` subprocess.
- **No harness is modelled alone.** The owner, 2026-11-20. What that
  analysis must not throw away is what the two contract documents record
  about the sources.
- **A machine is a directory of the lake, named in the path and in no row.**
  `<base>/machine=<name>/` holds one machine's whole lake. Decided
  2026-11-20. A run writes only its own machine's directory, which is what
  makes copying another machine's in safe.
- **No migrations.** Rebuild instead: a file with another schema is refused.
- **A shared artifact is scoped, not scrubbed.** Output handed over is
  generated for named projects only. `--private` is a secondary pass inside
  that scope, never the boundary.
- **Hard CLI break, no aliases.** Removed names exit 2 with a pointer.
- **A `SubagentStop` hook writing its own telemetry is rejected.** Every
  delegation value is recoverable from files at rest.
- **The same value is stored once.** Stated values live where they are
  stated; derived values carry a derived name and live in views.
- **Tier 1 is per-harness and native; neutrality starts at Tier 2.** A
  harness is mirrored at its own grain, byte-faithful, and is not reshaped
  into another's envelope. Decided 2026-09-22.
- **A harness lake is an archive, not a cache.** Nothing it held leaves the
  current tree except into `_superseded/`. It lives apart from the warehouse
  so that rebuilding one cannot delete the other. Decided 2026-09-22 for
  Antigravity; true of Claude Code since 2026-11-23.
- **No lake schedule.** The owner, 2026-11-20: no timer on either machine,
  and losing what a harness prunes between manual runs is acceptable. Do not
  add or re-enable one without being asked. `--archive` is a manual command.
- **Which of two root sessions holds the original of a shared call is picked
  by a rule, and that is accepted.** The session that ended first is the
  original. Accepted by the owner on 2026-10-13 for the v1 replay view;
  it is the rule to rebuild that view with in slice 5, unless a copy has
  started stating its origin (`forkedFrom` does, for a few).
- **`TaskCreate` is not an agent spawn.** `Agent` is the tool that spawns;
  `Task` is kept for older transcripts.
- **The facet layer stays removed** (2026-11-13), and anything that sends
  transcript text off the machine passes an allowlist that fails closed.

## Local-only references

Present only on the machine that wrote them; nothing above requires them.

- `internal/unified_analysis_2026-11-23/`: the scripts that measured both
  harnesses before the warehouse was drawn, and `check_warehouse.py`, the
  cross-checks to run against a built warehouse.
- `internal/antigravity_audit_2026-11-20/`: `FINDINGS.md` (the CLI store's
  file kinds, the protobuf field map by number, where the contract is
  wrong) and the scripts that measured it.
- `internal/plans/`, `internal/log/`: plans and session logs from before
  2026-11-23. They describe the v1 warehouse, which is gone.
