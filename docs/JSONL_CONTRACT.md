# The Claude Code JSONL contract

Last updated: 2026-11-23

What this pipeline assumes about the transcript format it reads. Claude Code
ships continuously and this format is not versioned or documented upstream, so
every assumption here is a bet. The bets are written down so that when one
stops being true, the failure is a named canary going red rather than a number
looking wrong to somebody months later.

**About the "Consequence" lines.** Those written before 2026-11-23 name
tables of the v1 warehouse (`fact_messages`, `fact_tool_calls`,
`dim_session.fork_cut_timestamp`, the `semantic_` views), which was removed
that day. The claims and their measurements are about the source and stand.
What the current warehouse does with each is in `docs/WAREHOUSE.md`, and
claims 14 to 18 are written against it.

**Every claim carries the measurement that supports it.** A claim without one is
marked as such and should be treated as a guess. Re-run the measurements rather
than trusting the numbers; they were taken on one machine's corpus at one time.

Corpus at time of writing: 4,783 `.jsonl` files, 1.87 GB, under the projects
directory. Samples below are random draws from it, seeded so they reproduce.

This document exists because the alternative failed repeatedly. Four structural
bugs shipped from unverified format assumptions, and two external audits of the
resulting warehouse each drew a wrong conclusion in a different place — one
reported that prose was being dropped from 80% of assistant messages, which is
claim 2 below misread. An auditor with no contract to check against reasons from
whatever seems plausible.

---

## 1. Identity comes from the file, never from `sessionId`

A session's identity is its file stem. Agent transcripts carry the **parent's**
`sessionId` on every line, so that field cannot distinguish one agent from
another, or an agent from its parent.

- Measured: 300 random agent transcripts, every one carries a `sessionId` equal
  to the parent directory's uuid. Zero exceptions, zero absent.
- Consequence: an agent's `session_id` is `'agent-' || agent_id`, stamped at
  Tier 1 in `parquet_writer` and re-enforced at staging load.
- Canary: `tests/test_typed_parser.py` and the `entry_session_id` parameter in
  `tests/helpers_ccutils.py::write_minimal_session`, which exists so synthetic
  fixtures model this rather than the convenient fiction.
- If this changes: everything keyed on agent identity silently merges or splits.

## 2. An assistant entry carries one content block, with a measured long tail

Text, thinking, and tool calls arrive as **separate entries** in the
overwhelming majority of cases. Parallel tool calls are separate entries.
A small number of entries do carry several blocks, including mixed kinds.

- Measured **corpus-wide** (not sampled): **17 violations in 198,230**
  assistant entries with list content -- 0.0086%. Shapes seen include
  `[text, thinking, tool_use]`, `[text, thinking]`, `[thinking, tool_use]`
  and `[tool_use, tool_use]`.
- **This claim was originally written as an absolute**, from a 120-file
  sample in which zero violations appear. Its own canary caught it hours
  later on a different draw. The correction is recorded rather than quietly
  applied, because the lesson is about method: a rare-event claim cannot be
  established by a sample that is smaller than the event's inverse rate. A
  0.009% event is invisible in 120 files roughly always.
- Consequence, unchanged in substance: `fact_messages.content_text` being
  NULL on a `has_tool_use` row is the format, not a loss -- those entries
  genuinely have no text block. The external audit that read this as an 80%
  data-loss bug is still wrong about the magnitude. But the margin is
  0.009%, not zero.
- Consequence, verified for the tail: the SQL projection handles multi-block
  entries correctly. An entry containing `[text, thinking, tool_use, text]`
  yields both prose blocks in `content_text` (space-joined), with
  `content_block_count` = 4 and both flags set. Nothing is dropped.
- Canary: `tests/test_jsonl_contract.py::TestAssistantBlockShape`, which
  asserts the violation RATE stays under 0.1% (~10x headroom) scanning the
  whole corpus, plus a deterministic test of the requirement that actually
  matters -- every text block is captured however many there are.
- If the rate climbs: `fact_messages`' one-row-per-entry grain needs
  revisiting, and so does the reading above.

## 3. One API response spans several entries sharing `message.id`

Each entry of a response repeats the response's `usage` block.

- Measured: same sample, 1,810 distinct `message.id` values, 1,476 of them
  spanning more than one entry uuid; the widest response spans 12 entries.
- Consequence: `fact_token_usage` is one row per API **response**, deduplicated
  on `api_message_id`, not one row per entry. Summing usage per entry
  multiplies every response's cost by its entry count.
- Canary: the R23 grain assertions in the token-usage tests.
- If this changes: token and cost figures inflate silently.

## 4. `is_error` lives on the tool_result block, and absent means success

Tool results come back as **user** entries whose content contains a
`tool_result` block.

- Measured: same sample, 1,307 `is_error` occurrences, all at
  `message.content[].tool_result.is_error`; values `false` 1,239, `true` 68.
  None on `toolUseResult`.
- Consequence: NULL means not-an-error. A predicate must not treat absence as
  unknown, or accepted plans get classified `unknown`.
- Canary: `tests/test_typed_parser.py::TestIsErrorAbsenceContract`.
- If this changes: error rates and outcome classification invert quietly.

## 5. Thinking text is persisted on a minority of blocks

A thinking block carries a `thinking` string and a signature. The string is
empty on most blocks and holds short text on some.

- Three stretches in this corpus, by the `version` stamped on the entry. The
  oldest transcripts (2.1.23 to 2.1.72) carry text. No block stamped after
  2.1.72 and before 2.1.257 does. From 2.1.257, first seen on 2026-09-01, a
  minority of blocks carry text again, and both kinds sit in the same
  transcript.
- Measured corpus-wide, not sampled, on 2026-10-09. The counts and their
  conditions are in `CHANGELOG.md` under "Claim 5 of the JSONL contract is a
  rate". To re-derive them on the current corpus:
  `uv run pytest tests/test_jsonl_contract.py::TestThinkingTextIsAMinority -s`
  prints blocks and transcripts for 2.1.257 onward.
- Not established: what decides whether a block keeps its text. Text appears
  under several model families rather than one, far more often in main
  sessions than in agent transcripts, and on some days and not others. Treat
  it as arbitrary.
- **This claim was written as an absolute** ("thinking text is not
  persisted"), with the few exceptions presumed to be an older format. Its
  canary asserted zero on a 60-file sample and flickered as the corpus grew,
  the same rare-event-on-a-sample mistake as claim 2, until the event stopped
  being rare. The correction is recorded here for the same reason.
- Consequence: `has_thinking` counts blocks and says nothing about whether
  their text can be read.
- Consequence: thinking is real content. `--no-thinking`, and
  `include_thinking=False` for anything that leaves the machine, now guard
  text that exists. Neither was a no-op by design, but both looked like one
  while every string was empty.
- Consequence: ccutils does not ingest thinking text as message text.
  `fact_messages.content_text` excludes thinking blocks by projection. The one
  path in is `extract_text_from_content_json`, whose default includes
  thinking: a session whose last assistant entry is a thinking block puts that
  text in `dim_session.last_assistant_message` unless built with
  `--no-thinking`. `tests/test_guide.py::TestGuideOnReasoningText` pins it,
  because the reader's guide states it.
- Canary: `tests/test_jsonl_contract.py::TestThinkingTextIsAMinority`, which
  scans the whole corpus from `THINKING_TEXT_SINCE` and asserts the share
  stays under `THINKING_TEXT_MAJORITY`.
- If the share crosses that line: most reasoning is on disk, a populator for
  it stops being mostly empty, and the guide's wording needs revisiting.

## 6. Subagent transcripts live below their parent, in two layouts

```
<project>/<parent-uuid>.jsonl
<project>/<parent-uuid>/subagents/agent-<id>.jsonl
<project>/<parent-uuid>/subagents/workflows/<wf-id>/agent-<id>.jsonl
```

- Measured: 2,499 agent transcripts, **zero** outside a `subagents/` directory;
  2,465 at the first depth and 34 at the workflow depth. A `journal.jsonl` sits
  beside the workflow agents and is not a transcript.
- Consequence: never assume `subagents` is the last directory. Search below it,
  and cut the project boundary at the `subagents` segment rather than at the
  file's parent. The boundary rule lives in exactly two mirrored places,
  `etl/utils.py::project_dir_sql` and the walk-up in
  `parsers/discovery.py::find_all_sessions`.
- Canary: `tests/test_all.py::TestProjectRuleEquivalence`, which now carries an
  expected-value oracle alongside the equivalence check — the two
  implementations agreed with each other while both were wrong about the
  workflow layout, and agreement alone could never have caught it.
- If this changes: subagents vanish from exports, or a synthetic project appears
  named after a grouping directory.

## 7. Nesting is stated in the sidecar, never derivable from the files

Nested agents are **flat siblings** in the same `subagents/` directory, all
carrying the root's `sessionId`. Depth and parentage exist only in the optional
`agent-<id>.meta.json`.

- Measured: 1,540 sidecars. Keys present — `agentType` 1,540, `description`
  1,267, `spawnDepth` 1,213, `toolUseId` 1,146, `model` 313, `parentAgentId`
  235, `isFork` 71, `name` 70, plus `worktreePath`, `worktreeBranch`,
  `stoppedByUser`. Of 241 agents with `spawnDepth > 1`, 235 carry
  `parentAgentId`; all 235 resolve to a sidecar in the same directory, all to a
  parent whose `spawnDepth` is exactly one less, and no depth-1 agent carries
  one.
- Consequence: deriving depth by walking `sessionId` structurally cannot produce
  a value above 1, because every agent inherits the root's. Read the sidecar.
- Canary: **none yet.** Lands with the sidecar work.

## 8. An agent's task prompt is an `isMeta` user entry

The delegated task arrives flagged `isMeta`, which on a parent session marks
harness injections worth skipping.

- Measured: 400-file random sample of agent transcripts; 23 summarised to
  `(no summary)` under the old isMeta skip, 17 of which recover when agent files
  accept it. The remaining 6 open with an assistant entry or a
  `fork-context-ref`.
- Consequence: skipping isMeta on an agent file discards its only descriptive
  line, and render-format curation then drops the transcript entirely.
- Canary: `tests/test_agent_discovery.py::TestAgentTranscriptSummary`.

## 9. Entry types the pipeline encounters

From the same 120-file sample, by frequency: `assistant`, `user`, `attachment`,
`progress`, `last-prompt`, `mode`, `permission-mode`, `ai-title`,
`bridge-session`, `queue-operation`, `system`, `file-history-snapshot`. Others
appear rarely, including `summary`, `fork-context-ref` and `journal`.

`advisor_tool_result` appears as a content block kind and has no handler
anywhere in `src/`. That is a known gap, not a decision.

- Not current: the list above predates Claude Code 2.1.316. One 2.1.323
  session on 2026-11-13 also held `api-request`, `api-request-blob` (claim
  13), `api-request-shape`, `atis-latch`, `session-owner`,
  `file-history-delta` and `tools-used`. Re-measure on the corpus before
  relying on the list.
- Canary: none. The archive scan that stood here
  (`test_typed_parser.py::TestArchiveCoveragePostA2`) only printed, so it
  could not fail, and it exercised parsers nothing in `src` called; it was
  deleted with them on 2026-11-13.
- If a new type appears: it lands in staging, is kept in the Parquet lake's
  `raw_json`, and is ignored by every populator, silently.

## 10. Surrogate key formulas

- `session_key = md5(session_id)`
- an agent's `session_id = 'agent-' || agent_id`, so
  `agent_session_key = md5('agent-' || agent_id)` — derived, never joined,
  because a join depends on ETL ordering and the parent is normally processed
  first.
- `project_key = md5(project_dir)`, where `project_dir` is the boundary rule in
  claim 6.

`NATURAL_KEYS` in `schemas/star/schema.py` is the single source of truth for
table-to-key, guarded by a drift test.

## 11. `toolUseResult` is stated beside every parent tool result, and often missing in an agent transcript

A tool result is a user entry holding one `tool_result` block. The structured
payload (`toolUseResult`: line counts, file counts, the Agent rollups) sits on
the entry beside the block, not in it. In a parent transcript the entry always
states it. In an agent transcript it often does not, and the result is then the
block's text and nothing else.

- Three stretches in the agent transcripts of this corpus, by the `version`
  stamped on the entry. Through 2.1.12 every result states the payload. From
  2.1.15 to 2.1.153 almost none does, and much of what is stated there is the
  bare error string of a failed call. From 2.1.195, the next version this
  corpus holds, most results state it again, unevenly: some versions state it
  on nearly every result and some on almost none.
- Inside the current stretch the share follows how the agent was spawned, as
  its sidecar states it (claim 7). An agent whose sidecar states a
  `toolUseId` nearly always carries the payload, less reliably when it also
  states a `parentAgentId`. An agent whose sidecar states no `toolUseId`
  almost never carries it, and neither do the agents under
  `subagents/workflows/` (claim 6). This is an association measured once, not
  a rule ccutils relies on.
- A failed call never lacks it, in either kind of transcript: where the block
  says `is_error`, the payload is a string.
- No entry in the corpus holds more than one `tool_result` block, which is
  what lets a payload stated on the entry be read as that block's.
- Measured corpus-wide, not sampled, on 2026-10-13. The counts and their
  conditions are in `CHANGELOG.md` under "Claim 11 of the JSONL contract". To
  re-derive them on the current corpus:
  `uv run pytest tests/test_jsonl_contract.py::TestToolResultPayloadPresence -s`
  prints the parent count, the agent count over every version and from
  2.1.195, and the agent count by tool.
- Not established: what decides it inside one version. Tool-spawned agents
  still lose the payload on some results, at the highest rate on the result
  of an `Agent` call of their own, and one transcript can hold both kinds.
- Consequence: `fact_tool_calls.result_payload_json` and every column typed
  from it (`read_num_lines`, `glob_num_files`, the `agent_*` rollups) are NULL
  on such a row, and nothing falls back. NULL there means not stated, never
  zero or false. A query that sums or filters on a typed column leaves those
  calls out without saying so; `result_entry_id IS NOT NULL AND
  result_payload_json IS NULL` finds them.
- Consequence: what is read from the `tool_result` block is unaffected.
  `is_error` (claim 4) and `result_content_text` are there on every result,
  and so are `derived_exit_code` and `derived_failure_kind`, which are parsed
  from them.
- Consequence: the stated columns of `semantic_agent_delegations` come from
  the payload of the `Agent` call, so they are NULL for many delegations made
  from inside an agent. The child is not lost with them: the view falls back
  to the spawned agent's sidecar, which names the call that spawned it
  (`tests/test_delegation_attribution.py`).
- Consequence: `ccutils audit` does not see this. A column filled on parent
  rows is neither always NULL nor single-valued. It surfaced because one
  project made every Glob call inside an agent, which left `glob_num_files`
  NULL on every row of a one-project build.
- Canary: `tests/test_jsonl_contract.py::TestToolResultPayloadPresence`. One
  pass over the whole corpus feeds two checks: the share of parent results
  without the payload stays under `PARENT_PAYLOAD_MAX_ABSENT_RATE`, and the
  share of agent results without it, from `TOOL_RESULT_PAYLOAD_SINCE`, stays
  under `AGENT_PAYLOAD_ABSENT_MAJORITY`. A test in the same class runs the
  ETL on one result of each kind and holds the first two consequences.
- If the parent check goes red: the typed columns are emptying for ordinary
  sessions. If the agent check goes red: they no longer cover most agent work
  being written, and a query on them needs a stated coverage figure or a
  value derived from the result text.

## 12. A transcript can replay another session's tool calls, and only a fork says where the copy ends

A resumed, backgrounded or forked session replays earlier history into its
own file. The replayed entries keep their `tool_use` ids and their
timestamps, so one call sits in several transcripts.

- A copy is rewritten to look native. On every copied tool call, the entry's
  `sessionId` (in a root transcript) or `agentId` (in an agent one) names the
  file it sits in, never the session it came from. `timestamp` and
  `requestId` are kept; `sessionId`, `agentId`, `version`, `slug`, `cwd`,
  `isSidechain` and `sessionKind` are rewritten, and a fork's own spawn call
  gets a new `uuid`. `sessionKind` is not a replay marker: its only value is
  `bg`, on a backgrounded session.
- A fork states where its copy ends. Its sidecar names the call that created
  it (`toolUseId`, with `isFork`). Its transcript holds its spawner's history
  up to and including that call, with the result replaced by "Fork started"
  and no payload, and is its own from there. So a fork's calls timestamped at
  or before its own spawn are its spawner's, and the rest are its own, with
  no exception in the corpus.
- A copy between root sessions states nothing of the kind. Where one session
  stopped and another carried on, the first is recognisable only because it
  ended first. Where two sessions share a prefix and both go on, nothing in
  either file says which is the original.
- Corrected 2026-11-23: some do state it. A few root transcripts carry
  `forkedFrom` on every copied entry (claim 18). It covers a minority of the
  entries two root transcripts share, so the bullet above still describes
  the rest.
- Measured corpus-wide by a raw scan on 2026-10-13. The counts and their
  conditions are in `CHANGELOG.md` under "Claim 12 of the JSONL contract". To
  re-derive them on the current corpus:
  `uv run pytest tests/test_jsonl_contract.py::TestAReplayedCallAndWhatStatesIt -s`
  prints the shared ids, the copies that name another file, and the fork
  cut's misplacements.
- Not established: what makes one root session a copy of another (a resume,
  a background handoff, a branch), and whether newer Claude Code still
  writes a new file for any of them.
- Consequence: `tool_use_id` is not a key. `fact_tool_calls` and
  `fact_file_operations` are keyed on `(session_id, tool_use_id)`, stored as
  `tool_call_key`, and each transcript's copy is a row. When the id alone was
  the key, a copy took the row over or left it depending on load order, and
  the two facts named different sessions for the same call.
- Consequence: which rows are copies is `semantic_tool_call_replay`, a view
  over the whole table, because a copy can be loaded before its original. A
  fork's prefix is marked from its sidecar (`fork_prefix`). Any other copy is
  marked by a rule, the session that ended first being the original
  (`later_copy`), and is wrong in the case the third bullet describes.
- Consequence: the fork cut is stored once, as
  `dim_session.fork_cut_timestamp`, and whatever describes a fork reads only
  what came after it: the heuristics, the plan
  revisions, and what a delegation derives from its child. In every fork
  transcript measured, the first entry after the spawn call is one user
  entry holding both the "Fork started" result and the fork's own prompt,
  so a fork's first prompt is its own.
- Consequence: messages and token usage are replayed the same way. For a
  fork the cut covers them too: the session summary's message and token
  totals start after it, and the per-response views mark the inherited rows
  (`in_fork_prefix`). Nothing marks a message or a response copied between
  root sessions, so token sums across a continuation still count its
  replayed history twice. `docs/ROADMAP.md`, "Continued sessions replay
  their history".
- Canary: `tests/test_jsonl_contract.py::TestAReplayedCallAndWhatStatesIt`.
  One pass over the corpus feeds two checks: the cut at a fork's own spawn
  misplaces under `FORK_PREFIX_MAX_MISMATCH_RATE` of its calls, judged
  against its stated spawner's transcript, and under
  `COPY_NAMES_ANOTHER_FILE_MIN_RATE` of copies name a file other than their
  own.
- If the first goes red: a fork's replay no longer ends at its spawn, and
  `fork_prefix` marks the wrong rows. If the second goes red, that is good
  news: a copy now states its origin, and the tie-break should be replaced
  by reading it.

## 13. `api-request-blob` entries copy request messages, and are not conversation

From Claude Code 2.1.316 a transcript also holds entries of type
`api-request-blob`, beside `api-request-shape` and `api-request` entries.
A blob carries only `hash`, `message`, `sessionId` and `type`: no `uuid`,
`timestamp`, `version` or `toolUseResult`. Its `message` is one message of an
API request (a system prompt, a user turn, an assistant turn with its
thinking and tool_use blocks, a user turn of tool_result blocks), stored once
per hash. It repeats what the conversation's own entries already hold.

- Measured 2026-11-13 on the developer corpus: 20 of 5,230 transcripts,
  parents and agents, every one written by 2.1.316 or later; 183 blobs in one
  2,179-line session, each hash distinct. Re-derive with a scan for
  `"type": "api-request-blob"`.
- Consequence: anything that reads `message.content` must first ask what kind
  of entry holds it. Every populator does (`fact_messages` takes `user` and
  `assistant`, the tool-call projections `assistant` and `user`), so no fact
  counts a copy. The claim-11 canary did not: it took any entry holding a
  `tool_result` block, counted 238 copies as parent results without a
  payload, and went red with nothing wrong upstream. The claim-12 canary had
  the same exposure (822 blobs carry `tool_use` blocks, with no timestamp)
  and was still green; it now reads assistant entries only.
- Consequence: a blob holds no `uuid`, so a populator that admitted one would
  fail on `fact_messages.message_id` rather than double count quietly.
- Consequence: the Parquet lake keeps them in `raw_json`, as it keeps every
  line, thinking blocks included.
- Canary: `tests/test_api_request_blob_entries.py`. Adding the measured blob
  and shape entries to a session leaves every fact table unchanged; widening
  `fact_messages`' type filter turns it red.
- Not established: what `api-request-shape` and `api-request` state beyond
  referencing blobs. Neither is read by any populator (claim 9).

## 14. A session uuid is not a key across project directories

The same session uuid can be the stem of a transcript in two project
directories.

- Measured corpus-wide on 2026-11-23: it happens, rarely. Counts and
  conditions are in `CHANGELOG.md` under "Unified analysis, first machine".
- Not established: what writes the second file (a move between directories is
  one candidate: `relocated` entries exist and are not read).
- Consequence: warehouse 2.0 identifies a root session by its file's place
  below the projects directory, `<project-dir>/<uuid>`, and never by the uuid
  alone (`docs/WAREHOUSE.md`, "Identity and keys"). The v1 warehouse keyed
  on the uuid, where the two files merged into one session.
- Canary: none. A key that is too short does not fail: it merges.

## 15. An agent id repeats under different parents, and a parent's transcript goes while its agents stay

- Measured corpus-wide on 2026-11-23: a small number of agent ids sit under
  more than one parent session, and no two agent files share both a parent
  and a stem. A large share of agent transcripts have no parent transcript
  on disk: the parent's directory and its `subagents/` are there, and
  `<parent-uuid>.jsonl` is not. Counts are in the same `CHANGELOG.md` entry.
- Not established: what removes the parent's file and when. The agents' own
  files are older than every root transcript on that machine, so it reads as
  a cleanup that takes root transcripts and leaves their directories.
- Consequence: `agent-<id>` alone is not an identity. Warehouse 2.0 keys an
  agent on its file's place, parent included. The v1 warehouse keyed on
  `agent-<id>` and merged the collisions.
- Consequence: a parent reference that does not resolve is the normal case,
  not a defect, and is declared optional (`warehouse/ddl.py::RELATIONSHIPS`).
- Consequence: Claude Code's own store is not durable, so it is archived
  (`ccutils lake claude_code`) and the warehouse is built from the archive.
- Canary: none. `tests/test_warehouse_claude_code.py::TestSessionIdentity`
  holds the first consequence on a fixture.

## 16. A user entry states its turn

`promptId` is on user entries, the prompt and every tool result that follows
it, and names the prompt that started the turn.

- Measured corpus-wide on 2026-11-23: nearly every user entry of a root
  transcript states one, from the oldest version that machine holds. In agent
  transcripts a majority do, and the id there is the parent's: the same
  `promptId` is in the parent and in the agents it spawned during that turn.
  Assistant entries state none. Counts are in the same `CHANGELOG.md` entry.
- A turn is not one prompt. Most ids have exactly one prompt of their own in
  the file; some have several (a message sent while the turn was running),
  and some have none (the prompt is in another transcript).
- Consequence: warehouse 2.0 reads a turn as the stated id, carried forward
  to the entries after the user entry that states it, and keys it on the
  session and the id together, since the id alone spans transcripts. Entries
  before the first stated id have no turn.
- Canary: none. `tests/test_warehouse_claude_code.py::TestTurns`.

## 17. A response's usage is restated on each of its entries, and the last one is final

Claim 3 says each entry of a response repeats its `usage`. The copies are
not equal.

- Measured corpus-wide on 2026-11-23: for a share of responses the entries
  state different usage. Where they differ, the latest entry's output tokens
  are the larger, and in no response the smaller. Summed over the corpus, the
  first entries' output tokens fall well short of the last entries'. Counts
  are in the same `CHANGELOG.md` entry.
- Consequence: warehouse 2.0 reads a response's usage from its last entry.
- Consequence: the v1 `fact_token_usage` kept a response's FIRST entry, so
  every output-token figure it gave was understated for those responses. It
  was removed with v1 before being fixed; a figure taken from a v1 warehouse
  should be read with that in mind.
- Canary: none. `tests/test_warehouse_claude_code.py::TestUsage` holds the
  reading on a fixture.

## 18. Some copied entries state where they came from

- Measured corpus-wide on 2026-11-23: a few root transcripts carry
  `forkedFrom: {sessionId, messageUuid}` on user, assistant, attachment and
  system entries. Every one names a session other than its own file's and
  keeps the uuid it names. Counts are in the same `CHANGELOG.md` entry.
- Not established: what `session_id` (snake case, beside `sessionId`) means.
  On root transcripts it sometimes differs from `sessionId` and names another
  transcript on disk, and the entry's uuid is usually not in that transcript,
  so it is not a copy marker. Nothing reads it.
- Consequence: warehouse 2.0 marks such an entry inherited and names its
  owner. Copies that state nothing are still rows like any other.
- Canary: none. `TestInheritedHistory` in the same test file.

---

## Adding to this document

A claim earns a place here when a populator would be wrong if it stopped being
true. State the claim, the measurement that supports it with enough detail to
re-run, the canary that guards it, and what breaks if it changes. "No canary
yet" is an acceptable and useful entry — the point of writing the claims down is
to make the missing canaries obvious.
