# Start Here

Uses uv. Run tests: `uv run pytest tests/ --confcutdir=tests` (parallel by default through pytest-xdist, `addopts` in `pyproject.toml`; add `-n0` to run serially, e.g. under pdb). Run the dev CLI: `uv run ccutils --help`.

Always practice TDD: write a failing test, watch it fail, then make it pass. Commit early and often; bundle test + implementation + docs per commit.

Reference docs (read these instead of expanding this file):

- `README.md` -- CLI commands, defaults, the render formats.
- `docs/ROADMAP.md` -- **the one tracked status board**: what is built, the next concrete steps, every known-but-unfixed defect, open questions, and decisions not to relitigate. Read its "Decisions that should not be relitigated" section before designing anything, not after. Update it at the end of a session instead of a scratch note under `internal/`.
- `docs/WAREHOUSE.md` -- **the warehouse**: what was measured, tiers, the three rules for adding a table, view or loader, keys, every table and view with what it settles, relationships without foreign keys, the CDC pipeline, the repository read, queries to start from, and what the removed v1 warehouse had that this one does not yet. **Read before touching `src/ccutils/warehouse/`.**
- `docs/JSONL_CONTRACT.md` -- what the pipeline assumes about Claude Code's transcript format, each claim with the measurement behind it and the canary guarding it. **Read before writing any parser or fixture.** Upstream is unversioned and undocumented. Its "Consequence" lines written before 2026-11-23 name v1 tables; the claims and measurements stand.
- `docs/ANTIGRAVITY_CONTRACT.md` -- where Google Antigravity stores everything and the measured claims the Antigravity lake and adapter rely on.
- `docs/HARNESS_ARCHITECTURE.md` -- the principles for more than one transcript source (per-harness native Tier 1, neutrality at Tier 2). Its phase plan is superseded by `docs/WAREHOUSE.md`.
- `docs/UNIFIED_ANALYSIS_PLAN.md` -- the phase that measures both harnesses on both machines. Started on one machine; the second machine and the acceptance test are still owed.
- `.claude/skills/` -- `render-exports` (the HTML/Markdown exporters), `etl-dev` (changing the warehouse or a lake), `query-warehouse` (answering questions from the warehouse), `release`. Each routes to the docs above rather than repeating them.

## Architecture in one paragraph

Two halves. **Render**: `export/html.py` and `export/markdown.py` read a Claude Code transcript directly (`parsers/session.py`, `parsers/discovery.py`) and write HTML or Markdown; no warehouse is involved. **Warehouse**: native stores -> the lake, an archive per harness and machine (`parsers/lake.py` is the runner; `parsers/claude_code/` and `parsers/antigravity/` are the sources; Antigravity also gets a derived, decoded tree) -> staging `stg.*`, filled by one adapter per harness (`warehouse/sources/`) -> dimensions and facts, written by one loader per table (`warehouse/load.py`) through one merge (`warehouse/merge.py`) -> views (`warehouse/views.py`). Entry point: `warehouse/build.py::run_build`; DDL, natural keys and relationships: `warehouse/ddl.py`; key formulas: `warehouse/keys.py`. The warehouse is built from the lake and from nothing else. Run metadata is `etl.build` (one invocation), `etl.build_step` (one batch step or table merge) and `etl.source_unit` (one CDC watermark per source unit).

## Rules that exist because something shipped broken

Warehouse:

- **Every row reaches a keyed table through `merge.merge`.** Its inbound relation MUST hold one row per natural key, and it raises otherwise. Fix the loader's projection, or the adapter that staged two rows; never collapse inside the merge: only the projection knows which row should survive. `ddl.NATURAL_KEYS` is the single source of truth for table -> key.
- **One loader per table, reading staging only, computing its own keys.** The three rules are in `docs/WAREHOUSE.md`, "Rules for adding to it". Soft-delete is scoped to the units of the batch (`unit_key IN stg.unit`), so a second writer to a table would have its rows deleted, and a dimension shared across units is never soft-deleted.
- **No foreign keys, no primary keys, no unique constraints** (the owner, 2026-11-23). A reference is declared in `ddl.RELATIONSHIPS` as required or optional. A batch fails and rolls back on an unresolved required one, and `etl.relationship_violations` is generated from the same list. `tests/test_warehouse_ddl.py`.
- **No migrations -- rebuild instead.** `ddl.open_warehouse` fingerprints every base table and raises `WarehouseSchemaMismatch` when the file differs from the DDL. Changing a table means editing its `CREATE TABLE` and nothing else. The lake is what makes a rebuild lossless.
- **Key a table on its whole identity, not the part that looks unique in your corpus.** A key that is too short does not fail: it merges, and shows up as one row flip-flopping between bodies. Measured on real data: an agent id repeats under different parents, a session uuid can sit in two project directories, an entry uuid repeats inside a file and across files, and a `tool_use` id repeats inside a file (`docs/JSONL_CONTRACT.md` claims 12, 14, 15). So a session is its file's place below the projects directory, an event is its line and block, and nothing joins on `tool_use_id` alone. Corpus validation cannot substitute for reasoning about the key space.
- **Agent transcripts: identity comes from the FILE, and the sidecar states what the path cannot.** Every line of an agent file carries the PARENT's `sessionId` (nested agents carry the ROOT's), so never key on an embedded id. Layout: `<project>/<parent-uuid>/subagents/agent-<id>.jsonl` plus an optional `.meta.json`; workflow agents nest under `subagents/workflows/<wf-id>/`, so never assume `subagents` is the last directory. Depth and parentage are NOT derivable from location: read `spawnDepth` and `parentAgentId` from the sidecar. Fixtures must use this layout (`tests/helpers_warehouse.py`); a flat fixture once kept discovery green while it returned nothing on real data.
- **A hash guards CONTENT; anything DERIVED from content is not covered by it.** When what an adapter reads out of an unchanged source changes, bump its `extractor_version` (and `SHAPED_FORMAT_VERSION` or a lake source's `LAKE_FORMAT_VERSION` for those layers), or the new reading never reaches units whose source did not change. **Verify such a change against a warehouse that already holds the rows, never only a fresh build.**
- **A fingerprint must not move when nothing did.** One that included the lake's run status (`written`, then `unchanged`) would have re-read every unit after the lake's next run. Assert stability across a no-op run, not only change across a real one.
- **A value that depends on rows another unit holds is a view, never a stored column.** A unit can load before the unit that explains it: an agent before its parent, a session before the conversation that states its repository. A session's project is `semantic_session`, not a column of `dim_session`.
- **Whatever describes a session reads only its own work.** A fork's transcript opens with its spawner's conversation, and an Antigravity child replays its parent's steps. `is_inherited` is on events, tool calls and usage, and anything that counts or describes what a session did filters it, and `is_deleted` too: they are different filters.
- **Absent is not a value.** Many tool results in agent transcripts carry no `toolUseResult`; an agent with no sidecar states no depth; a field proto3 did not write is not 0. NULL means not stated. "Absence means false" holds INSIDE a payload that is there, never for a payload that is not. NULL and the empty string hash differently in the merge.
- **A view exists because it encodes something a query would get wrong, and for no other reason.** Not to save a join. No view carries an `ORDER BY` of its own. `tests/test_warehouse_views.py::TestViewRules`.
- **A batch that only loads when retried unit by unit is a defect, and it is recorded.** The build retries a failed batch one unit at a time, which once hid an adapter that mixed two machines' rows: the result was right and nothing said a batch had failed. `etl.build_step.status = 'retried'`, `BuildResult.batches_retried`.
- **`--no-thinking` is enforced on EVERY surface**: both warehouse adapters at staging (and it is part of each unit's watermark, so turning it on removes text already stored), markdown (`export/markdown.py`), HTML (`export/html.py::_strip_thinking_blocks`), Claude.ai import (`parsers/claude_ai.py`). It once shipped **ignored entirely by HTML** while a test named after the flag stayed green. Adding a surface means wiring it again and asserting the effect. The lake keeps thinking text: it is the archive.
- **State what ccutils DOES with a field, which a test can hold, never what the source contains.** "Reasoning text is not on disk" was an absolute about an unversioned format and went false. Thinking text is on disk for a minority of blocks (`docs/JSONL_CONTRACT.md` claim 5); `has_thinking` counts blocks and says nothing about their text.

The lake:

- **Both lakes are archives, not caches.** Antigravity prunes and empties conversations; Claude Code removes a session's transcript while its agents' files stay. Do not delete a lake to "rebuild" it. Nothing a lake held may leave the current tree except into `_superseded/`. Test archive changes by rewriting a lake that already holds the rows, never only a first run.
- **A Claude Code transcript is superseded whole when it is not a continuation**, never carried forward line by line: that would leave a unit holding lines of two conversations (`parsers/claude_code/__init__.py::supersedes`).
- **The Antigravity lake reads an allowlist, and the data root holds OAuth tokens.** `<HOME>/.gemini` keeps `oauth_creds.json`, `jetski-standalone-oauth-token`, a browser profile and MCP config beside the transcripts. Every path the lake opens must match `parsers/antigravity/stores.py`'s anchored patterns, symlinks are recorded and never followed, and `tests/test_antigravity_lake.py::TestReadAllowlist` proves it with an audit hook against `chmod 000` decoys and a positive control. Add a file kind by widening the allowlist and the rules (then bump `LAKE_FORMAT_VERSION`), never by globbing. The warehouse adapter opens only the lake, never the data root.
- **A path a transcript states is untrusted input.** The repository read (`parsers/claude_code/git_observe.py`) runs nothing, reads two files by name inside a directory named `.git`, follows no symlink, follows a `.git` file's pointer only into a `.git` directory, bounds its reads and drops a remote's user and password. Do not add a `git` subprocess: a repository's own config can make `git` execute commands. `tests/test_git_observe.py::TestNothingUnsafe`.

Privacy and export:

- **HTML export security is load-bearing: transcript content is untrusted input.** Jinja2 `autoescape=True` is the only guard on values interpolated into templates and must stay on, and the CSP is never loosened (no `unsafe-inline`, no `unsafe-hashes`, no inline `style=`/`on*=` attributes). The full model is in `.claude/skills/render-exports/SKILL.md`; read it before touching `export/html.py`, the templates or `static/`.
- **`--private` is best-effort on render formats (html/markdown), NOT a sharing guarantee.** It fails loud when cwd is unresolvable instead of no-opping: the silent-privacy-no-op class shipped three times; never reintroduce it.
- **A shared artifact is SCOPED, not scrubbed.** The lake and the warehouse span every project on every machine in the lake, so anything handed to an agent or a person is generated for named projects only. A scoped warehouse build does not exist yet; until it does the warehouse stays on the machine. Lake, warehouse and archive output is never git-tracked and lives under home-anchored directories (`cli/utils.py`), never cwd.
- **Anything that sends transcript text off the machine is an ALLOWLIST that fails closed, verified by probes its author has not seen.** A blocklist's tests come from its own patterns and cannot fail. Build text for a third party with `include_thinking=False` whatever the flag says.

Method:

- **An agent transcript's task prompt is an `isMeta` user entry.** Skipping isMeta is right for a parent session and drops the most descriptive line of an agent file; render-format curation (`is_curated_out`) then discards it.
- **The project-boundary rule for the render formats has one copy**, `parsers/discovery.py::project_folder_for`, held by an expected-value oracle (`tests/test_all.py::TestProjectBoundaryRule`). It once had two that agreed with each other while both were wrong: agreement is not correctness.
- **A rare-event claim needs a sample larger than the event's inverse rate.** Scan the whole corpus and state the claim as a RATE with its measurement attached, not as an invariant.
- **A control that never ran gives no verdict, in either direction.** Before believing a mutation result, confirm the changed line is executable code and that the runner emitted a result line. A test must be able to fail on its rule alone: a rewritten-file test whose file was also shorter was held by the length rule and said nothing about the content rule.
- **Exit-code-only CLI flag tests are insufficient** -- assert the flag's actual effect, not just acceptance.
- **A removed name fails with a pointer, never silently.** Tombstones in `cli/__init__.py`; removed formats in `cli/utils.py::render_format`.
- **Ingesting a format: enumerate its syntaxes before writing the parser.** Resolve exactly or leave unresolved; prefix or substring matching invents edges.
- **No test reads the real Claude home, the real Antigravity data root or the developer's repositories through a default.** `paths.default_claude_home` and `parsers/antigravity/stores.py::default_root` are the two fallbacks and `tests/conftest.py` replaces both; the test helpers run the Claude Code lake with the repository read off or faked.

## Testing

- Full suite green with nothing skipped is the healthy state (the real-corpus canaries skip only on a machine with no `~/.claude` or `~/.gemini`).
- Warehouse tests are `tests/test_warehouse_*.py`; fixtures in the measured shapes are in `tests/helpers_warehouse.py`. Every warehouse test builds through the lake, as production does.
- Every test class says in its docstring what breaks if it is deleted.
- HTML export coverage is explicit assertions in `test_generate_html.py` / `test_html_css_coverage.py`. CSS classes used in templates MUST exist in `transcript.css` (Jinja2 won't warn); template variables render empty, not error -- assert on rendered output.
- Never use real usernames or personal paths in docstrings or fixtures -- always the generic placeholder style the existing fixtures use, with `# path-privacy: skip-file -- generic placeholder paths only` at the top of a file that needs absolute paths.
- A fixture for replay or forks models the measured shape: a copied call keeps its id and timestamp, and a fork's first own entry holds both the "Fork started" result and its prompt.
- A mutation control restores its file in a `finally` and compares bytes, one file at a time.
- Count entities, not entries: a transcript can repeat a result entry, so a count of entries overstates calls.

## DuckDB / parsing idioms

- `json_type()` to gate string-vs-array `$.content`, but INSIDE the cast (`CASE WHEN json_type(...) = 'ARRAY' THEN ...::JSON[] END`): a filter beside the cast is applied after it on DuckDB 2.0, which raises on string content. `CAST(json_extract(...) AS VARCHAR)` for raw JSON (`json_extract_string` mangles arrays). `unnest(list) WITH ORDINALITY` when you need block + index.
- Lambdas are `lambda x: expr`. DuckDB 2.0 rejects `x -> expr`; `tests/test_warehouse_cdc.py::TestSqlBindsWithoutTheSingleArrowLambda` holds both adapters to it.
- DuckDB DML via `conn.execute(...)` returns the affected-row count as a one-row result -- that is how step counts stay real (`warehouse/sql.py::fetch_scalar`).
- An in-memory DuckDB connection spills into `./.tmp` of the WORKING directory. Give any helper connection that reads real data a `temp_directory` (`warehouse/sources/antigravity.py::_helper`), and bound what one statement reads: a query over every transcript at once was killed for memory and left its spill in the repository, untracked and not ignored.
- A cleanup statement in a `finally` raises "transaction is aborted" when the statement before it failed inside a transaction, and that hides the first error. Suppress the cleanup, never the cause (`warehouse/merge.py`, `warehouse/cdc.py::registered`).
- Casting a string with a UTC offset to `TIMESTAMP` keeps the wall time and drops the offset. Use `warehouse/keys.py::utc_timestamp_sql`.
- A Parquet file's size says little about what its rows take in memory; read the uncompressed size from the footer (`warehouse/sources/claude_code.py::size_bytes`).
- Each DuckDB JSON function holds a parse of its whole input vector while it runs, so memory is the number of JSON functions over a column times the bytes of a vector. Read many fields of a line with one multi-path call (`json_extract_string(j, ['$.a', '$.b'])`), keep a window over narrow columns, and hand large lines over in small record batches (`warehouse/sources/claude_code.py::_ENTRY_SQL`, `TestMemory`).
- `conn.executemany` runs one row at a time. Seed or load with one set-based `INSERT ... SELECT`, or register an Arrow table (`warehouse/cdc.py::registered`).
- Stdlib `json` is the project convention; do not migrate to orjson.

## Workflow recipes

- **Before adding any table, view or loader**: check it against the three rules in `docs/WAREHOUSE.md`.
- **New warehouse table**: failing tests -> `CREATE TABLE` in `ddl.TABLES` with the lineage block; add it to `NATURAL_KEYS`, to `UNIT_SCOPED` if its rows belong to one unit, and its references to `RELATIONSHIPS` -> a `stg.*` table both adapters fill -> one loader in `load.py`, added to `LOADERS` -> `docs/WAREHOUSE.md` and `CHANGELOG.md`. An existing warehouse file is then refused and rebuilt.
- **Changing what an adapter reads**: bump its `extractor_version`, and test against a warehouse that already holds the rows.
- **New harness**: a contract document with measured claims -> a lake source (`parsers/<harness>/`) -> an adapter in `warehouse/sources/` -> its tools in `warehouse/vocab.py`. Nothing after staging changes.
- **Removing a feature**: grep imports/`__all__`/CLI registrations/tests; delete; leave a tombstone that points somewhere; update CHANGELOG and README; grep help text.
- **Versioning**: version in `pyproject.toml`, sync with `CHANGELOG.md` (`[Unreleased]` promotes on release) AND `PARSER_VERSION` in `src/ccutils/_version.py` (it stamps lake rows and every warehouse row's version). Semver, no major bumps without permission.
