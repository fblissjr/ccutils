<!-- path-privacy: skip-file -- documents ~/.claude/projects as a CLI default inside fenced help output, where a per-line marker would render literally -->
# ccutils

Agent transcript analytics: browsable HTML/markdown transcripts of Claude Code sessions, an archive (the lake) of what Claude Code and Google Antigravity write, and one DuckDB star-schema warehouse built from that archive, incrementally, for both.

> **Origin:** This project began as a fork of Simon Willison's [claude-code-transcripts](https://github.com/simonw/claude-code-transcripts). It has since diverged significantly with star schema analytics, modular architecture, and as a broader Claude utility.

## Installation

```bash
uv tool install -e .
```

Or run without installing:

```bash
uv run ccutils --help
```

## Quick Start

```bash
# Interactive two-phase picker - select projects, then sessions
ccutils

# Convert a single session file (opens in browser)
ccutils session.jsonl

# Archive both harnesses into the lake and build the warehouse (experimental)
ccutils warehouse build --archive

# Again later: only what changed is archived, and only that is read
ccutils warehouse build --archive

# Open what you built
ccutils open
```

## Commands

One command converts; the others archive, build and open.

| Invocation | What it does |
|---|---|
| `ccutils` | Interactive picker -- **the default**, no subcommand needed |
| `ccutils PATHS...` | Convert exactly the session files you name |
| `ccutils --source` | Convert every session under a directory (the Claude projects dir by default) |
| `ccutils import` | Import a Claude.ai account export (Settings > Privacy > Export) |
| `ccutils lake` | Archive a harness's transcripts into the Parquet lake: `claude_code`, `antigravity`, or `all` (experimental) |
| `ccutils warehouse build` | Build the warehouse from the lake: Claude Code and Antigravity in one star schema, incrementally (experimental) |
| `ccutils open` | Open the built warehouse in the DuckDB SQL UI |

A conversion that skips a session (it is reported, and the others still
load) writes everything it can and then exits 1, so a script can tell a
partial build from a complete one.

Removed in 0.20.0, with no aliases: `local` and `all` were one operation
split by scope, and the split is what let their behaviour drift apart --
global post-loop sources ran on one path and not the other. `convert` was a
hidden duplicate of `local` and is now the name of the single conversion
command. `web` and `schema` were deleted outright: one read a different data
source through an undocumented API, the other was a generic JSON
introspector, and neither had a path to the warehouse. The old names fail
with a pointer rather than silently redirecting.

Removed on 2026-11-23, with the v1 warehouse: the `duckdb`, `json` and
`both` conversion formats, `ccutils audit` and `ccutils guide`. Conversion
renders transcripts; the warehouse is built from the lake by `ccutils
warehouse build`. The removed names and formats exit 2 and say so.

### Converting sessions (default)

The default command. With no arguments, launches a two-phase interactive picker (projects then sessions). Pass a session file to convert it directly.

Thinking blocks and subagent sessions are included by default.

```bash
ccutils                                          # Interactive picker (writes to <archive>/picked/)
ccutils session.jsonl                            # Convert one file, open in browser
ccutils a.jsonl b.jsonl -o ./out                 # Convert several
ccutils session.jsonl --format markdown -o ./out # One .md per session (quick sharing)
ccutils -p myproject                             # Filter by project name
ccutils --flat                                   # Single-list picker mode
ccutils --no-thinking --no-subagents             # Exclude thinking blocks / related agent sessions
```


### Converting everything

Batch convert every session. Agents and thinking blocks included by default.

```bash
ccutils --source -o ./archive                    # Flat HTML archive: index + one file per session
ccutils --source --format markdown -o ./md-archive   # One .md per session, per-project tree
ccutils --source --no-subagents --no-thinking    # Exclude agents and thinking (any format)
ccutils --source --dry-run                       # Preview without converting
```

### import

Import Claude.ai web conversation exports (the ZIP/directory from Settings > Privacy). HTML output only.

```bash
ccutils import ./my-claude-export --open         # HTML, opens in browser
ccutils import ./export --interactive            # Pick conversations
ccutils import ./export --list                   # List without converting
```

### Exploring the warehouse

DuckDB ships its own local UI, which is a better SQL notebook than anything
worth wrapping, so `ccutils open` launches it rather than reimplementing it:

```bash
ccutils open                      # the default warehouse
ccutils open -o ./somewhere       # a warehouse you built elsewhere
duckdb -ui ~/.ccutils/warehouse/warehouse.duckdb   # or drive it yourself
```

It launches; it does not build. With no warehouse there it says so and tells
you the command that would create one. The first run fetches the `ui`
extension (one-time, needs network). Queries to start from are in
[docs/WAREHOUSE.md](docs/WAREHOUSE.md), "Reading it".

### lake (experimental)

```bash
ccutils lake all --decode                   # archive both harnesses; only what changed is written
ccutils lake claude_code                    # Claude Code transcripts, byte for byte, plus each agent's sidecar
ccutils lake claude_code --no-repo-read     # ...without looking at the working directories' repositories
ccutils lake antigravity                    # mirror Google Antigravity's store into ~/.ccutils/lake/machine=<name>/
ccutils lake antigravity --machine desk     # name this machine (once; the lake remembers, default: the hostname)
ccutils lake antigravity --store antigravity-cli -o DIR
ccutils lake antigravity --decode           # ...then derive readable tables and views beside it
ccutils lake antigravity --decode --verbose # a line on stderr per unit as it is written or decoded
```

On a terminal the command redraws one progress line in place, naming the
unit it is working on, and removes it before the summary. `-v`/`--verbose`
prints a line per unit that was written, marked gone or decoded, with its
row counts, and says nothing about units that did not change. Both go to
stderr; with neither a terminal nor the flag (a scheduler, a pipe) nothing
is added.

**One lake, every machine.** The lake base (`~/.ccutils/lake`) holds a
directory per machine, `machine=<name>/`, with that machine's whole lake
inside: every harness, its manifest and lock, and what is decoded from it.
A run writes only its own machine's directory. To read two machines
together, copy one machine's directory into the other's base and run
`--decode` there; the views read every `machine=*` directory and carry a
`machine` column, and no run ever touches a directory that is not its own:

```bash
rsync -a otherhost:.ccutils/lake/machine=laptop/ ~/.ccutils/lake/machine=laptop/
ccutils lake antigravity --decode
```

The name lives in the path and nowhere else, so nothing in the archive is
rewritten to add it. A lake written before this (directly under the base)
is moved into its machine's directory whole on the next run.

Mirrors another harness's native transcript store into a Parquet lake, Tier 1
only (no warehouse). For Antigravity that is every table of every
`conversations/<id>.db` (SQLite of protobuf blobs, kept as bytes), the
conversation index, the brain files (transcripts, agent messages, tool
outputs, artifacts, the per-conversation `.git` snapshot history; media as
inventory only), and the encrypted legacy `.pb` files as ciphertext. Nothing
is decoded yet. The lake is an archive: unchanged units are skipped, and
nothing it held leaves the current tree. Rows the app deleted (a
conversation, its summary row, a brain file) stay with `source_present =
false`, and a conversation that was reverted keeps its old snapshot under
`_superseded/`. A step the CLI has emptied in place keeps its full row
beside the emptied one, also `source_present = false`, so `steps` can hold
more than one row for an `idx`. Reads are an
allowlist, so the OAuth tokens beside the data are never opened; the lake is
still private data. **Experimental:** the command and the layout are outside
semver until declared stable. Store map and measured claims:
[docs/ANTIGRAVITY_CONTRACT.md](docs/ANTIGRAVITY_CONTRACT.md); design and
phases: [docs/HARNESS_ARCHITECTURE.md](docs/HARNESS_ARCHITECTURE.md).

```sql
-- DuckDB over the lake; union_by_name because a drifted file can carry extra columns
SELECT store, step_type, count(*)
FROM read_parquet('~/.ccutils/lake/machine=*/antigravity/*/conversations/*/steps.parquet', union_by_name = true)
WHERE source_present          -- the source's current rows; drop it to add what the app has since
                              -- deleted, and the fuller version of every step it emptied
GROUP BY ALL ORDER BY 3 DESC;
```

**Reading it: `--decode`.** The lake is bytes. `--decode` derives a second
tree from it, `machine=<name>/antigravity-decoded/`, and never writes inside
the archive: one `step.parquet` and one `transcript_line.parquet` per
conversation. It then writes `~/.ccutils/lake/antigravity.duckdb`, a DuckDB
file holding only views, over every machine under the base.
Deleting that tree loses nothing; the next `--decode` rebuilds it, and only
the conversations that changed. Steps are read by protobuf field number,
each reading a measured claim in `docs/ANTIGRAVITY_CONTRACT.md` (17, 18).
`--no-thinking` writes no thinking text into anything derived (the lake
itself still holds it).

```bash
duckdb -readonly ~/.ccutils/lake/antigravity.duckdb
```

Every view's first column is `machine`, and a conversation or step is keyed with it: the same conversation id on two machines is two rows, and nothing joins across machines.

| View | One row is | What it settles for you |
|---|---|---|
| `antigravity_conversations` | a conversation on a machine | parent, depth and agent name as the app states them; `is_pruned` for one the app has deleted and the lake still holds; `project`, the repository's name in lower case, which is what stays the same when one repository sits at different paths on two machines and is cloned from different remotes (`project_source` says whether it came from the stated repository or, failing one, the workspace's directory name; `repo_slug`, `git_remote`, `git_branch` and `project_path` are beside it) |
| `antigravity_steps` | a step | one row per step however many versions the lake kept; `text`, `thinking` and `tool_output` read from the database, else the fuller row the lake kept, else the brain transcript, with a `*_source` column saying which; `is_inherited` for steps a fork replayed |
| `antigravity_tool_calls` | a tool call with its result | keyed on the step, because a call id repeats; both encodings, a `GENERIC` step and the per-tool step types older conversations hold (`step_type_name` says which). For the older ones the output is read from the brain transcript; their bodies are not decoded yet. `is_error` is never NULL, and is true for a call answered by an error message step, whose message is `error_text` |
| `antigravity_usage` | a step's stated token counts | a fork's inherited responses left out, so a sum counts each once; `step_type_name` separates a model response from a checkpoint, which states the usage of its own call and no model |
| `antigravity_tasks` | a background task | the command that started it, its exit code and its log, which share only a step index: `outcome` is `finished`, `canceled`, or NULL when nothing reported it; the launch columns are NULL when a revert left the log behind; `log_text` is the whole log |

```sql antigravity
SELECT strftime(created_at, '%Y-%m') AS month, count(*) AS responses,
       sum(input_tokens) AS input, sum(cache_read_tokens) AS cache_read, sum(output_tokens) AS output
FROM antigravity_usage GROUP BY 1 ORDER BY 1;
```

Background commands that failed, newest first:

```sql antigravity
SELECT conversation_id, idx, started_at, exit_code, left(tool_args, 120) AS command
FROM antigravity_tasks
WHERE outcome = 'finished' AND exit_code <> 0
ORDER BY started_at DESC LIMIT 20;
```

One project across machines, by day:

```sql antigravity
SELECT c.project, c.machine, s.created_at::DATE AS day,
       count(DISTINCT c.conversation_id) AS conversations, count(*) AS steps
FROM antigravity_steps s JOIN antigravity_conversations c USING (machine, conversation_id)
WHERE c.project IS NOT NULL AND s.is_inherited IS NOT TRUE
GROUP BY ALL ORDER BY day DESC, steps DESC LIMIT 30;
```

To catch up on one conversation, the prompts and the written replies in
order. A lake run first makes it current; an agent reading the brain
transcript by hand gets the same rows, wrapped in the app's markup and only
until the app prunes the conversation:

```sql antigravity
SELECT idx, created_at, step_type_name, left(text, 200) AS said
FROM antigravity_steps
WHERE conversation_id = (SELECT conversation_id FROM antigravity_conversations
                         ORDER BY last_modified_time DESC LIMIT 1)
  AND step_type_name IN ('USER_INPUT', 'PLANNER_RESPONSE') AND text IS NOT NULL
ORDER BY idx;
```

A value read from the transcript is the transcript's form of it: user,
system and tool text arrive wrapped, and long values can be cut
(`transcript_is_truncated`). Not decoded yet: exit codes, model id strings,
agent-to-agent messages, artifacts. Experimental like the lake: the tree's
layout and the views are outside semver.

**Run it on a schedule.** The `agy` CLI deletes old conversations on its own
once enough newer ones exist, brain directory included, and has no setting
for it (`docs/ANTIGRAVITY_CONTRACT.md` claim 13). It also empties the body
of old steps while a conversation is still going (claim 16), and the lake
can only keep a body it read before that happened. So run it often: hourly
costs little, because a run that changes nothing takes seconds and one that
is interrupted is picked up by the next. With systemd (a user timer, no
root):

```ini
# ~/.config/systemd/user/ccutils-lake-antigravity.service
[Service]
Type=oneshot
ExecStart=/path/to/uv run --project /path/to/ccutils ccutils lake antigravity

# ~/.config/systemd/user/ccutils-lake-antigravity.timer
[Timer]
OnCalendar=hourly
Persistent=true
[Install]
WantedBy=timers.target
```

then `systemctl --user enable --now ccutils-lake-antigravity.timer`. On
macOS a `launchd` agent with `StartCalendarInterval` does the same job.

### warehouse build (experimental)

**EXPERIMENTAL.** Claude Code and Antigravity in one star schema, for every
machine in the lake. The schema and the command may change and are not
covered by semver. Design: [docs/WAREHOUSE.md](docs/WAREHOUSE.md).

```bash
ccutils warehouse build --archive    # archive this machine, then build
ccutils warehouse build              # build from the lake as it is
ccutils warehouse build --harness claude_code --no-thinking
```

The warehouse is built from the lake and from nothing else. Both harnesses
delete what they wrote (Claude Code removes a session's transcript while its
agents' files stay), so the lake is what a rebuild can rely on, and another
machine's sessions arrive by copying its `machine=<name>` directory into the
lake base.

| Option | Effect |
|---|---|
| `-o DIR` | Where `warehouse.duckdb` goes. Never put it in a working tree: it spans every project |
| `--lake DIR` | The lake base to build from, every machine in it |
| `--harness NAME` | Build one harness; the other's rows are left as they are |
| `--no-thinking` | Store no thinking text, and re-read what was loaded with it so stored text is removed |
| `--batch-mb N` | Megabytes of transcripts loaded per batch. Staging needs several times that in memory, and a transcript larger than it is a batch of its own, so the largest transcript sets the peak |
| `--archive` | First archive this machine's harnesses into the lake, as `ccutils lake all --decode` does |
| `--machine`, `--claude-home`, `--gemini-home`, `--no-repo-read` | With `--archive`: what to archive, and under which name |

Both steps are incremental without being asked. The lake skips a unit whose
source is unchanged. The build keeps one watermark per unit (a transcript, a
conversation on a machine) and reads a unit again only when its lake copy,
the reader's own version or the thinking setting changed; inside a unit only
rows whose content changed are rewritten, and every row says which build last
changed it.

**The repository read.** A Claude Code transcript states a working directory
and no repository. To name a session's project, the Claude Code lake run
looks at each directory once and archives which repository it was in. It
runs nothing: it reads `.git/config` and `.git/HEAD`, follows no symlink,
and drops any user or password from the remote URL. `--no-repo-read` turns
it off; projects are then named from what Antigravity states about the same
directories, and failing that from the directory's name.

Exits 1 when a unit could not be loaded; the rest is loaded, the failure is
in `etl.source_unit`, and the next build tries it again. A file written by
another version of the schema is refused: delete it and build again.

## Export Formats

Two formats: `html` and `markdown`. Both render transcripts and skip warmup and no-summary sessions, for a curated browsing archive. The warehouse is not an export format: it takes every session, from the lake (`ccutils warehouse build`).

### HTML Transcripts

One self-contained `.html` file per session -- styling and script inlined and
pinned by sha256 in a strict CSP, so a transcript is a single file you can
open from disk or send to someone. Batch output is flat: one filterable
`index.html` plus one file per session; projects are a filter over the one
list, not a page tree. In-page navigation is a collapsible prompt list plus a
client-side filter box (no network calls -- the old fetch-based search
silently returned zero results when opened from `file://`).

```bash
ccutils -o ./transcript --open
ccutils --source -o ./archive               # Flat archive: index + one file per session
```

## Keeping the lake and the warehouse private

The lake and the warehouse hold unredacted transcripts for every project on
the machine, and transcripts can contain secrets an agent printed. Both
default to directories under `~/.ccutils`, deliberately outside any checkout,
and neither is ever written under the current directory. To keep them
encrypted at rest, point `-o` and `--lake` at an encrypted volume:

```bash
# macOS, one time: a password-protected, AES-256 encrypted sparse image.
hdiutil create -size 20g -type SPARSE -encryption AES-256 -fs APFS -volname CCArchive cc-archive.sparseimage

# Each run: mount (prompts for the password), archive and build, detach.
hdiutil attach cc-archive.sparseimage
ccutils warehouse build --archive --lake /Volumes/CCArchive/lake -o /Volumes/CCArchive/warehouse
hdiutil detach /Volumes/CCArchive
```

**On another volume.** Either pass `--lake` and `-o`, or move `~/.ccutils`
to the volume and leave a symlink in its place; both work, and the Antigravity
views database keeps naming the lake through the link. With the volume
unmounted every command stops before writing anything and says the link's
target is not there, so a second lake is never started on the internal disk.
The lake is the only copy of what the harnesses have since deleted: while it
is unreachable nothing is archived, and whatever they prune in the meantime
is gone. Do not put the warehouse on a network share; DuckDB needs real file
locking.

`--private` is best-effort and applies to the render formats only. A
warehouse built for handing over (named projects only) does not exist yet;
until it does, the warehouse stays on the machine.

## Common Options

```bash
# Output
-o, --output PATH          Output DIRECTORY, always.
                           Default: ~/.ccutils/claude-archive -- deliberately
                           outside any checkout (single-file conversion with
                           no -o still uses a temp dir)
-s, --source [PATH]        Convert every session under PATH instead of
                           picking. With no value, the Claude projects dir.
                           Mutually exclusive with PATHS
--format FORMAT            html (default) or markdown
--open                     Open result in browser

# Content (included by default -- use flags to exclude)
--no-thinking              Exclude thinking from the rendered output
--no-subagents             Exclude related agent sessions
--include-temp-sessions    Include sessions whose cwd is under the OS temp
                           directory (excluded by default -- typically
                           sandboxed/ephemeral tooling like eval harnesses,
                           not real projects)
--private                  Sanitize file paths for sharing (best-effort)

# Selection
--flat                     Flat single-list mode (picker)
--expand-chains            Show individual sessions in resumed chains (picker)
-p, --project TEXT         Filter by project name
--dry-run                  Preview without converting (--source)

# Batch processing (--source)
-q, --quiet                Suppress output except errors
--no-search-index          Deprecated no-op (there is no search index); accepted for compatibility
```

## Documentation

- [Harness Architecture](docs/HARNESS_ARCHITECTURE.md) -- ingesting transcript sources other than Claude Code: principles, tiers, phases.
- [The warehouse](docs/WAREHOUSE.md) -- the two-harness star schema: what was measured, keys, tables, the CDC pipeline, the repository read, queries to start from.
- [JSONL Contract](docs/JSONL_CONTRACT.md) -- what is assumed about Claude Code's transcript format, each claim with its measurement.
- [Antigravity Contract](docs/ANTIGRAVITY_CONTRACT.md) -- where Antigravity stores everything and the measured claims the lake relies on.

## Development

```bash
uv run pytest tests/ --confcutdir=tests   # Full suite, in parallel (-n0 to run serially)
uv run ccutils --help                     # Run development version
uv run pytest --cov=ccutils               # Coverage
```

Project conventions and hard-won pitfalls live in `CLAUDE.md`.

## License

Apache-2.0
