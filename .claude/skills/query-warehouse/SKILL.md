---
name: query-warehouse
description: Query the ccutils warehouse (warehouse.duckdb, Claude Code and Antigravity in one star schema built from the lake) to answer questions about agent sessions, turns, tool calls, errors, token usage, subagents, projects or build health. Use when the user asks an analytical question about their Claude Code or Antigravity history, wants SQL against the warehouse, or needs one built first. Covers locating or building it, which table or view answers what, and the filters that produce silently wrong answers when left out.
---

# Querying the ccutils warehouse

The design, every table and view, and the tested starting queries are in
`docs/WAREHOUSE.md`. This skill routes to it; it does not repeat it.

## 1. Locate or build it

Default file: `~/.ccutils/warehouse/warehouse.duckdb`. None there?

```bash
uv run ccutils warehouse build --archive   # archive this machine's harnesses into the lake, then build
uv run ccutils warehouse build             # build from the lake as it is
```

Both are incremental: a unit whose source did not change is not read.
Open it read-only, so a query never holds a lock against a build:

```bash
uv run python -c "import duckdb; c = duckdb.connect('$HOME/.ccutils/warehouse/warehouse.duckdb', read_only=True); print(c.sql('SELECT ...'))"
uv run ccutils open                         # the DuckDB UI, for the user (needs the duckdb CLI)
```

A file written by another schema version is refused (`WarehouseSchemaMismatch`):
rebuild it, there are no migrations. The lake is what makes that lossless.

## 2. Route the question

| Question is about... | Start here |
|---|---|
| Which sessions exist, in which project, on which machine | `semantic_session` (it carries `project_name`; `dim_session` does not) |
| One project across harnesses and machines | `semantic_project`, `semantic_session` |
| What happened in a session, in order | `fact_event` ordered by `ordinal, sub_ordinal` |
| Turns: what started each, how much it took | `semantic_turn` |
| Tool calls, results, errors | `fact_tool_call` joined to `dim_tool` (`tool_category`) |
| Tokens per model or session | `fact_usage` joined to `dim_model` |
| Subagents and their parents | `dim_session` (`session_kind = 'subagent'`, `parent_session_key`, `depth`, `agent_type`); join from the child |
| Which repository and branch a directory was | `bridge_session_workspace`, `semantic_workspace` |
| Did the build work, what did it change | `etl.build`, `etl.build_step`, `etl.source_unit`, `etl.relationship_violations` |

The queries for each are in `docs/WAREHOUSE.md`, "Reading it", and
`tests/test_warehouse_recipes.py` binds every one against the schema.

## 3. Filters a query gets wrong without being told

- **`is_deleted` and `is_inherited` are different filters, and most
  questions need both.** `NOT is_deleted` drops rows the current reading of
  the source no longer produces. `is_inherited IS NOT TRUE` drops history
  another session made (a fork's copied prefix). Anything that counts what a
  session did needs the second.
- **`source_present = FALSE` is not deleted.** The harness removed the
  transcript; the lake kept it and so does the warehouse.
- **A paired tool result is not an event.** It is on its call's row in
  `fact_tool_call` (`result_text`, `is_error`, `result_at`). Only a result
  whose call is not in the transcript is a `tool_result` event.
- **Never join on a call id alone.** A `tool_use` id repeats inside one
  transcript; keys are `event_key` and `session_key`.
- **A Claude Code user message is its text and image blocks together**:
  `text` is the text, `payload_json` the images as stated.
- **Thinking**: `has_thinking` counts blocks; `thinking_text` is there for a
  minority of Claude Code blocks (`docs/JSONL_CONTRACT.md` claim 5) and never
  when the build ran with `--no-thinking`.
- **`input_tokens` is uncached input** in both harnesses; cache reads and
  writes are their own columns. `fact_usage` holds a response's final usage,
  once.
- **An agent's identity is its file**, `session_native_id`, never the
  `sessionId` inside its lines (that is the parent's).
- **A scratch-directory session has no project** (most SDK and plugin runs).
  `project_name IS NULL` there is a known gap, not missing data.

## 4. Before handing results to anyone

The warehouse spans every project of every machine in the lake. Anything
given to another person or agent is generated for the named projects only;
`--private` is not a boundary (`CLAUDE.md`, "A shared artifact is SCOPED").
