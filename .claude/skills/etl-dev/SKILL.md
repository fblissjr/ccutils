---
name: etl-dev
description: Extend or modify the ccutils warehouse and the lakes it is built from — adding a table, view or loader, changing what a harness adapter reads, changing a key, adding a lake source or a new harness. Use for any change under src/ccutils/warehouse/ or src/ccutils/parsers/ (lake.py, claude_code/, antigravity/). Routes to the rules and the checklist so classes of bugs that already shipped (a key too short, a derived value stored, a reading change that never reaches old units, an adapter that holds a whole transcript's JSON in memory) do not recur.
---

# Warehouse and lake development

Always TDD: failing test, watch it fail, make it pass. Full suite:
`uv run pytest tests/ --confcutdir=tests`. Commit test, implementation and
docs together. Warehouse tests build through the lake, as production does
(`tests/helpers_warehouse.py`).

## Route by task

| Task | Read |
|---|---|
| Anything in `src/ccutils/warehouse/` | `docs/WAREHOUSE.md` first: its three rules ("Rules for adding to it"), keys, relationships, the CDC pipeline |
| New table, view or loader | `CLAUDE.md`, "Workflow recipes", then the three rules. A view exists only because it encodes something a query would get wrong |
| Changing what an adapter reads | bump its `extractor_version`, and verify against a warehouse that already holds the rows, not only a fresh build |
| A key, or what identifies a session or an event | `docs/WAREHOUSE.md`, "Identity and keys"; `CLAUDE.md`, "Key a table on its whole identity" |
| What a Claude Code transcript states, and what it does not | `docs/JSONL_CONTRACT.md` (each claim with its measurement and its canary), before writing a parser, a reading or a fixture |
| What Antigravity stores | `docs/ANTIGRAVITY_CONTRACT.md`; its lake reads an allowlist (`parsers/antigravity/stores.py`) |
| A new harness | `CLAUDE.md`, "New harness": a contract, a lake source, an adapter, its tools in `warehouse/vocab.py`; nothing after staging changes |
| What is decided, open or next | `docs/ROADMAP.md`. Read "Decisions that should not be relitigated" before designing |

## Checking a change on real data

Fixtures are kilobytes and the corpus is gigabytes. Before calling a change
to an adapter done, build a scratch lake and warehouse from a copy of real
transcripts (a `projects/` tree under a scratch home, `ccutils lake
claude_code --source <home> -o <scratch>`, `ccutils warehouse build --lake
<scratch> -o <scratch>`) and compare a re-derivation from the raw lines with
what landed. Measure peak memory too (`/usr/bin/time -f %M`): DuckDB's JSON
functions each hold a parse of a whole vector, so the count of them over a
line, and any window over wide rows, decides what a large transcript needs
(`warehouse/sources/claude_code.py`, `_ENTRY_SQL`).

## The rules are in `CLAUDE.md`

The contracts that hold everywhere (one merge per keyed table with one row
per natural key, one loader per table, no keys declared, no migrations,
derived values as views, `--no-thinking` on every surface, the lake as an
archive) live in `CLAUDE.md`, loaded in every session. They are not
repeated here: a second copy went stale the first time one of them changed.
