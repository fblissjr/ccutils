"""The warehouse: one star schema for every harness and machine.

EXPERIMENTAL and outside semver. Design, keys, the CDC pipeline and what is
still open are in docs/WAREHOUSE.md. It is built from the lake and from
nothing else (`ccutils lake`, `ccutils warehouse build`). It replaced the v1
star schema, which was removed on 2026-11-23.

Layout:
    keys.py      one formula per surrogate key, Python and SQL forms
    vocab.py     the shared event kinds and the per-harness tool vocabulary
    ddl.py       every table, the natural keys, the declared relationships
    merge.py     insert / update / soft-delete by natural key, scoped to units
    cdc.py       source units, the plan, the build's run metadata
    load.py      one loader per table, reading staging only
    views.py     what depends on rows another unit holds
    sources/     one adapter per harness: discover units, fill staging
    build.py     the orchestrator
"""
