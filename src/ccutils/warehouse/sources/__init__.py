"""One adapter per harness.

An adapter does two things and nothing else: it lists its source units with
a fingerprint each, and it fills the `stg.*` tables for a batch of them.
Every table after staging is written by a harness-blind loader
(`warehouse/load.py`), so a harness is added here and nowhere else.

The staging contract an adapter owes, per unit of the batch:

- exactly one `stg.session` row, when the unit is a session
- `stg.session_workspace`: at most one row per path, and the session's
  `primary_workspace_path` is one of them
- `stg.event`: `native_event_id` unique within the unit
- `stg.tool_call`: `native_event_id` names an event of the same unit
- `stg.usage`: `native_usage_id` unique within the unit
- no thinking text when `include_thinking` is false
- paths absolute and normalised: no `file://`, no trailing slash

`stg.unit` is filled by the build, not by the adapter.
"""

from __future__ import annotations

from typing import Protocol

from ccutils.warehouse.cdc import Unit


class Adapter(Protocol):
    harness: str
    record_source: str
    # Bump when what `stage` writes for an unchanged source changes: every
    # unit is then read again (docs/WAREHOUSE_V2.md, "The CDC pipeline").
    extractor_version: int

    def discover(self) -> list[Unit]:
        """Every unit the source holds now, each with its fingerprint."""
        ...

    def scanned(self) -> set[tuple[str, str]]:
        """The (machine, harness) pairs `discover` covered. A watermarked
        unit of one of them that was not discovered is marked missing."""
        ...

    def stage(self, conn, units: list[Unit], *, include_thinking: bool) -> None:
        """Fill `stg.*` for `units`, inside the caller's transaction."""
        ...

    # Optional: `size_bytes(unit) -> int`, what the unit takes in memory when
    # staged. Asked only for units a build will load; without it the size
    # `discover` gave is used to bound a batch. Optional too: `close()`.
