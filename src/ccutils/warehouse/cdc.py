"""Unit-grain change capture and the build's run metadata.

A source unit is the smallest thing a harness lets us re-read whole: one
Claude Code transcript file, one Antigravity conversation. `etl.source_unit`
keeps one watermark row per unit, and a build reads a unit again only when
something that decides its rows differs from that watermark:

    fingerprint         what the adapter says about the source's state
    extractor_version   the adapter's own reading; a hash guards content and
                        not what is derived from it, so a widened reading
                        has to reach units whose source never changed
    include_thinking    a build setting that changes what a unit yields

A unit is always staged whole. Both harnesses rewrite history in place (a
cleared step, a replayed transcript), so a tail offset would be wrong.

A unit that is no longer discovered is `missing`: its rows stay, and its
session says the source is gone. Only scopes the discovery actually covered
can be marked, so a build of one harness says nothing about another.
"""

from __future__ import annotations

import contextlib
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator

import pyarrow as pa

from ccutils._version import PARSER_VERSION
from ccutils.warehouse import keys
from ccutils.warehouse.merge import MergeCounts


def utcnow() -> datetime:
    """Naive UTC, the form every TIMESTAMP column of the warehouse holds."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass(frozen=True)
class Unit:
    machine: str
    harness: str
    unit_kind: str
    unit_id: str
    store: str | None = None
    locator: str | None = None
    size_bytes: int = 0
    fingerprint: str = ""

    @property
    def unit_key(self) -> str:
        return keys.unit_key(self.machine, self.harness, self.unit_kind, self.unit_id)  # type: ignore[return-value]


@dataclass
class Plan:
    new: list[Unit] = field(default_factory=list)
    changed: list[Unit] = field(default_factory=list)
    reprocess: list[Unit] = field(default_factory=list)
    unchanged: list[Unit] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def to_load(self) -> list[Unit]:
        return [*self.new, *self.changed, *self.reprocess]

    @property
    def discovered(self) -> int:
        return len(self.new) + len(self.changed) + len(self.reprocess) + len(self.unchanged)


def plan_units(conn, discovered: Iterable[Unit], *, extractor_versions: dict[str, int],
               include_thinking: bool, scanned: set[tuple[str, str]]) -> Plan:
    """Sort discovered units against their watermarks.

    `scanned` is the (machine, harness) pairs discovery covered; a watermark
    outside them is left alone."""
    marks = {
        row[0]: row[1:]
        for row in conn.execute(
            "SELECT unit_key, fingerprint, extractor_version, include_thinking, status, machine, harness "
            "FROM etl.source_unit"
        ).fetchall()
    }
    plan = Plan()
    seen: set[str] = set()
    for unit in discovered:
        key = unit.unit_key
        if key in seen:
            raise ValueError(f"unit discovered twice: {unit.harness} {unit.unit_kind} {unit.unit_id!r} on {unit.machine}")
        seen.add(key)
        mark = marks.get(key)
        if mark is None:
            plan.new.append(unit)
            continue
        fingerprint, version, thinking, status, _, _ = mark
        if status != "loaded" or fingerprint != unit.fingerprint:
            # A failed unit is tried again; a missing one has come back.
            plan.changed.append(unit)
        elif version != extractor_versions[unit.harness] or thinking != include_thinking:
            plan.reprocess.append(unit)
        else:
            plan.unchanged.append(unit)
    plan.missing = sorted(
        key for key, (_, _, _, status, machine, harness) in marks.items()
        if key not in seen and status != "missing" and (machine, harness) in scanned
    )
    return plan


def batches(units: list[Unit], *, max_bytes: int, max_units: int) -> Iterator[list[Unit]]:
    """Cut units into batches of one harness, bounded by source bytes and by
    count. A unit larger than the bound is a batch of its own."""
    batch: list[Unit] = []
    size = 0
    for unit in units:
        full = batch and (
            unit.harness != batch[0].harness or len(batch) >= max_units or size + unit.size_bytes > max_bytes
        )
        if full:
            yield batch
            batch, size = [], 0
        batch.append(unit)
        size += unit.size_bytes
    if batch:
        yield batch


_UNIT_ROWS = pa.schema([
    ("unit_key", pa.string()), ("machine", pa.string()), ("harness", pa.string()), ("store", pa.string()),
    ("unit_kind", pa.string()), ("unit_id", pa.string()), ("locator", pa.string()), ("size_bytes", pa.int64()),
    ("fingerprint", pa.string()),
])


@contextmanager
def registered(conn, name: str, table: pa.Table):
    """Expose an Arrow table to SQL as `name` for the length of the block.

    Unregistering never raises: inside a transaction a failed statement has
    aborted, it would, and it would hide the error that matters."""
    conn.register(name, table)
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            conn.unregister(name)


def unit_rows(units: list[Unit]) -> pa.Table:
    """Units as an Arrow table, for one set-based statement instead of a loop."""
    return pa.Table.from_pylist(
        [{"unit_key": u.unit_key, "machine": u.machine, "harness": u.harness, "store": u.store,
          "unit_kind": u.unit_kind, "unit_id": u.unit_id, "locator": u.locator, "size_bytes": u.size_bytes,
          "fingerprint": u.fingerprint} for u in units],
        schema=_UNIT_ROWS,
    )


@dataclass
class Build:
    """One `run_build` call: its row in `etl.build` and its steps."""

    conn: Any
    build_id: str
    include_thinking: bool
    batch_no: int | None = None
    _order: int = 0

    @classmethod
    def start(cls, conn, *, include_thinking: bool, harnesses: list[str]) -> "Build":
        build_id = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO etl.build (etl_build_id, started_at, status, ccutils_version, include_thinking, harnesses) "
            "VALUES (?, ?, 'running', ?, ?, ?)",
            [build_id, utcnow(), PARSER_VERSION, include_thinking, ",".join(harnesses)],
        )
        return cls(conn=conn, build_id=build_id, include_thinking=include_thinking)

    def row_version(self, harness: str, extractor_version: int) -> str:
        """What a row written by this build says wrote it: the ccutils version
        and the harness's own extractor version, since one global version
        cannot say which contract a row was read under."""
        return f"{PARSER_VERSION}/{harness}:{extractor_version}"

    @contextmanager
    def step(self, name: str, *, kind: str, table: str | None = None, harness: str | None = None):
        """Record one step. Yields a `MergeCounts` the body fills. A step
        inside a batch's transaction is rolled back with it; `note_failure`
        then records what failed."""
        if kind not in ("stage", "merge", "check"):
            raise ValueError(f"unknown step kind {kind!r}")
        self._order += 1
        step_id = uuid.uuid4().hex
        self.conn.execute(
            "INSERT INTO etl.build_step (step_id, etl_build_id, batch_no, step_order, step_name, step_kind, "
            "table_name, harness, status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)",
            [step_id, self.build_id, self.batch_no, self._order, name, kind, table, harness, utcnow()],
        )
        counts = MergeCounts()
        yield counts
        self.conn.execute(
            "UPDATE etl.build_step SET status = 'success', completed_at = ?, rows_read = ?, rows_inserted = ?, "
            "rows_updated = ?, rows_soft_deleted = ? WHERE step_id = ?",
            [utcnow(), counts.rows_read, counts.rows_inserted, counts.rows_updated, counts.rows_soft_deleted, step_id],
        )

    def note_failure(self, name: str, *, harness: str, error: str, retried: bool = False) -> None:
        """A step row for something that failed, written after the rollback
        that removed the real one. `retried` marks a batch that was rolled
        back and then loaded one unit at a time: the build can still succeed,
        and the row is what says a batch did not load the first time."""
        self._order += 1
        now = utcnow()
        self.conn.execute(
            "INSERT INTO etl.build_step (step_id, etl_build_id, batch_no, step_order, step_name, step_kind, "
            "harness, status, started_at, completed_at, error_message) VALUES (?, ?, ?, ?, ?, 'stage', ?, ?, ?, ?, ?)",
            [uuid.uuid4().hex, self.build_id, self.batch_no, self._order, name, harness,
             "retried" if retried else "failed", now, now, error],
        )

    def record_plan(self, plan: Plan) -> None:
        self.conn.execute(
            "UPDATE etl.build SET units_discovered = ?, units_new = ?, units_changed = ?, units_reprocess = ?, "
            "units_unchanged = ?, units_missing = ? WHERE etl_build_id = ?",
            [plan.discovered, len(plan.new), len(plan.changed), len(plan.reprocess), len(plan.unchanged),
             len(plan.missing), self.build_id],
        )

    def mark_loaded(self, units: list[Unit], *, extractor_version: int, now: datetime) -> None:
        """Watermark a batch's units, inside the batch's transaction."""
        conn = self.conn
        with registered(conn, "_units_loaded", unit_rows(units)):
            conn.execute(
                "UPDATE etl.source_unit s SET store = u.store, locator = u.locator, size_bytes = u.size_bytes, "
                "fingerprint = u.fingerprint, extractor_version = ?, include_thinking = ?, status = 'loaded', "
                "error_message = NULL, first_loaded_at = COALESCE(s.first_loaded_at, ?), last_loaded_at = ?, "
                "last_build_id = ?, load_count = s.load_count + 1 "
                "FROM _units_loaded u WHERE s.unit_key = u.unit_key",
                [extractor_version, self.include_thinking, now, now, self.build_id],
            )
            conn.execute(
                "INSERT INTO etl.source_unit (unit_key, machine, harness, store, unit_kind, unit_id, locator, "
                "size_bytes, fingerprint, extractor_version, include_thinking, status, first_loaded_at, "
                "last_loaded_at, last_build_id, load_count) "
                "SELECT u.unit_key, u.machine, u.harness, u.store, u.unit_kind, u.unit_id, u.locator, u.size_bytes, "
                "u.fingerprint, ?, ?, 'loaded', ?, ?, ?, 1 FROM _units_loaded u "
                "WHERE NOT EXISTS (SELECT 1 FROM etl.source_unit s WHERE s.unit_key = u.unit_key)",
                [extractor_version, self.include_thinking, now, now, self.build_id],
            )

    def mark_failed(self, unit: Unit, *, extractor_version: int, error: str) -> None:
        """Record that a unit could not be loaded. Its fingerprint is not
        stored: whatever the warehouse holds for it is from an earlier load."""
        conn = self.conn
        updated = conn.execute(
            "UPDATE etl.source_unit SET status = 'failed', error_message = ?, last_build_id = ? WHERE unit_key = ?",
            [error, self.build_id, unit.unit_key],
        ).fetchone()[0]
        if not updated:
            conn.execute(
                "INSERT INTO etl.source_unit (unit_key, machine, harness, store, unit_kind, unit_id, locator, "
                "size_bytes, extractor_version, include_thinking, status, error_message, last_build_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'failed', ?, ?)",
                [unit.unit_key, unit.machine, unit.harness, unit.store, unit.unit_kind, unit.unit_id, unit.locator,
                 unit.size_bytes, extractor_version, self.include_thinking, error, self.build_id],
            )

    def mark_missing(self, unit_keys: list[str]) -> None:
        """A unit that is no longer discovered keeps its rows. Its watermark
        and its session say the source is gone; the session's hash is reset
        so a unit that comes back is written again."""
        if not unit_keys:
            return
        now = utcnow()
        conn = self.conn
        conn.execute("BEGIN")
        try:
            conn.execute(
                "UPDATE etl.source_unit SET status = 'missing', last_build_id = ? WHERE unit_key = ANY(?)",
                [self.build_id, unit_keys],
            )
            conn.execute(
                "UPDATE dim_session SET source_present = FALSE, hash_diff = 'source_missing', last_updated_at = ?, "
                "etl_build_id = ? WHERE unit_key = ANY(?) AND source_present IS DISTINCT FROM FALSE",
                [now, self.build_id, unit_keys],
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def complete(self, *, units_loaded: int, units_failed: int) -> str:
        status = "success" if units_failed == 0 else "partial"
        self.conn.execute(
            """
            UPDATE etl.build SET status = ?, completed_at = ?, units_loaded = ?, units_failed = ?,
                rows_inserted = s.ins, rows_updated = s.upd, rows_soft_deleted = s.del
            FROM (SELECT COALESCE(sum(rows_inserted), 0) AS ins, COALESCE(sum(rows_updated), 0) AS upd,
                         COALESCE(sum(rows_soft_deleted), 0) AS del
                  FROM etl.build_step WHERE etl_build_id = ? AND step_kind = 'merge' AND status = 'success') s
            WHERE etl_build_id = ?
            """,
            [status, utcnow(), units_loaded, units_failed, self.build_id, self.build_id],
        )
        return status

    def fail(self, error: str) -> None:
        self.conn.execute(
            "UPDATE etl.build SET status = 'failed', completed_at = ?, error_message = ? WHERE etl_build_id = ?",
            [utcnow(), error, self.build_id],
        )
