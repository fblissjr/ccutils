"""The warehouse 2.0 build: discover, plan, stage, merge, check, commit.

One call is one row of `etl.build`. The steps, and why each is shaped the
way it is, are in docs/WAREHOUSE.md, "The CDC pipeline". In short:

    discover   every adapter lists its units with a fingerprint
    plan       units are sorted against `etl.source_unit`
    per batch  one transaction: stage the batch's units whole, run every
               loader, check required relationships, watermark the units,
               empty staging, commit
    missing    units no longer discovered keep their rows and are marked

A batch that fails is rolled back and its units are tried one at a time, so
one unreadable transcript costs one unit. Staging is emptied inside the
transaction, so raw staged text (thinking included) never outlives a batch.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from ccutils.warehouse.sql import fetch_scalar
from ccutils.warehouse import ddl, load
from ccutils.warehouse.cdc import Build, Plan, Unit, batches, plan_units, registered, unit_rows, utcnow

# Source bytes a batch may hold. Measured, not reasoned: staging reads a
# batch's transcripts into memory, and reading every transcript of the
# measured machine at once was killed for memory (CHANGELOG, "Unified
# analysis, first machine").
DEFAULT_BATCH_BYTES = 64 * 1024 * 1024
DEFAULT_BATCH_UNITS = 500


@dataclass
class BatchEvent:
    """What `on_batch` is told as each batch ends."""

    batch_no: int
    harness: str
    units: int
    units_done: int
    units_total: int
    failed: int


@dataclass
class BuildResult:
    build_id: str
    status: str
    units_discovered: int = 0
    units_new: int = 0
    units_changed: int = 0
    units_reprocess: int = 0
    units_unchanged: int = 0
    units_missing: int = 0
    units_loaded: int = 0
    units_failed: int = 0
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_soft_deleted: int = 0
    # Batches that were rolled back and loaded one unit at a time. Not a
    # failure by itself, and never silent: each is a row in etl.build_step.
    batches_retried: int = 0
    failures: list[tuple[Unit, str]] = field(default_factory=list)


def _clear_staging(conn) -> None:
    for table in ddl.STAGING_TABLES:
        conn.execute(f"DELETE FROM {table}")


def _load_batch(conn, build: Build, adapter, units: list[Unit], *, include_thinking: bool) -> None:
    """One batch, one transaction. Raises with nothing written when any step fails."""
    now = utcnow()
    version = build.row_version(adapter.harness, adapter.extractor_version)
    conn.execute("BEGIN")
    try:
        _clear_staging(conn)
        with registered(conn, "_batch_units", unit_rows(units)):
            conn.execute(
                "INSERT INTO stg.unit SELECT unit_key, machine, harness, store, unit_kind, unit_id, ?, ? "
                "FROM _batch_units", [adapter.record_source, version])
        with build.step("stage", kind="stage", harness=adapter.harness) as counts:
            adapter.stage(conn, units, include_thinking=include_thinking)
            counts.rows_read = fetch_scalar(conn, "SELECT count(*) FROM stg.event")
        for table, loader in load.LOADERS:
            with build.step(f"merge:{table}", kind="merge", table=table, harness=adapter.harness) as counts:
                done = loader(conn, build.build_id, now)
                counts.rows_read, counts.rows_inserted = done.rows_read, done.rows_inserted
                counts.rows_updated, counts.rows_soft_deleted = done.rows_updated, done.rows_soft_deleted
        with build.step("check_relationships", kind="check", harness=adapter.harness):
            ddl.check_required_relationships(conn, [u.unit_key for u in units])
        build.mark_loaded(units, extractor_version=adapter.extractor_version, now=now)
        _clear_staging(conn)
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def run_build(conn, adapters: list, *, include_thinking: bool = True,
              max_batch_bytes: int = DEFAULT_BATCH_BYTES, max_batch_units: int = DEFAULT_BATCH_UNITS,
              on_batch: Callable[[BatchEvent], None] | None = None) -> BuildResult:
    """Run one build over an open warehouse connection."""
    by_harness = {a.harness: a for a in adapters}
    if len(by_harness) != len(adapters):
        raise ValueError("one adapter per harness")
    build = Build.start(conn, include_thinking=include_thinking, harnesses=sorted(by_harness))
    try:
        discovered: list[Unit] = []
        scanned: set[tuple[str, str]] = set()
        for adapter in adapters:
            discovered.extend(adapter.discover())
            scanned |= adapter.scanned()
        plan: Plan = plan_units(
            conn, discovered, include_thinking=include_thinking, scanned=scanned,
            extractor_versions={h: a.extractor_version for h, a in by_harness.items()},
        )
        build.record_plan(plan)

        loaded = 0
        retried = 0
        failures: list[tuple[Unit, str]] = []
        todo = sorted(plan.to_load, key=lambda u: (u.harness, u.machine, u.unit_id))
        # An adapter that can say what a unit takes in memory is asked, for
        # the units that will be loaded and no others.
        todo = [
            replace(u, size_bytes=by_harness[u.harness].size_bytes(u)) if hasattr(by_harness[u.harness], "size_bytes") else u
            for u in todo
        ]
        for batch_no, batch in enumerate(batches(todo, max_bytes=max_batch_bytes, max_units=max_batch_units), 1):
            build.batch_no = batch_no
            adapter = by_harness[batch[0].harness]
            failed_here = 0
            try:
                _load_batch(conn, build, adapter, batch, include_thinking=include_thinking)
                loaded += len(batch)
            except Exception as batch_error:
                # The batch is rolled back whole. Find the unit that broke it
                # by loading each alone; the others are not made to wait.
                singles = batch if len(batch) > 1 else []
                error = f"{type(batch_error).__name__}: {batch_error}"
                if singles:
                    retried += 1
                    build.note_failure("batch", harness=adapter.harness, error=error, retried=True)
                else:
                    failures.append((batch[0], error))
                    failed_here += 1
                    build.note_failure("batch", harness=adapter.harness, error=error)
                    build.mark_failed(batch[0], extractor_version=adapter.extractor_version, error=error)
                for unit in singles:
                    try:
                        _load_batch(conn, build, adapter, [unit], include_thinking=include_thinking)
                        loaded += 1
                    except Exception as unit_error:
                        error = f"{type(unit_error).__name__}: {unit_error}"
                        failures.append((unit, error))
                        failed_here += 1
                        build.note_failure("batch", harness=adapter.harness, error=error)
                        build.mark_failed(unit, extractor_version=adapter.extractor_version, error=error)
            if on_batch is not None:
                on_batch(BatchEvent(batch_no, adapter.harness, len(batch), loaded + len(failures), len(todo), failed_here))
        build.batch_no = None
        refreshed = load.refresh_derived_dimensions(conn, build.build_id, utcnow())
        for table, rows in refreshed.items():
            if rows:
                with build.step(f"refresh:{table}", kind="merge", table=table) as counts:
                    counts.rows_updated = rows
        build.mark_missing(plan.missing)
        status = build.complete(units_loaded=loaded, units_failed=len(failures))
    except BaseException as e:
        build.fail(str(e) or type(e).__name__)
        raise

    row = conn.execute(
        "SELECT rows_inserted, rows_updated, rows_soft_deleted FROM etl.build WHERE etl_build_id = ?",
        [build.build_id],
    ).fetchone()
    return BuildResult(
        build_id=build.build_id, status=status, units_discovered=plan.discovered, units_new=len(plan.new),
        units_changed=len(plan.changed), units_reprocess=len(plan.reprocess), units_unchanged=len(plan.unchanged),
        units_missing=len(plan.missing), units_loaded=loaded, units_failed=len(failures),
        rows_inserted=row[0], rows_updated=row[1], rows_soft_deleted=row[2], batches_retried=retried,
        failures=failures,
    )


WAREHOUSE_FILE = "warehouse.duckdb"


def build_warehouse(output_dir: Path | str, adapters: list, **options) -> BuildResult:
    """Open (or create) `<output_dir>/warehouse.duckdb` and run one build."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    conn = ddl.open_warehouse(output_dir / WAREHOUSE_FILE)
    try:
        return run_build(conn, adapters, **options)
    finally:
        conn.close()
        for adapter in adapters:
            close = getattr(adapter, "close", None)
            if close is not None:
                close()
