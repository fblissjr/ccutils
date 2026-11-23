"""The one way a row reaches a keyed warehouse 2.0 table.

Row-grain change capture: an inbound relation holding one row per natural
key is merged by updating rows whose content hash differs, inserting rows
that are new, and soft-deleting rows the batch no longer produces. The
natural key comes from `ddl.NATURAL_KEYS`.

Rules this module holds:

- **One row per natural key, or it raises.** A duplicate means the loader's
  projection does not emit the grain it declares, and only that loader knows
  which row should survive. Nothing is collapsed here.
- **Soft-delete is scoped to the batch's units.** Only a table in
  `ddl.UNIT_SCOPED` is soft-deleted, and only rows whose `unit_key` is in
  `stg.unit`. A dimension shared across units (a tool, a model, a workspace)
  is inserted and updated and never deleted: a batch that does not mention a
  tool says nothing about it.
- **A row is rewritten only when its content changed**, so
  `last_updated_at` and `etl_build_id` say when a row last changed, not when
  a build last ran.
- **NULL and the empty string hash differently.** Absent is not a value.

Identifiers are interpolated because DuckDB takes no placeholders for them;
every one comes from `ddl` or a loader, never from data.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from datetime import datetime

from ccutils.warehouse.sql import fetch_scalar
from ccutils.warehouse import ddl

_IDENT = re.compile(r"^[a-zA-Z_]\w{0,127}$")
# Stand-ins inside the hash input: a separator between columns and a marker
# for NULL, both control characters no transcript column is made of.
_SEP, _NULL = "chr(31)", "chr(30)"


class DuplicateNaturalKey(ValueError):
    """An inbound relation holds a natural key twice, or a NULL one."""


@dataclass
class MergeCounts:
    rows_read: int = 0
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_soft_deleted: int = 0


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"not a SQL identifier: {name!r}")
    return name


def hash_sql(columns: list[str]) -> str:
    """md5 over the columns' values; NULL and '' differ."""
    parts = f" || {_SEP} || ".join(f"COALESCE(CAST({_ident(c)} AS VARCHAR), {_NULL})" for c in columns)
    return f"md5({parts})"


def merge(conn, *, table: str, inbound_sql: str, columns: list[str], build_id: str,
          now: datetime, params: list | None = None) -> MergeCounts:
    """Merge `inbound_sql` into `table`.

    `inbound_sql` is a SELECT giving one row per natural key with the key,
    every name in `columns`, `record_source`, `row_version`, and `unit_key`
    when the table is unit-scoped. `now` is the UTC time stamped on what this
    call writes, passed in so one batch carries one time."""
    key = _ident(ddl.NATURAL_KEYS[table])
    _ident(table)
    scoped = table in ddl.UNIT_SCOPED
    payload = [_ident(c) for c in columns if c != key]
    carried = ([key, "unit_key"] if scoped else [key]) + payload
    inbound = f"_merge_{table}"
    conn.execute(
        f"CREATE OR REPLACE TEMP TABLE {inbound} AS "
        f"SELECT {', '.join(carried)}, record_source, row_version, {hash_sql(payload)} AS hash_diff "
        f"FROM ({inbound_sql}) q",
        params or [],
    )
    try:
        counts = MergeCounts(rows_read=fetch_scalar(conn, f"SELECT count(*) FROM {inbound}"))
        null_keys = fetch_scalar(conn, f"SELECT count(*) FROM {inbound} WHERE {key} IS NULL")
        dupes = fetch_scalar(
            conn, f"SELECT count(*) FROM (SELECT {key} FROM {inbound} GROUP BY 1 HAVING count(*) > 1)"
        )
        if null_keys or dupes:
            raise DuplicateNaturalKey(
                f"the rows for {table} hold {dupes} duplicate and {null_keys} NULL value(s) of its natural "
                f"key '{key}'. The loader's projection must emit one row per key; fix the projection, "
                "nothing is collapsed here."
            )

        assignments = ", ".join(f"{c} = i.{c}" for c in (["unit_key"] if scoped else []) + payload)
        counts.rows_updated = fetch_scalar(
            conn,
            f"""
            UPDATE {table} t SET {assignments},
                hash_diff = i.hash_diff, record_source = i.record_source,
                last_updated_at = ?, last_updated_by_version = i.row_version, etl_build_id = ?,
                is_deleted = FALSE, deleted_at = NULL
            FROM {inbound} i
            WHERE t.{key} = i.{key} AND (t.hash_diff IS DISTINCT FROM i.hash_diff OR t.is_deleted)
            """,
            [now, build_id],
        )
        counts.rows_inserted = fetch_scalar(
            conn,
            f"""
            INSERT INTO {table} (created_at, last_updated_at, created_by_version, last_updated_by_version,
                                 etl_build_id, record_source, hash_diff, {', '.join(carried)})
            SELECT ?, ?, i.row_version, i.row_version, ?, i.record_source, i.hash_diff,
                   {', '.join(f'i.{c}' for c in carried)}
            FROM {inbound} i
            WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE t.{key} = i.{key})
            """,
            [now, now, build_id],
        )
        if scoped:
            counts.rows_soft_deleted = fetch_scalar(
                conn,
                f"""
                UPDATE {table} t SET is_deleted = TRUE, deleted_at = ?, last_updated_at = ?, etl_build_id = ?
                WHERE NOT t.is_deleted
                  AND t.unit_key IN (SELECT unit_key FROM stg.unit)
                  AND NOT EXISTS (SELECT 1 FROM {inbound} i WHERE i.{key} = t.{key})
                """,
                [now, now, build_id],
            )
        return counts
    finally:
        # After a failed statement the transaction is aborted and this DROP
        # raises too; the rollback removes the table, and the first error is
        # the one worth reporting.
        with contextlib.suppress(Exception):
            conn.execute(f"DROP TABLE IF EXISTS {inbound}")
