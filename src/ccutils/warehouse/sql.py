"""Small SQL helpers the warehouse modules share."""

from __future__ import annotations


def fetch_scalar(conn, sql: str, params=None):
    """Run a query expected to return at least one row; return its first value.

    `fetchone()` is Optional, so subscripting it is unsound when a query can
    return no row. This raises RuntimeError with the SQL instead of an opaque
    `NoneType` error. A NULL inside a row is returned as None, not raised.
    DML returns its affected-row count this way, which is how step counts
    come from the statement that did the work.
    """
    cursor = conn.execute(sql, params) if params is not None else conn.execute(sql)
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError(f"Query returned no rows: {sql!r}")
    return row[0]
