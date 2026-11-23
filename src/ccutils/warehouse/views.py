"""Tier 4 of warehouse 2.0: views.

A view exists here because it encodes something a query over the tables
would get wrong (docs/ETL_ARCHITECTURE.md rule 3), and whatever depends on
rows another unit holds is a view and never a stored column: a unit can load
before the unit that explains it. No view carries an ORDER BY.
"""

from __future__ import annotations

VIEWS: dict[str, str] = {}


def create_views(conn) -> list[str]:
    for statement in VIEWS.values():
        conn.execute(statement)
    return list(VIEWS)
