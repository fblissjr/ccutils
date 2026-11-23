"""The warehouse 2.0 merge: insert, update, soft-delete, by natural key.

`merge.merge` is the one way a row reaches a keyed table. It is the row-grain
half of the CDC pipeline (docs/WAREHOUSE_V2.md): a row is rewritten only when
its content hash differs, and a row is soft-deleted only when it belongs to a
unit of the batch being loaded and that batch no longer produces it.
"""

from datetime import datetime

import duckdb
import pytest

from ccutils.warehouse import ddl, merge

NOW = datetime(2026, 1, 2, 3, 4, 5)
LATER = datetime(2026, 1, 3, 3, 4, 5)


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _stage_units(conn, *unit_keys: str) -> None:
    conn.execute("DELETE FROM stg.unit")
    for key in unit_keys:
        conn.execute(
            "INSERT INTO stg.unit VALUES (?, 'box-a', 'claude_code', NULL, 'transcript', ?, "
            "'claude_code_jsonl', 'v1')", [key, key],
        )


def _events_sql(rows: list[tuple[str, str, str, str]]) -> str:
    """(event_key, unit_key, session_key, text) as the inbound relation for fact_event."""
    values = ", ".join(
        f"('{e}', '{u}', '{s}', {'NULL' if t is None else repr(t)})" for e, u, s, t in rows
    ) or "(NULL, NULL, NULL, NULL)"
    where = "" if rows else "WHERE FALSE"
    return (
        "SELECT event_key, unit_key, session_key, text, 'L' || event_key AS native_event_id, "
        "1 AS ordinal, 0 AS sub_ordinal, 'system' AS event_kind, "
        "'claude_code_jsonl' AS record_source, 'v1' AS row_version "
        f"FROM (VALUES {values}) AS v(event_key, unit_key, session_key, text) {where}"
    )


_COLS = ["session_key", "text", "native_event_id", "ordinal", "sub_ordinal", "event_kind"]


def _merge(conn, rows, *, build="b1", now=NOW):
    return merge.merge(conn, table="fact_event", inbound_sql=_events_sql(rows), columns=_COLS,
                       build_id=build, now=now)


def _state(conn):
    return conn.execute(
        "SELECT event_key, text, is_deleted, etl_build_id FROM fact_event ORDER BY event_key"
    ).fetchall()


class TestInsertUpdateUnchanged:
    """Deleting this lets a re-run rewrite every row: `last_updated_at` would
    stop meaning "this row's content changed"."""

    def test_new_rows_are_inserted_with_lineage(self, conn):
        _stage_units(conn, "u1")
        counts = _merge(conn, [("e1", "u1", "s1", "a"), ("e2", "u1", "s1", "b")])
        assert (counts.rows_read, counts.rows_inserted, counts.rows_updated, counts.rows_soft_deleted) == (2, 2, 0, 0)
        row = conn.execute(
            "SELECT created_at, last_updated_at, created_by_version, record_source, unit_key, hash_diff IS NOT NULL "
            "FROM fact_event WHERE event_key = 'e1'"
        ).fetchone()
        assert row == (NOW, NOW, "v1", "claude_code_jsonl", "u1", True)

    def test_an_identical_rerun_touches_nothing(self, conn):
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", "a")])
        counts = _merge(conn, [("e1", "u1", "s1", "a")], build="b2", now=LATER)
        assert (counts.rows_inserted, counts.rows_updated, counts.rows_soft_deleted) == (0, 0, 0)
        assert _state(conn) == [("e1", "a", False, "b1")]

    def test_a_changed_row_is_updated_and_restamped(self, conn):
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", "a")])
        counts = _merge(conn, [("e1", "u1", "s1", "changed")], build="b2", now=LATER)
        assert (counts.rows_inserted, counts.rows_updated) == (0, 1)
        row = conn.execute("SELECT text, created_at, last_updated_at, etl_build_id FROM fact_event").fetchone()
        assert row == ("changed", NOW, LATER, "b2")

    def test_null_and_empty_are_different_content(self, conn):
        """Absent is not a value: a text that was never stated and one that is
        empty must not hash alike."""
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", None)])
        counts = _merge(conn, [("e1", "u1", "s1", "")], build="b2")
        assert counts.rows_updated == 1


class TestSoftDeleteIsScopedToTheBatch:
    """Deleting this lets a batch delete rows of units it never read: a build
    of one changed transcript would empty every other session."""

    def test_a_row_the_unit_no_longer_produces_is_soft_deleted(self, conn):
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", "a"), ("e2", "u1", "s1", "b")])
        counts = _merge(conn, [("e1", "u1", "s1", "a")], build="b2", now=LATER)
        assert counts.rows_soft_deleted == 1
        assert _state(conn) == [("e1", "a", False, "b1"), ("e2", "b", True, "b2")]
        assert conn.execute("SELECT deleted_at FROM fact_event WHERE event_key = 'e2'").fetchone()[0] == LATER

    def test_rows_of_a_unit_outside_the_batch_are_left_alone(self, conn):
        _stage_units(conn, "u1", "u2")
        _merge(conn, [("e1", "u1", "s1", "a"), ("e9", "u2", "s2", "z")])
        _stage_units(conn, "u1")
        counts = _merge(conn, [("e1", "u1", "s1", "a")], build="b2")
        assert counts.rows_soft_deleted == 0
        assert [r[2] for r in _state(conn)] == [False, False]

    def test_a_staged_unit_that_produces_nothing_loses_its_rows(self, conn):
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", "a")])
        counts = _merge(conn, [], build="b2")
        assert counts.rows_soft_deleted == 1

    def test_a_soft_deleted_row_comes_back_when_it_reappears(self, conn):
        _stage_units(conn, "u1")
        _merge(conn, [("e1", "u1", "s1", "a")])
        _merge(conn, [], build="b2")
        counts = _merge(conn, [("e1", "u1", "s1", "a")], build="b3", now=LATER)
        assert (counts.rows_inserted, counts.rows_updated) == (0, 1)
        assert conn.execute("SELECT is_deleted, deleted_at, count(*) OVER () FROM fact_event").fetchone() == (False, None, 1)


class TestSharedDimensionsAreNeverSoftDeleted:
    """Deleting this lets a batch that does not mention a tool delete it,
    orphaning every call of that tool in units outside the batch."""

    def _tools(self, names):
        values = ", ".join(f"('{n}')" for n in names)
        return (
            "SELECT 'k-' || n AS tool_key, 'claude_code' AS harness, n AS tool_name, 'other' AS tool_category, "
            "FALSE AS is_spawn_tool, 'claude_code_jsonl' AS record_source, 'v1' AS row_version "
            f"FROM (VALUES {values}) AS v(n)"
        )

    def test_a_tool_absent_from_a_later_batch_stays(self, conn):
        cols = ["harness", "tool_name", "tool_category", "is_spawn_tool"]
        _stage_units(conn, "u1")
        merge.merge(conn, table="dim_tool", inbound_sql=self._tools(["Read", "Bash"]), columns=cols, build_id="b1", now=NOW)
        counts = merge.merge(conn, table="dim_tool", inbound_sql=self._tools(["Read"]), columns=cols, build_id="b2", now=NOW)
        assert counts.rows_soft_deleted == 0
        assert conn.execute("SELECT count(*) FROM dim_tool WHERE NOT is_deleted").fetchone()[0] == 2


class TestOneRowPerNaturalKey:
    """Deleting this lets a projection that emits a key twice insert both
    rows: every consumer assumes the declared key is unique."""

    def test_a_duplicate_inbound_key_raises(self, conn):
        _stage_units(conn, "u1")
        with pytest.raises(merge.DuplicateNaturalKey, match="fact_event"):
            _merge(conn, [("e1", "u1", "s1", "a"), ("e1", "u1", "s1", "b")])
        assert _state(conn) == []

    def test_a_null_key_raises(self, conn):
        _stage_units(conn, "u1")
        sql = _events_sql([("e1", "u1", "s1", "a")]).replace("SELECT event_key,", "SELECT CAST(NULL AS VARCHAR) AS event_key,")
        with pytest.raises(merge.DuplicateNaturalKey, match="NULL"):
            merge.merge(conn, table="fact_event", inbound_sql=sql, columns=_COLS, build_id="b1", now=NOW)


class TestTheFirstErrorIsTheOneReported:
    """Deleting this lets a failed merge inside a batch's transaction surface
    as "transaction is aborted", raised by its own cleanup, with the real
    cause gone."""

    def test_a_failed_insert_inside_a_transaction_raises_itself(self, conn):
        _stage_units(conn, "u1")
        sql = _events_sql([("e1", "u1", "s1", "a")]).replace(
            "'system' AS event_kind", "CAST(NULL AS VARCHAR) AS event_kind")
        conn.execute("BEGIN")
        with pytest.raises(duckdb.ConstraintException, match="event_kind"):
            merge.merge(conn, table="fact_event", inbound_sql=sql, columns=_COLS, build_id="b1", now=NOW)
        conn.execute("ROLLBACK")
        assert _state(conn) == []
