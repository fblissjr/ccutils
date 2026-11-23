"""Warehouse 2.0 DDL: the tables, their keys, and relationships held without constraints.

The owner's rule for this schema is no foreign keys: references are declared
as data and enforced by the build and by a view (docs/WAREHOUSE_V2.md,
"Relationships without foreign keys"). These tests hold that the DDL declares
no constraint, that every declared key and relationship names real columns,
and that the enforcement actually fires.
"""

import duckdb
import pytest

from ccutils.warehouse import ddl, vocab


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _columns(conn, table: str) -> set[str]:
    schema, _, name = table.rpartition(".")
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = ? AND table_name = ?",
        [schema or "main", name],
    ).fetchall()
    return {r[0] for r in rows}


class TestNoConstraints:
    """Deleting this lets a PRIMARY KEY or FOREIGN KEY come back: a subagent
    loaded before its parent would be rejected, and DuckDB would index every
    key the merge already asserts."""

    def test_no_key_or_reference_constraint_is_declared(self, conn):
        found = conn.execute(
            "SELECT table_name, constraint_type FROM duckdb_constraints() "
            "WHERE constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE')"
        ).fetchall()
        assert found == []

    def test_the_check_can_see_a_constraint(self):
        """The control: the same query finds one when one exists."""
        c = duckdb.connect(":memory:")
        c.execute("CREATE TABLE p (k VARCHAR PRIMARY KEY)")
        found = c.execute(
            "SELECT constraint_type FROM duckdb_constraints() "
            "WHERE constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE')"
        ).fetchall()
        assert found == [("PRIMARY KEY",)]


class TestDeclarationsNameRealColumns:
    """Deleting this lets NATURAL_KEYS or RELATIONSHIPS name a column that a
    rename removed: the merge and the relationship check would fail at build
    time on real data instead of here."""

    def test_every_table_exists(self, conn):
        for table in ddl.TABLES:
            assert _columns(conn, table), table

    def test_every_warehouse_table_declares_a_natural_key(self, conn):
        main = {t for t in ddl.TABLES if "." not in t}
        assert set(ddl.NATURAL_KEYS) == main - {"dim_date", "dim_time"}
        for table, key in ddl.NATURAL_KEYS.items():
            assert key in _columns(conn, table), (table, key)

    def test_every_relationship_names_real_columns(self, conn):
        assert ddl.RELATIONSHIPS
        for rel in ddl.RELATIONSHIPS:
            assert rel.child_column in _columns(conn, rel.child), rel
            assert rel.parent_column in _columns(conn, rel.parent), rel

    def test_a_relationship_points_at_its_parents_key(self):
        calendar = {"dim_date": "date_key", "dim_time": "time_key"}
        for rel in ddl.RELATIONSHIPS:
            expected = ddl.NATURAL_KEYS.get(rel.parent) or calendar[rel.parent]
            assert rel.parent_column == expected, rel

    def test_lineage_block_on_every_keyed_table(self, conn):
        for table in ddl.NATURAL_KEYS:
            assert set(ddl.LINEAGE_COLUMNS) <= _columns(conn, table), table

    def test_unit_scoped_tables_carry_the_unit(self, conn):
        assert ddl.UNIT_SCOPED
        for table in ddl.UNIT_SCOPED:
            assert "unit_key" in _columns(conn, table), table


class TestSeeds:
    """Deleting this lets dim_time open empty: every time_key would dangle."""

    def test_dim_time_holds_every_minute(self, conn):
        assert conn.execute("SELECT count(*), count(DISTINCT time_key) FROM dim_time").fetchone() == (1440, 1440)

    def test_reopening_does_not_seed_twice(self, tmp_path):
        path = tmp_path / "w.duckdb"
        ddl.open_warehouse(path).close()
        c = ddl.open_warehouse(path)
        assert c.execute("SELECT count(*) FROM dim_time").fetchone()[0] == 1440
        c.close()


class TestSchemaIsRefusedNotMigrated:
    """Deleting this lets a file written by another version be opened and
    written to: columns that write NULL forever, and no rebuild instruction."""

    def test_a_changed_table_is_refused(self, tmp_path):
        path = tmp_path / "w.duckdb"
        c = ddl.open_warehouse(path)
        c.execute("ALTER TABLE fact_event ADD COLUMN surprise VARCHAR")
        c.close()
        with pytest.raises(ddl.WarehouseSchemaMismatch, match="rebuild"):
            ddl.open_warehouse(path)

    def test_an_unchanged_file_reopens(self, tmp_path):
        path = tmp_path / "w.duckdb"
        ddl.open_warehouse(path).close()
        ddl.open_warehouse(path).close()


def _session(conn, session_key: str, unit_key: str = "u1", **extra) -> None:
    cols = {
        "created_by_version": "t", "last_updated_by_version": "t", "etl_build_id": "b1",
        "record_source": "claude_code_jsonl", "hash_diff": "h", "unit_key": unit_key,
        "session_key": session_key, "machine": "box-a", "harness": vocab.CLAUDE_CODE,
        "session_native_id": session_key, "session_kind": "root", **extra,
    }
    conn.execute(
        f"INSERT INTO dim_session ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
        list(cols.values()),
    )


def _event(conn, event_key: str, session_key: str, unit_key: str = "u1") -> None:
    conn.execute(
        "INSERT INTO fact_event (created_by_version, last_updated_by_version, etl_build_id, record_source, "
        "hash_diff, unit_key, event_key, session_key, native_event_id, ordinal, event_kind) "
        "VALUES ('t', 't', 'b1', 'claude_code_jsonl', 'h', ?, ?, ?, 'L1.0', 1, 'system')",
        [unit_key, event_key, session_key],
    )


class TestRelationshipsAreEnforced:
    """Deleting this lets an event point at a session that is not there with
    nothing saying so: the one thing a foreign key would have refused."""

    def test_a_resolved_reference_is_no_violation(self, conn):
        _session(conn, "s1")
        _event(conn, "e1", "s1")
        assert conn.execute("SELECT count(*) FROM etl.relationship_violations").fetchone()[0] == 0
        ddl.check_required_relationships(conn, ["u1"])

    def test_a_required_orphan_is_listed_and_fails_the_batch(self, conn):
        _event(conn, "e1", "no-such-session")
        rows = conn.execute(
            "SELECT child_table, child_column, parent_table, is_required, child_value "
            "FROM etl.relationship_violations"
        ).fetchall()
        assert rows == [("fact_event", "session_key", "dim_session", True, "no-such-session")]
        with pytest.raises(ddl.RelationshipViolation, match="fact_event.session_key"):
            ddl.check_required_relationships(conn, ["u1"])

    def test_the_batch_check_is_scoped_to_its_units(self, conn):
        _event(conn, "e1", "no-such-session", unit_key="another-unit")
        ddl.check_required_relationships(conn, ["u1"])

    def test_a_soft_deleted_parent_does_not_resolve(self, conn):
        _session(conn, "s1")
        _event(conn, "e1", "s1")
        conn.execute("UPDATE dim_session SET is_deleted = TRUE")
        with pytest.raises(ddl.RelationshipViolation):
            ddl.check_required_relationships(conn, ["u1"])

    def test_an_optional_orphan_is_listed_and_does_not_fail(self, conn):
        """A subagent whose parent transcript was pruned upstream."""
        _session(conn, "s1", parent_session_key="pruned-parent")
        rows = conn.execute(
            "SELECT child_table, child_column, is_required FROM etl.relationship_violations"
        ).fetchall()
        assert rows == [("dim_session", "parent_session_key", False)]
        ddl.check_required_relationships(conn, ["u1"])

    def test_a_reference_that_is_not_stated_is_no_violation(self, conn):
        _session(conn, "s1")
        assert conn.execute("SELECT count(*) FROM etl.relationship_violations").fetchone()[0] == 0
