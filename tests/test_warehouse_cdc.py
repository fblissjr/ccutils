"""The warehouse 2.0 CDC pipeline, driven by a fake adapter.

What a build reads is decided per source unit (a fingerprint, the adapter's
extractor version, the thinking setting) and what it writes per row (a
content hash). These tests hold the pipeline's promises with no harness
parsing in the way (docs/WAREHOUSE.md, "The CDC pipeline").
"""

from dataclasses import dataclass, field

import pytest

from ccutils.warehouse import build, cdc, ddl

MACHINE = "box-a"


@dataclass
class FakeAdapter:
    """Units are dicts of events: {unit_id: {"fp": str, "events": [(id, text, thinking)], ...}}."""

    units: dict = field(default_factory=dict)
    harness: str = "claude_code"
    record_source: str = "claude_code_jsonl"
    extractor_version: int = 1
    machine: str = MACHINE
    staged: list = field(default_factory=list)
    explode_on: set = field(default_factory=set)
    orphan_call_on: set = field(default_factory=set)
    sql_error_on: set = field(default_factory=set)
    scanned_override: set | None = None

    def discover(self):
        return [cdc.Unit(machine=self.machine, harness=self.harness, unit_kind="transcript", unit_id=uid,
                         fingerprint=spec["fp"], size_bytes=spec.get("size", 10))
                for uid, spec in self.units.items()]

    def scanned(self):
        return self.scanned_override if self.scanned_override is not None else {(self.machine, self.harness)}

    def stage(self, conn, units, *, include_thinking):
        for unit in units:
            self.staged.append(unit.unit_id)
            if unit.unit_id in self.explode_on:
                raise RuntimeError(f"cannot read {unit.unit_id}")
            spec = self.units[unit.unit_id]
            conn.execute(
                "INSERT INTO stg.session (unit_key, session_native_id, session_kind, source_present) "
                "VALUES (?, ?, 'root', TRUE)", [unit.unit_key, unit.unit_id])
            for ordinal, (event_id, text, thinking) in enumerate(spec["events"]):
                conn.execute(
                    "INSERT INTO stg.event (unit_key, native_event_id, ordinal, sub_ordinal, event_kind, text, "
                    "thinking_text, has_thinking) VALUES (?, ?, ?, 0, 'assistant_message', ?, ?, ?)",
                    [unit.unit_key, event_id, ordinal, text, thinking if include_thinking else None,
                     thinking is not None])
            if unit.unit_id in self.sql_error_on:
                # A statement that fails inside the batch's transaction: the
                # event's kind is NOT NULL.
                conn.execute(
                    "INSERT INTO stg.event (unit_key, native_event_id, ordinal, sub_ordinal, event_kind) "
                    "VALUES (?, 'bad', 99, 0, NULL)", [unit.unit_key])
            if unit.unit_id in self.orphan_call_on:
                conn.execute(
                    "INSERT INTO stg.tool_call (unit_key, native_event_id, tool_name, has_result) "
                    "VALUES (?, 'no-such-event', 'Bash', FALSE)", [unit.unit_key])


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _two_units():
    return FakeAdapter(units={
        "s1": {"fp": "a1", "events": [("e1", "hello", "hmm"), ("e2", "world", None)]},
        "s2": {"fp": "b1", "events": [("e1", "other", None)]},
    })


def _events(conn):
    return conn.execute(
        "SELECT s.session_native_id, e.native_event_id, e.text, e.is_deleted, e.etl_build_id "
        "FROM fact_event e JOIN dim_session s USING (session_key) ORDER BY 1, 2"
    ).fetchall()


def _steps(conn, build_id):
    return conn.execute(
        "SELECT step_kind, table_name FROM etl.build_step WHERE etl_build_id = ? ORDER BY step_order", [build_id]
    ).fetchall()


class TestFirstBuild:
    """Deleting this lets a build report success without loading, or load
    without leaving a watermark for the next build to compare against."""

    def test_every_unit_is_loaded_and_watermarked(self, conn):
        adapter = _two_units()
        result = build.run_build(conn, [adapter])
        assert (result.status, result.units_new, result.units_loaded, result.units_failed) == ("success", 2, 2, 0)
        assert result.batches_retried == 0
        assert [(r[0], r[1], r[2]) for r in _events(conn)] == [
            ("s1", "e1", "hello"), ("s1", "e2", "world"), ("s2", "e1", "other")]
        marks = conn.execute(
            "SELECT unit_id, status, fingerprint, extractor_version, include_thinking, load_count "
            "FROM etl.source_unit ORDER BY 1").fetchall()
        assert marks == [("s1", "loaded", "a1", 1, True, 1), ("s2", "loaded", "b1", 1, True, 1)]

    def test_the_build_row_is_rolled_up_from_its_steps(self, conn):
        result = build.run_build(conn, [_two_units()])
        row = conn.execute(
            "SELECT status, units_discovered, units_new, units_loaded, rows_inserted, completed_at IS NOT NULL "
            "FROM etl.build WHERE etl_build_id = ?", [result.build_id]).fetchone()
        stepped = conn.execute(
            "SELECT sum(rows_inserted) FROM etl.build_step WHERE etl_build_id = ? AND step_kind = 'merge'",
            [result.build_id]).fetchone()[0]
        assert row == ("success", 2, 2, 2, stepped, True)
        assert stepped >= 5  # two sessions and three events at least

    def test_staging_is_empty_afterwards(self, conn):
        build.run_build(conn, [_two_units()])
        for table in ddl.STAGING_TABLES:
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, table


class TestNothingChanged:
    """Deleting this lets a second build re-read and re-merge everything: the
    gate "a second run performs zero upsert steps" would be unheld."""

    def test_a_second_build_stages_and_merges_nothing(self, conn):
        adapter = _two_units()
        first = build.run_build(conn, [adapter])
        adapter.staged.clear()
        second = build.run_build(conn, [adapter])
        assert adapter.staged == []
        assert (second.units_unchanged, second.units_loaded, second.rows_inserted, second.rows_updated) == (2, 0, 0, 0)
        assert _steps(conn, second.build_id) == []
        assert {r[4] for r in _events(conn)} == {first.build_id}


class TestOneUnitChanged:
    """Deleting this lets a change in one unit re-read every unit, or lets a
    line a transcript dropped stay live in the warehouse."""

    def test_only_the_changed_unit_is_read_and_only_changed_rows_are_written(self, conn):
        adapter = _two_units()
        first = build.run_build(conn, [adapter])
        adapter.staged.clear()
        adapter.units["s1"] = {"fp": "a2", "events": [("e1", "hello", "hmm"), ("e3", "new", None)]}
        second = build.run_build(conn, [adapter])
        assert adapter.staged == ["s1"]
        assert (second.units_changed, second.units_unchanged, second.units_loaded) == (1, 1, 1)
        assert _events(conn) == [
            ("s1", "e1", "hello", False, first.build_id),
            ("s1", "e2", "world", True, second.build_id),
            ("s1", "e3", "new", False, second.build_id),
            ("s2", "e1", "other", False, first.build_id),
        ]
        assert (second.rows_inserted, second.rows_updated, second.rows_soft_deleted) == (1, 0, 1)


class TestExtractorAndThinkingAreWatermarked:
    """Deleting this lets a widened reading, or `--no-thinking`, apply only to
    units whose source happens to change: a hash guards content, not what is
    derived from it."""

    def test_a_new_extractor_version_rereads_every_unit(self, conn):
        adapter = _two_units()
        build.run_build(conn, [adapter])
        adapter.staged.clear()
        adapter.extractor_version = 2
        second = build.run_build(conn, [adapter])
        assert sorted(adapter.staged) == ["s1", "s2"]
        assert (second.units_reprocess, second.rows_updated) == (2, 0)
        assert conn.execute("SELECT DISTINCT extractor_version FROM etl.source_unit").fetchall() == [(2,)]

    def test_turning_thinking_off_removes_text_already_loaded(self, conn):
        adapter = _two_units()
        build.run_build(conn, [adapter])
        assert conn.execute("SELECT count(*) FROM fact_event WHERE thinking_text IS NOT NULL").fetchone()[0] == 1
        second = build.run_build(conn, [adapter], include_thinking=False)
        assert second.units_reprocess == 2
        assert conn.execute("SELECT count(*) FROM fact_event WHERE thinking_text IS NOT NULL").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM fact_event WHERE has_thinking").fetchone()[0] == 1


class TestAUnitThatDisappears:
    """Deleting this lets the warehouse forget a session because its harness
    pruned the file: source gone is not row deleted."""

    def test_rows_are_kept_and_the_session_says_its_source_is_gone(self, conn):
        adapter = _two_units()
        build.run_build(conn, [adapter])
        del adapter.units["s2"]
        second = build.run_build(conn, [adapter])
        assert second.units_missing == 1
        assert [r[3] for r in _events(conn)] == [False, False, False]
        assert conn.execute(
            "SELECT session_native_id, source_present FROM dim_session ORDER BY 1").fetchall() == [
            ("s1", True), ("s2", False)]
        assert conn.execute("SELECT status FROM etl.source_unit WHERE unit_id = 's2'").fetchone()[0] == "missing"

    def test_a_scope_that_was_not_scanned_says_nothing(self, conn):
        adapter = _two_units()
        build.run_build(conn, [adapter])
        other = FakeAdapter(units={}, scanned_override={("box-b", "claude_code")})
        second = build.run_build(conn, [other])
        assert second.units_missing == 0
        assert conn.execute("SELECT count(*) FROM etl.source_unit WHERE status = 'missing'").fetchone()[0] == 0

    def test_a_unit_that_comes_back_is_present_again(self, conn):
        adapter = _two_units()
        build.run_build(conn, [adapter])
        gone = adapter.units.pop("s2")
        build.run_build(conn, [adapter])
        adapter.units["s2"] = gone
        third = build.run_build(conn, [adapter])
        assert third.units_changed == 1
        assert conn.execute(
            "SELECT source_present FROM dim_session WHERE session_native_id = 's2'").fetchone()[0] is True
        assert conn.execute("SELECT status FROM etl.source_unit WHERE unit_id = 's2'").fetchone()[0] == "loaded"


class TestAFailingUnitCostsOneUnit:
    """Deleting this lets one unreadable transcript fail a whole batch, or
    lets its half-written rows stay."""

    def test_the_rest_of_the_batch_loads_and_the_failure_is_recorded(self, conn):
        adapter = _two_units()
        adapter.explode_on = {"s1"}
        result = build.run_build(conn, [adapter])
        assert (result.status, result.units_loaded, result.units_failed) == ("partial", 1, 1)
        assert [r[0] for r in _events(conn)] == ["s2"]
        row = conn.execute("SELECT status, error_message FROM etl.source_unit WHERE unit_id = 's1'").fetchone()
        assert row[0] == "failed" and "cannot read s1" in row[1]
        # The batch that was rolled back, and the unit that could not be loaded alone.
        assert conn.execute(
            "SELECT status, count(*) FROM etl.build_step WHERE etl_build_id = ? AND status <> 'success' "
            "GROUP BY 1 ORDER BY 1", [result.build_id]).fetchall() == [("failed", 1), ("retried", 1)]
        assert result.batches_retried == 1

    def test_a_failed_unit_is_tried_again_by_the_next_build(self, conn):
        adapter = _two_units()
        adapter.explode_on = {"s1"}
        build.run_build(conn, [adapter])
        adapter.explode_on = set()
        adapter.staged.clear()
        second = build.run_build(conn, [adapter])
        assert adapter.staged == ["s1"]
        assert (second.status, second.units_loaded) == ("success", 1)
        assert conn.execute("SELECT count(*) FROM fact_event").fetchone()[0] == 3

    def test_a_failed_statement_is_reported_as_itself(self, conn):
        """After a statement fails, the transaction is aborted and every
        cleanup statement raises too. The recorded error has to be the first."""
        adapter = _two_units()
        adapter.sql_error_on = {"s1"}
        result = build.run_build(conn, [adapter])
        assert (result.units_loaded, result.units_failed) == (1, 1)
        error = conn.execute("SELECT error_message FROM etl.source_unit WHERE unit_id = 's1'").fetchone()[0]
        assert "event_kind" in error and "aborted" not in error

    def test_an_unresolved_required_reference_rolls_the_unit_back(self, conn):
        adapter = _two_units()
        adapter.orphan_call_on = {"s1"}
        result = build.run_build(conn, [adapter])
        assert result.units_failed == 1
        assert [r[0] for r in _events(conn)] == ["s2"]
        assert conn.execute("SELECT count(*) FROM fact_tool_call").fetchone()[0] == 0
        assert "fact_tool_call.event_key" in conn.execute(
            "SELECT error_message FROM etl.source_unit WHERE unit_id = 's1'").fetchone()[0]


class TestBatching:
    """Deleting this lets the result depend on how units were cut into batches."""

    def test_one_unit_per_batch_gives_the_same_rows(self, conn):
        build.run_build(conn, [_two_units()], max_batch_units=1)
        assert [(r[0], r[1]) for r in _events(conn)] == [("s1", "e1"), ("s1", "e2"), ("s2", "e1")]
        assert conn.execute("SELECT count(DISTINCT batch_no) FROM etl.build_step").fetchone()[0] == 2

    def test_batches_are_cut_by_bytes_and_never_empty(self):
        units = [cdc.Unit(MACHINE, "claude_code", "transcript", f"u{i}", size_bytes=40) for i in range(5)]
        cut = list(cdc.batches(units, max_bytes=100, max_units=10))
        assert [len(b) for b in cut] == [2, 2, 1]
        big = [cdc.Unit(MACHINE, "claude_code", "transcript", "huge", size_bytes=10_000)]
        assert [len(b) for b in cdc.batches(big, max_bytes=100, max_units=10)] == [1]


class TestTwoAdaptersOneWarehouse:
    """Deleting this lets two harnesses that use the same native id share a
    session row."""

    def test_the_same_native_id_in_two_harnesses_is_two_sessions(self, conn):
        claude = FakeAdapter(units={"x": {"fp": "1", "events": [("e1", "from claude", None)]}})
        agy = FakeAdapter(units={"x": {"fp": "1", "events": [("e1", "from agy", None)]}},
                          harness="antigravity", record_source="antigravity_conversation_db")
        result = build.run_build(conn, [claude, agy])
        assert result.units_loaded == 2
        assert conn.execute(
            "SELECT s.harness, e.text, e.record_source FROM fact_event e JOIN dim_session s USING (session_key) "
            "ORDER BY 1").fetchall() == [
            ("antigravity", "from agy", "antigravity_conversation_db"),
            ("claude_code", "from claude", "claude_code_jsonl")]


class TestDerivedDimensionsAreRecomputed:
    """Deleting this lets a tool keep the category an older vocabulary gave
    it until a transcript that calls it happens to change."""

    def test_a_stale_category_is_corrected_by_a_build_that_reads_nothing(self, conn):
        adapter = _two_units()
        adapter.orphan_call_on = set()
        build.run_build(conn, [adapter])
        conn.execute(
            "INSERT INTO dim_tool (created_by_version, last_updated_by_version, etl_build_id, record_source, "
            "hash_diff, tool_key, harness, tool_name, tool_category, is_spawn_tool) "
            "VALUES ('old', 'old', 'b0', 'claude_code_jsonl', 'h', 'k1', 'claude_code', 'Read', 'other', TRUE)")
        second = build.run_build(conn, [adapter])
        assert second.units_loaded == 0
        assert conn.execute("SELECT tool_category, is_spawn_tool, etl_build_id FROM dim_tool").fetchone() == (
            "read", False, second.build_id)
        assert _steps(conn, second.build_id) == [("merge", "dim_tool")]
        third = build.run_build(conn, [adapter])
        assert _steps(conn, third.build_id) == []


class TestSqlBindsWithoutTheSingleArrowLambda:
    """DuckDB 2.0 rejects `x -> expr` lambdas by default, and a lockfile that
    pins an older DuckDB accepts them. Deleting this lets a loader or an
    adapter written with an arrow pass here and fail every unit on a fresh
    install: the defect that once emptied every fact of a build that exited 0."""

    def test_both_adapters_load_with_the_arrow_turned_off(self, conn, tmp_path):
        import helpers_warehouse as h
        from ccutils.warehouse.sources.antigravity import AntigravityAdapter

        conn.execute("SET lambda_syntax = 'DISABLE_SINGLE_ARROW'")
        projects = tmp_path / "claude" / "projects"
        content = [{"type": "text", "text": "file-a"}, {"type": "image", "source": {}}, {"type": "text", "text": "file-b"}]
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, [{"type": "text", "text": "list"}, {"type": "text", "text": "them"}]),
            h.assistant("a1", 2, [h.tool_use("t1", "Read", file_path="x")]),
            h.tool_result("u2", 3, "t1", content)])
        lake = h.mirror_and_decode(h.make_agy_home(tmp_path / "gemini"), tmp_path / "lake")
        result = build.run_build(conn, [h.claude_adapter(projects), AntigravityAdapter(lake)])
        assert (result.status, result.units_failed, result.batches_retried) == ("success", 0, 0)
        # What the lambdas compute, not only that the build finished.
        assert conn.execute(
            "SELECT e.text FROM fact_event e JOIN dim_session s USING (session_key) "
            "WHERE s.harness = 'claude_code' AND e.event_kind = 'user_message'").fetchall() == [("list\nthem",)]
        assert conn.execute("SELECT result_text FROM fact_tool_call WHERE native_call_id = 't1'").fetchone() == (
            "file-a\nfile-b",)
