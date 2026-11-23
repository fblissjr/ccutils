# path-privacy: skip-file -- generic placeholder paths only
"""`ccutils warehouse build`: every flag is asserted by its effect, not by exit code."""

import json

import duckdb
import pytest
from click.testing import CliRunner

import helpers_warehouse as h
from ccutils.cli import cli

MACHINE = "box-a"


@pytest.fixture
def world(tmp_path):
    """A Claude home, a decoded lake, and an output directory."""
    home = tmp_path / "claude"
    h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
    lake = h.mirror_and_decode(h.make_agy_home(tmp_path / "gemini"), tmp_path / "lake", MACHINE)
    return {"home": home, "lake": lake, "out": tmp_path / "out"}


def _run(world, *flags):
    return CliRunner().invoke(cli, [
        "warehouse", "build", "-o", str(world["out"]), "--lake", str(world["lake"]),
        "--claude-home", str(world["home"]), "--machine", MACHINE, *flags])


def _query(world, sql):
    conn = duckdb.connect(str(world["out"] / "warehouse.duckdb"), read_only=True)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


class TestBuild:
    """Deleting this lets the command exit 0 without having built anything."""

    def test_both_harnesses_land_in_one_file(self, world):
        result = _run(world)
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT harness, machine, count(*) FROM dim_session GROUP BY ALL ORDER BY 1") == [
            ("antigravity", MACHINE, 3), ("claude_code", MACHINE, 1)]
        assert "4 discovered; 4 new" in result.output and "Loaded: 4 units; 0 failed" in result.output

    def test_a_second_run_says_it_read_nothing(self, world):
        _run(world)
        result = _run(world)
        assert result.exit_code == 0
        assert "0 new, 0 changed, 0 to re-read, 4 unchanged" in result.output
        assert "Rows: 0 inserted, 0 updated, 0 soft-deleted" in result.output
        assert _query(world, "SELECT count(*) FROM etl.build") == [(2,)]

    def test_the_default_machine_is_the_one_the_lake_recorded(self, world):
        (world["lake"] / "_this_machine").write_text("recorded-name\n")
        result = CliRunner().invoke(cli, [
            "warehouse", "build", "-o", str(world["out"]), "--lake", str(world["lake"]),
            "--claude-home", str(world["home"])])
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT DISTINCT machine FROM dim_session WHERE harness = 'claude_code'") == [
            ("recorded-name",)]


class TestFlagsByEffect:
    """Deleting this lets a flag be accepted and ignored, which is how
    `--no-thinking` once shipped on another surface."""

    def test_no_thinking_removes_text_an_earlier_build_stored(self, world):
        _run(world)
        assert _query(world, "SELECT count(*) FROM fact_event WHERE thinking_text IS NOT NULL")[0][0] > 0
        result = _run(world, "--no-thinking")
        assert result.exit_code == 0 and "4 to re-read" in result.output
        assert _query(world, "SELECT count(*) FROM fact_event WHERE thinking_text IS NOT NULL") == [(0,)]
        assert _query(world, "SELECT count(*) FROM fact_event WHERE has_thinking")[0][0] > 0

    def test_harness_limits_the_build_and_leaves_the_other_alone(self, world):
        _run(world)
        (world["home"] / "projects" / f"{h.root_relpath()}.jsonl").unlink()
        result = _run(world, "--harness", "antigravity")
        assert result.exit_code == 0 and "0 gone from their source" in result.output
        assert _query(world, "SELECT source_present FROM dim_session WHERE harness = 'claude_code'") == [(True,)]
        result = _run(world, "--harness", "claude_code")
        assert "1 gone from their source" in result.output
        assert _query(world, "SELECT source_present, (SELECT count(*) FROM fact_event e WHERE e.session_key = s.session_key) > 0 "
                             "FROM dim_session s WHERE harness = 'claude_code'") == [(False, True)]

    def test_a_small_batch_bound_changes_nothing_but_the_batches(self, world):
        h.write_transcript(world["home"] / "projects", h.root_relpath(h.S2),
                           [h.prompt("u1", 1, "x" * 2_000_000, session_id=h.S2)])
        result = _run(world, "--batch-mb", "1", "--harness", "claude_code")
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT count(DISTINCT batch_no) FROM etl.build_step") == [(2,)]
        assert _query(world, "SELECT count(*) FROM dim_session") == [(2,)]


class TestFailuresAreLoud:
    """Deleting this lets a build that could not read a unit exit 0."""

    def test_an_unreadable_unit_exits_1_and_the_rest_is_loaded(self, world):
        h.write_transcript(world["home"] / "projects", h.agent_relpath("a1"),
                           [h.prompt("u1", 1, "task", agent_id="a1")])
        sidecar = world["home"] / "projects" / f"{h.agent_relpath('a1')}.meta.json"
        sidecar.write_text("{not json")
        result = _run(world)
        assert result.exit_code == 1
        assert "Loaded: 4 units; 1 failed" in result.output and "failed: claude_code" in result.output
        sidecar.write_text(json.dumps({"agentType": "Explore"}))
        assert _run(world).exit_code == 0
        assert _query(world, "SELECT count(*) FROM dim_session WHERE agent_type = 'Explore'") == [(1,)]

    def test_a_file_with_another_schema_is_refused_with_the_remedy(self, world):
        _run(world)
        conn = duckdb.connect(str(world["out"] / "warehouse.duckdb"))
        conn.execute("ALTER TABLE dim_tool ADD COLUMN extra VARCHAR")
        conn.close()
        result = _run(world)
        assert result.exit_code == 1 and "rebuild it by deleting the file" in result.output

    def test_a_machine_that_is_not_decoded_is_named_not_silently_skipped(self, world):
        import shutil

        from ccutils.parsers.antigravity import shaped

        shutil.copytree(world["lake"] / f"machine={MACHINE}", world["lake"] / "machine=box-b")
        shutil.rmtree(world["lake"] / "machine=box-b" / shaped.SHAPED_DIR)
        result = _run(world)
        assert result.exit_code == 0
        assert "machine box-b was not read (not decoded)" in result.output
        assert _query(world, "SELECT DISTINCT machine FROM dim_session") == [(MACHINE,)]
