# path-privacy: skip-file -- generic placeholder paths only
"""`ccutils warehouse build` and `ccutils lake`: every flag is asserted by its effect."""

import json
import shutil

import duckdb
import pytest
from click.testing import CliRunner

import helpers_warehouse as h
from ccutils.cli import cli
from ccutils.parsers.antigravity import shaped

MACHINE = "box-a"


@pytest.fixture
def world(tmp_path):
    """A Claude home, an Antigravity data root, one lake holding both, and an output directory."""
    home = tmp_path / "claude"
    h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
    gemini = h.make_agy_home(tmp_path / "gemini")
    lake = h.mirror_and_decode(gemini, tmp_path / "lake", MACHINE)
    h.mirror_claude(home, lake, MACHINE)
    return {"home": home, "gemini": gemini, "lake": lake, "out": tmp_path / "out"}


def _run(world, *flags):
    return CliRunner().invoke(cli, ["warehouse", "build", "-o", str(world["out"]), "--lake", str(world["lake"]), *flags])


def _archive(world, *flags):
    return _run(world, "--archive", "--machine", MACHINE, "--claude-home", str(world["home"]),
                "--gemini-home", str(world["gemini"]), *flags)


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

    def test_a_harness_with_nothing_in_the_lake_is_said(self, world, tmp_path):
        result = CliRunner().invoke(cli, ["warehouse", "build", "-o", str(world["out"]), "--lake", str(tmp_path / "empty")])
        assert result.exit_code == 0
        assert "No Claude Code lake under" in result.output and "No Antigravity lake under" in result.output


class TestArchive:
    """Deleting this lets `--archive` be accepted and the lake left as it
    was: the build would report nothing new and nobody would know why."""

    def test_archive_then_build_in_one_command(self, world, tmp_path):
        world = {**world, "lake": tmp_path / "fresh-lake"}
        result = _archive(world)
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT harness, count(*) FROM dim_session GROUP BY ALL ORDER BY 1") == [
            ("antigravity", 3), ("claude_code", 1)]
        assert (world["lake"] / "_this_machine").read_text().strip() == MACHINE

    def test_only_what_changed_is_archived_and_only_that_is_read(self, world):
        _archive(world)
        path = world["home"] / "projects" / f"{h.root_relpath()}.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(h.assistant("a9", 40, [h.text("One more.")], msg_id="msg_9")) + "\n")
        result = _archive(world)
        assert result.exit_code == 0, result.output
        assert "1 changed, 0 to re-read, 3 unchanged" in result.output
        assert _query(world, "SELECT count(*) FROM fact_event WHERE text = 'One more.'") == [(1,)]

    def test_a_transcript_claude_code_removed_stays_in_the_warehouse(self, world):
        _archive(world)
        (world["home"] / "projects" / f"{h.root_relpath()}.jsonl").unlink()
        result = _archive(world)
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT source_present, (SELECT count(*) FROM fact_event e WHERE e.session_key = s.session_key "
                             "AND NOT e.is_deleted) FROM dim_session s WHERE harness = 'claude_code'") == [(False, 6)]

    def test_the_archive_options_need_archive(self, world):
        result = _run(world, "--machine", MACHINE)
        assert result.exit_code == 2 and "need --archive" in result.output
        assert not (world["out"] / "warehouse.duckdb").exists()

    def test_the_repository_is_read_unless_told_not_to(self, world, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").write_text('[remote "origin"]\n\turl = https://u:pw@git.example.com/team/Seen.git\n')
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        h.write_transcript(world["home"] / "projects", h.root_relpath(h.S2),
                           [h.prompt("u1", 1, "go", session_id=h.S2, cwd=str(repo / "src"))])
        off = {**world, "lake": tmp_path / "lake-off", "out": tmp_path / "out-off"}
        assert _archive(off, "--harness", "claude_code", "--no-repo-read").exit_code == 0
        # The fixture repository sits under the test run's temp directory:
        # unread, that is a scratch directory with no project.
        assert _query(off, "SELECT project_name, project_source FROM semantic_session WHERE native_uuid = "
                           f"'{h.S2}'") == [(None, "temp_dir")]
        on = {**world, "lake": tmp_path / "lake-on", "out": tmp_path / "out-on"}
        assert _archive(on, "--harness", "claude_code").exit_code == 0
        assert _query(on, "SELECT project_name, project_source FROM semantic_session WHERE native_uuid = "
                          f"'{h.S2}'") == [("seen", "git_remote")]
        assert _query(on, "SELECT count(*) FROM bridge_session_workspace WHERE git_remote LIKE '%pw@%'") == [(0,)]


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
        result = _run(world, "--harness", "antigravity")
        assert result.exit_code == 0 and "3 discovered; 3 new" in result.output
        assert _query(world, "SELECT DISTINCT harness FROM dim_session") == [("antigravity",)]
        _run(world)
        shutil.rmtree(world["lake"] / f"machine={MACHINE}" / "claude_code")
        result = _run(world, "--harness", "antigravity")
        assert "0 gone from the lake" in result.output
        assert _query(world, "SELECT count(*) FROM dim_session WHERE harness = 'claude_code' AND source_present") == [(1,)]

    def test_a_small_batch_bound_changes_nothing_but_the_batches(self, world):
        h.write_transcript(world["home"] / "projects", h.root_relpath(h.S2),
                           [h.prompt("u1", 1, "x" * 2_000_000, session_id=h.S2)])
        h.mirror_claude(world["home"], world["lake"], MACHINE)
        result = _run(world, "--batch-mb", "1", "--harness", "claude_code")
        assert result.exit_code == 0, result.output
        assert _query(world, "SELECT count(DISTINCT batch_no) FROM etl.build_step")[0][0] >= 2
        assert _query(world, "SELECT count(*) FROM dim_session") == [(2,)]


class TestFailuresAreLoud:
    """Deleting this lets a build that could not read a unit exit 0."""

    def test_an_unreadable_unit_exits_1_and_the_rest_is_loaded(self, world):
        h.write_transcript(world["home"] / "projects", h.agent_relpath("a1"),
                           [h.prompt("u1", 1, "task", agent_id="a1")])
        sidecar = world["home"] / "projects" / f"{h.agent_relpath('a1')}.meta.json"
        sidecar.write_text("{not json")
        result = _archive(world)
        assert result.exit_code == 1
        assert "Loaded: 4 units; 1 failed" in result.output and "failed: claude_code" in result.output
        sidecar.write_text(json.dumps({"agentType": "Explore"}))
        assert _archive(world).exit_code == 0
        assert _query(world, "SELECT count(*) FROM dim_session WHERE agent_type = 'Explore'") == [(1,)]

    def test_a_file_with_another_schema_is_refused_with_the_remedy(self, world):
        _run(world)
        conn = duckdb.connect(str(world["out"] / "warehouse.duckdb"))
        conn.execute("ALTER TABLE dim_tool ADD COLUMN extra VARCHAR")
        conn.close()
        result = _run(world)
        assert result.exit_code == 1 and "rebuild it by deleting the file" in result.output

    def test_a_machine_that_is_not_decoded_is_named_not_silently_skipped(self, world):
        shutil.copytree(world["lake"] / f"machine={MACHINE}", world["lake"] / "machine=box-b")
        shutil.rmtree(world["lake"] / "machine=box-b" / shaped.SHAPED_DIR)
        result = _run(world)
        assert result.exit_code == 0
        assert "machine box-b was not read (not decoded)" in result.output
        assert _query(world, "SELECT harness, machine FROM dim_session GROUP BY ALL ORDER BY 1, 2") == [
            ("antigravity", MACHINE), ("claude_code", MACHINE), ("claude_code", "box-b")]


class TestLakeAll:
    """Deleting this lets `ccutils lake all` archive one harness and say it did both."""

    def test_one_command_archives_both_harnesses(self, world, tmp_path):
        lake = tmp_path / "lake-all"
        # Each harness reads its own default root; the Claude home is the
        # suite's isolated one, so the transcript is written there.
        result = CliRunner().invoke(cli, ["lake", "claude_code", "-o", str(lake), "--machine", MACHINE,
                                          "--source", str(world["home"]), "--no-repo-read"])
        assert result.exit_code == 0, result.output
        result = CliRunner().invoke(cli, ["lake", "antigravity", "-o", str(lake), "--source", str(world["gemini"]),
                                          "--decode"])
        assert result.exit_code == 0, result.output
        for harness in ("claude_code", "antigravity"):
            assert (lake / f"machine={MACHINE}" / harness / "_manifest.parquet").exists(), harness
        again = CliRunner().invoke(cli, ["lake", "claude_code", "-o", str(lake), "--source", str(world["home"])])
        assert "written 0  unchanged 1" in again.output

    def test_all_refuses_one_harnesss_source(self, world, tmp_path):
        result = CliRunner().invoke(cli, ["lake", "all", "-o", str(tmp_path / "l"), "--source", str(world["home"])])
        assert result.exit_code == 2 and "run that harness by name" in result.output

    def test_flags_that_do_nothing_for_the_harness_are_refused(self, world, tmp_path):
        decode = CliRunner().invoke(cli, ["lake", "claude_code", "-o", str(tmp_path / "l"), "--decode"])
        repo = CliRunner().invoke(cli, ["lake", "antigravity", "-o", str(tmp_path / "l"), "--no-repo-read"])
        assert (decode.exit_code, repo.exit_code) == (2, 2)
