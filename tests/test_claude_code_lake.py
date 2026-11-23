# path-privacy: skip-file -- generic placeholder paths only
"""The Claude Code lake source: transcripts archived into the machine lake.

Claude Code removes a session's transcript while its agents' files stay
(docs/JSONL_CONTRACT.md claim 15), so this lake is an archive: every test
here that loses something at the source checks the lake still has it.
"""

import json

import pyarrow.parquet as pq
import pytest

import helpers_warehouse as h
from ccutils.parsers.claude_code import ClaudeCodeSource, git_observe, out_relpath
from ccutils.parsers.lake import read_manifest, write_lake


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "claude"
    (root / "projects").mkdir(parents=True)
    return root


@pytest.fixture
def lake_root(tmp_path):
    return tmp_path / "lake" / "machine=box-a"


def run(home, lake_root, **kw):
    return write_lake(ClaudeCodeSource(observe=kw.pop("observe", None)), lake_root=lake_root, root=home, **kw)


def table(lake_root, unit_id, name="lines"):
    return pq.read_table(lake_root / "claude_code" / out_relpath(unit_id) / f"{name}.parquet").to_pylist()


def superseded(lake_root):
    """The `lines` table of every snapshot moved aside, which sits beside the unit it replaced."""
    return sorted((lake_root / "claude_code").rglob("_superseded/*/*/lines.parquet"))


def manifest(lake_root):
    return {u["unit_id"]: u for u in read_manifest(lake_root / "claude_code")}


class TestWhatIsAUnit:
    """Deleting this lets a file that is not a transcript be archived as one,
    or lets replacing a root's unit take its agents' units with it."""

    def test_a_unit_per_transcript_and_nothing_else(self, home, lake_root):
        projects = home / "projects"
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u1", 1, "task", agent_id="a1")])
        h.write_transcript(projects, h.agent_relpath("w1", below="workflows/wf-1/"),
                           [h.prompt("u1", 1, "task", agent_id="w1")])
        (projects / h.PROJECT / h.S1 / "subagents" / "workflows" / "wf-1" / "journal.jsonl").write_text("{}\n")
        (projects / h.PROJECT / "linked.jsonl").symlink_to(projects / f"{h.root_relpath()}.jsonl")
        result = run(home, lake_root)
        assert not result.has_errors
        assert sorted(manifest(lake_root)) == sorted([
            h.root_relpath(), h.agent_relpath("a1"), h.agent_relpath("w1", below="workflows/wf-1/")])

    def test_unit_directories_never_nest(self):
        root = out_relpath(h.root_relpath())
        agents = [out_relpath(h.agent_relpath("a1")), out_relpath(h.agent_relpath("w1", below="workflows/wf-1/"))]
        assert len({root, *agents}) == 3
        for one in (root, *agents):
            for other in (root, *agents):
                assert one == other or not other.startswith(one + "/")


class TestByteFaithful:
    """Deleting this lets the archive hold a reading of a transcript instead
    of the transcript."""

    def test_every_line_with_its_physical_number(self, home, lake_root):
        path = home / "projects" / f"{h.root_relpath()}.jsonl"
        path.parent.mkdir(parents=True)
        body = b'{"type":"user","uuid":"u1"}\n\n  \nnot json at all\n{"type":"assistant","text":"caf\xc3\xa9 \xff"}'
        path.write_bytes(body)
        run(home, lake_root)
        rows = table(lake_root, h.root_relpath())
        assert [(r["line_no"], r["raw"]) for r in rows] == list(enumerate(body.split(b"\n"), 1))
        assert {(r["harness"], r["store"], r["record_source"], r["source_present"]) for r in rows} == {
            ("claude_code", "projects", "claude_code_jsonl", True)}

    def test_an_agents_sidecar_is_kept_as_bytes(self, home, lake_root):
        h.write_transcript(home / "projects", h.agent_relpath("a1"), [h.prompt("u1", 1, "task", agent_id="a1")],
                           sidecar={"agentType": "Explore", "spawnDepth": 2})
        run(home, lake_root)
        (row,) = table(lake_root, h.agent_relpath("a1"), "sidecar")
        assert json.loads(row["content"]) == {"agentType": "Explore", "spawnDepth": 2}
        assert row["record_source"] == "claude_code_sidecar"


class TestOnlyWhatChanged:
    """Deleting this lets every run rewrite every unit, or lets a sidecar
    written after its transcript go unarchived."""

    def test_a_second_run_writes_nothing(self, home, lake_root):
        h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        assert run(home, lake_root).counts() == {"written": 1}
        assert run(home, lake_root).counts() == {"unchanged": 1}

    def test_an_appended_transcript_is_the_only_unit_rewritten(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        h.write_transcript(home / "projects", h.root_relpath(h.S2), [h.prompt("u1", 1, "x", session_id=h.S2)])
        run(home, lake_root)
        with path.open("a") as f:
            f.write(json.dumps(h.prompt("u9", 30, "more")) + "\n")
        assert run(home, lake_root).counts() == {"written": 1, "unchanged": 1}
        assert len(table(lake_root, h.root_relpath())) == len(h.simple_session()) + 1

    def test_a_sidecar_that_appears_later_is_picked_up(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.agent_relpath("a1"), [h.prompt("u1", 1, "t", agent_id="a1")])
        run(home, lake_root)
        assert table(lake_root, h.agent_relpath("a1"), "sidecar") == []
        path.with_name("agent-a1.meta.json").write_text(json.dumps({"agentType": "Plan"}))
        assert run(home, lake_root).counts() == {"written": 1}
        assert len(table(lake_root, h.agent_relpath("a1"), "sidecar")) == 1


class TestTheArchiveKeepsWhatTheSourceLoses:
    """Deleting this lets the lake forget a transcript because Claude Code did."""

    def test_a_removed_transcript_is_kept_and_marked(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        h.write_transcript(home / "projects", h.agent_relpath("a1"), [h.prompt("u1", 1, "t", agent_id="a1")])
        run(home, lake_root)
        path.unlink()
        result = run(home, lake_root)
        assert result.counts() == {"unchanged": 1, "source_missing": 1}
        assert manifest(lake_root)[h.root_relpath()]["status"] == "source_missing"
        rows = table(lake_root, h.root_relpath())
        assert len(rows) == len(h.simple_session()) and {r["source_present"] for r in rows} == {False}

    def test_a_file_that_got_shorter_is_superseded_and_the_longer_one_is_kept_whole(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        run(home, lake_root)
        kept = path.read_text().splitlines(keepends=True)[:3]
        path.write_text("".join(kept))
        assert run(home, lake_root).counts() == {"superseded": 1}
        assert [r["line_no"] for r in table(lake_root, h.root_relpath())] == [1, 2, 3]
        (old,) = superseded(lake_root)
        assert pq.read_table(old).num_rows == len(h.simple_session())

    def test_a_rewritten_file_is_superseded_not_overwritten(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        run(home, lake_root)
        h.write_transcript(home / "projects", h.root_relpath(), [h.prompt("z1", 1, "a different conversation")])
        result = run(home, lake_root)
        assert result.counts() == {"superseded": 1}
        # The current unit is the file as it is now, and only that: no line
        # of the earlier conversation is left beside it.
        assert [r["raw"] for r in table(lake_root, h.root_relpath())] == [
            json.dumps(h.prompt("z1", 1, "a different conversation")).encode()]
        (old,) = superseded(lake_root)
        assert pq.read_table(old).num_rows == len(h.simple_session())
        assert path.exists()

    def test_a_file_rewritten_at_the_same_length_is_superseded(self, home, lake_root):
        """No line is missing, so only what the lines say shows the rewrite."""
        h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        run(home, lake_root)
        other = [h.prompt(f"z{i}", i, f"another conversation, line {i}") for i in range(len(h.simple_session()) + 2)]
        h.write_transcript(home / "projects", h.root_relpath(), other)
        assert run(home, lake_root).counts() == {"superseded": 1}
        assert len(table(lake_root, h.root_relpath())) == len(other)
        (old,) = superseded(lake_root)
        assert pq.read_table(old).num_rows == len(h.simple_session())

    def test_a_half_written_line_that_completes_is_a_continuation(self, home, lake_root):
        whole = json.dumps(h.prompt("u9", 30, "the rest of the line"))
        path = h.write_transcript(home / "projects", h.root_relpath(), [*h.simple_session(), whole[:25]])
        path.write_text(path.read_text()[:-1])          # no newline yet: the line is still being written
        run(home, lake_root)
        path.write_text(path.read_text()[:-25] + whole + "\n")
        assert run(home, lake_root).counts() == {"written": 1}
        assert table(lake_root, h.root_relpath())[-1]["raw"] == whole.encode()


class TestRepositoryObservation:
    """Deleting this lets the one thing no transcript states, the repository
    a directory was in, be lost when the directory goes."""

    def _seen(self, mapping):
        return lambda directory: mapping.get(directory)

    def test_each_stated_directory_is_looked_at_once(self, home, lake_root):
        looked = []

        def observe(directory):
            looked.append(directory)
            return git_observe.Observation(h.CWD, "https://git.example.com/team/proj", "team/proj", "main")

        h.write_transcript(home / "projects", h.root_relpath(), [
            h.prompt("u1", 1, "go"), h.prompt("u2", 2, "again"),
            h.prompt("u3", 3, {"nested": 1}, cwd=h.CWD + "/src", toolUseResult={"cwd": "/somewhere/else"})])
        h.write_transcript(home / "projects", h.root_relpath(h.S2), [h.prompt("u1", 1, "go", session_id=h.S2)])
        run(home, lake_root, observe=observe)
        assert sorted(looked) == [h.CWD, h.CWD + "/src"]
        rows = table(lake_root, h.root_relpath(), "workspace")
        assert sorted((r["path"], r["git_root_path"], r["repo_slug"], r["git_remote"], r["git_branch"],
                       r["record_source"]) for r in rows) == [
            (h.CWD, h.CWD, "team/proj", "https://git.example.com/team/proj", "main", "claude_code_git_observation"),
            (h.CWD + "/src", h.CWD, "team/proj", "https://git.example.com/team/proj", "main",
             "claude_code_git_observation"),
        ]

    def test_a_repository_that_has_gone_keeps_its_earlier_observation(self, home, lake_root):
        path = h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        seen = git_observe.Observation(h.CWD, None, None, "main")
        run(home, lake_root, observe=self._seen({h.CWD: seen}))
        with path.open("a") as f:
            f.write(json.dumps(h.prompt("u9", 30, "more")) + "\n")
        run(home, lake_root, observe=self._seen({}))
        rows = table(lake_root, h.root_relpath(), "workspace")
        assert [(r["path"], r["git_root_path"], r["source_present"]) for r in rows] == [(h.CWD, h.CWD, False)]

    def test_turned_off_it_writes_no_row_and_looks_at_nothing(self, home, lake_root):
        h.write_transcript(home / "projects", h.root_relpath(), h.simple_session())
        run(home, lake_root)
        assert table(lake_root, h.root_relpath(), "workspace") == []

    def test_the_real_reader_is_what_runs_by_default(self, home, lake_root, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").write_text('[remote "origin"]\n\turl = https://u:pw@git.example.com/team/real.git\n')
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        h.write_transcript(home / "projects", h.root_relpath(), [h.prompt("u1", 1, "go", cwd=str(repo))])
        write_lake(ClaudeCodeSource(), lake_root=lake_root, root=home)
        (row,) = table(lake_root, h.root_relpath(), "workspace")
        assert (row["repo_slug"], row["git_remote"]) == ("team/real", "https://git.example.com/team/real.git")
