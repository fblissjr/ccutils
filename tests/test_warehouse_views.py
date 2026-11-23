# path-privacy: skip-file -- generic placeholder paths only
"""The views of warehouse 2.0, over both harnesses in one warehouse.

The fixture is the point: a Claude Code session states a directory and no
repository, and an Antigravity conversation on the same machine states the
git root and remote of that repository. One project across harnesses is what
the vision asks for (docs/ROADMAP.md, requirement 5), and it is a view because
it depends on what another session states.
"""

import re
import shutil

import pytest

import helpers_warehouse as h
from ccutils.warehouse import build, ddl, views
from ccutils.warehouse.sources.antigravity import AntigravityAdapter
from ccutils.warehouse.sources.claude_code import ClaudeCodeAdapter

MACHINE = "box-a"
S3 = "33333333-3333-4333-8333-333333333333"
S4 = "44444444-4444-4444-8444-444444444444"
S5 = "55555555-5555-4555-8555-555555555555"
OTHER = "/Users/dev/workspace/other"
SCRATCH = "/private/tmp/claude-501/scratch"


@pytest.fixture
def projects(tmp_path):
    """Claude Code sessions: inside the repository, in a worktree of it, in
    an unrelated directory, in a scratch directory, and an agent in scratch."""
    root = tmp_path / "claude" / "projects"
    h.write_transcript(root, h.root_relpath(h.S1), [h.prompt("u1", 1, "in a subdirectory", cwd=h.CWD + "/src/pkg")])
    h.write_transcript(root, h.root_relpath(h.S2),
                       [h.prompt("u1", 2, "in a worktree", session_id=h.S2, cwd=h.CWD + "/.claude/worktrees/wt-1")])
    h.write_transcript(root, h.root_relpath(S3), [h.prompt("u1", 3, "elsewhere", session_id=S3, cwd=OTHER)])
    h.write_transcript(root, h.root_relpath(S4), [h.prompt("u1", 4, "scratch", session_id=S4, cwd=SCRATCH)])
    h.write_transcript(root, h.agent_relpath("a1", session_id=h.S1),
                       [h.prompt("u1", 5, "agent in scratch", agent_id="a1", cwd=SCRATCH)],
                       sidecar={"agentType": "Explore", "spawnDepth": 1})
    return root


@pytest.fixture
def lake(tmp_path):
    return h.mirror_and_decode(h.make_agy_home(tmp_path / "gemini"), tmp_path / "lake", MACHINE)


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _sessions(conn, where: str = "TRUE"):
    return conn.execute(
        "SELECT harness, native_uuid, project_name, project_source, project_root_path FROM semantic_session "
        f"WHERE {where} ORDER BY harness, native_uuid").fetchall()


class TestOneProjectAcrossHarnesses:
    """Deleting this lets a Claude Code session be filed under the name of
    the directory it was started in: for a session inside a repository that
    is the wrong project, and nothing says so."""

    def test_a_claude_session_takes_its_project_from_what_antigravity_states(self, conn, projects, lake):
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE), AntigravityAdapter(lake)])
        assert _sessions(conn, "harness = 'claude_code'") == [
            ("claude_code", h.S1, "proj", "git_remote", h.CWD),
            ("claude_code", h.S2, "proj", "git_remote", h.CWD),
            ("claude_code", S3, "other", "directory_name", None),
            ("claude_code", S4, None, "temp_dir", None),
            ("claude_code", "agent-a1", "proj", "root_session", h.CWD),
        ]
        assert _sessions(conn, "harness = 'antigravity' AND session_kind = 'subagent'") == [
            ("antigravity", h.AGY_CHILD, "proj", "git_remote", h.CWD)]

    def test_the_project_is_one_row_with_both_harnesses(self, conn, projects, lake):
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE), AntigravityAdapter(lake)])
        assert conn.execute(
            "SELECT project_name, harnesses, machines, session_count, root_session_count FROM semantic_project "
            "ORDER BY 1").fetchall() == [
            ("other", ["claude_code"], [MACHINE], 1, 1),
            ("proj", ["antigravity", "claude_code"], [MACHINE], 5, 3),
        ]

    def test_load_order_does_not_change_the_answer(self, conn, projects, lake):
        """The reason it is a view: Claude Code is loaded first here, before
        anything states the repository."""
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE)])
        assert _sessions(conn, "native_uuid = ?".replace("?", f"'{h.S1}'")) == [
            ("claude_code", h.S1, "pkg", "directory_name", None)]
        build.run_build(conn, [AntigravityAdapter(lake)])
        assert _sessions(conn, f"native_uuid = '{h.S1}'") == [("claude_code", h.S1, "proj", "git_remote", h.CWD)]

    def test_without_a_statement_a_worktree_is_named_for_its_repository(self, conn, projects):
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE)])
        assert _sessions(conn, f"native_uuid = '{h.S2}'") == [("claude_code", h.S2, "proj", "worktree", h.CWD)]

    def test_another_machines_statements_say_nothing_about_this_ones_paths(self, conn, projects, lake):
        shutil.move(lake / f"machine={MACHINE}", lake / "machine=box-b")
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE), AntigravityAdapter(lake)])
        assert _sessions(conn, f"native_uuid = '{h.S1}'") == [("claude_code", h.S1, "pkg", "directory_name", None)]
        assert conn.execute(
            "SELECT machines, harnesses FROM semantic_project WHERE project_name = 'proj'").fetchall() == [
            (["box-a", "box-b"], ["antigravity", "claude_code"])]

    def test_the_nearest_stated_root_wins(self, conn, tmp_path):
        """A repository checked out inside another one is its own project."""
        inner = h.CWD + "/vendor/lib"
        home = h.make_agy_home(tmp_path / "gemini3")
        h.agy_workspaces(home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db",
                         ("file://" + h.CWD, "file://" + h.CWD, "team/Proj", None, "main"),
                         ("file://" + inner, "file://" + inner, "upstream/Lib", None, "main"))
        lake = h.mirror_and_decode(home, tmp_path / "lake3", MACHINE)
        root = tmp_path / "projects3"
        h.write_transcript(root, h.root_relpath(h.S1), [h.prompt("u1", 1, "deep", cwd=inner + "/src")])
        h.write_transcript(root, h.root_relpath(h.S2), [h.prompt("u1", 1, "outer", session_id=h.S2,
                                                                 cwd=h.CWD + "/vendor")])
        h.write_transcript(root, h.root_relpath(S3), [h.prompt("u1", 1, "sibling", session_id=S3,
                                                               cwd=h.CWD + "-other")])
        build.run_build(conn, [ClaudeCodeAdapter(root, machine=MACHINE), AntigravityAdapter(lake)])
        assert _sessions(conn, "harness = 'claude_code'") == [
            ("claude_code", h.S1, "lib", "git_remote", inner),
            ("claude_code", h.S2, "proj", "git_remote", h.CWD),
            # A path that only starts with the root's characters is not under it.
            ("claude_code", S3, "proj-other", "directory_name", None),
        ]

    def test_a_root_stated_without_a_repository_is_named_by_its_directory(self, conn, projects, tmp_path):
        home = h.make_agy_home(tmp_path / "gemini2")
        h.agy_workspaces(home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db",
                         ("file://" + h.CWD, "file://" + h.CWD, None, None, "main"))
        lake = h.mirror_and_decode(home, tmp_path / "lake2", MACHINE)
        build.run_build(conn, [ClaudeCodeAdapter(projects, machine=MACHINE), AntigravityAdapter(lake)])
        assert _sessions(conn, f"native_uuid = '{h.S1}'") == [("claude_code", h.S1, "proj", "git_root", h.CWD)]


class TestTurns:
    """Deleting this lets a turn's bounds and counts include history the
    session inherited, or lets a turn with two prompts be read as one."""

    def test_a_turn_is_its_sessions_own_events(self, conn, lake):
        build.run_build(conn, [AntigravityAdapter(lake)])
        rows = conn.execute(
            "SELECT s.native_uuid, t.turn_id, t.is_inherited, t.first_event_kind, t.first_user_text, t.event_count, "
            "t.user_message_count, t.assistant_message_count, t.tool_call_count, t.first_ordinal, t.last_ordinal "
            "FROM semantic_turn t JOIN dim_session s USING (session_key) ORDER BY 1, 2").fetchall()
        assert rows == [
            (h.AGY_ROOT, "exec-1", False, "user_message", "list the files", 3, 1, 1, 1, 0, 2),
            (h.AGY_ROOT, "exec-2", False, "assistant_message", None, 1, 0, 1, 0, 3, 3),
            (h.AGY_CHILD, "exec-1", True, None, None, 0, 0, 0, 0, None, None),
            (h.AGY_CHILD, "exec-child", False, "system", None, 2, 0, 1, 0, 2, 3),
        ]

    def test_a_claude_turn(self, conn, tmp_path):
        root = tmp_path / "projects"
        h.write_transcript(root, h.root_relpath(), [
            *h.simple_session(), h.prompt("u9", 30, "and one more thing", prompt_id="p1")])
        build.run_build(conn, [ClaudeCodeAdapter(root, machine=MACHINE)])
        assert conn.execute(
            "SELECT turn_id, first_event_kind, first_user_text, user_message_count, tool_call_count, event_count "
            "FROM semantic_turn").fetchall() == [("p1", "user_message", "fix the parser", 2, 1, 7)]


class TestViewRules:
    """Deleting this lets a view bake in an order its readers did not ask
    for, or lets a view be added without the DDL creating it."""

    def test_every_declared_view_exists(self, conn):
        existing = {r[0] for r in conn.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()}
        assert set(views.VIEWS) | {"relationship_violations"} <= existing

    def test_no_view_carries_an_order_of_its_own(self):
        for name, sql in views.VIEWS.items():
            flat = sql
            while True:
                stripped = re.sub(r"\([^()]*\)", "", flat)
                if stripped == flat:
                    break
                flat = stripped
            assert "ORDER BY" not in flat.upper(), name

    def test_the_order_check_sees_a_top_level_order(self):
        """The control for the test above."""
        flat = re.sub(r"\([^()]*\)", "", "SELECT a FROM (SELECT 1 ORDER BY 1) t ORDER BY a")
        assert flat.upper().count("ORDER BY") == 1
