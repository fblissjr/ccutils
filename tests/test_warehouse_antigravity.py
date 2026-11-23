# path-privacy: skip-file -- generic placeholder paths only
"""The Antigravity adapter of warehouse 2.0, through a real lake and a real build.

The fixture is a CLI store in the measured shape, mirrored by the lake runner
and decoded by `shaped.shape_lake` (tests/helpers_warehouse.py). The adapter
reads only the lake: what a step is and where its text was read from stay
decided by the `antigravity_*` views.
"""

import shutil
import sqlite3

import pytest

import helpers_antigravity as a
import helpers_warehouse as h
from ccutils.warehouse import build, ddl, keys
from ccutils.warehouse.sources.antigravity import AntigravityAdapter

MACHINE = "box-a"


@pytest.fixture
def home(tmp_path):
    return h.make_agy_home(tmp_path / "gemini")


@pytest.fixture
def lake(home, tmp_path):
    return h.mirror_and_decode(home, tmp_path / "lake", MACHINE)


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _build(conn, lake, **options):
    return build.run_build(conn, [AntigravityAdapter(lake)], **options)


def _key(conversation: str, machine: str = MACHINE) -> str:
    return keys.session_key(machine, "antigravity", conversation)


def _events(conn, conversation: str, columns: str, machine: str = MACHINE):
    return conn.execute(
        f"SELECT {columns} FROM fact_event WHERE session_key = ? AND NOT is_deleted ORDER BY ordinal",
        [_key(conversation, machine)]).fetchall()


class TestDiscovery:
    """Deleting this lets a conversation the index still lists go unseen, or a
    retitled conversation go unread."""

    def test_a_unit_per_conversation_per_machine(self, lake):
        adapter = AntigravityAdapter(lake)
        units = adapter.discover()
        assert sorted((u.machine, u.store, u.unit_kind, u.unit_id) for u in units) == [
            (MACHINE, h.AGY_STORE, "conversation", h.AGY_ROOT),
            (MACHINE, h.AGY_STORE, "conversation", h.AGY_CHILD),
            (MACHINE, h.AGY_STORE, "conversation", h.AGY_INDEX_ONLY),
        ]
        assert adapter.scanned() == {(MACHINE, "antigravity")}

    def test_a_change_in_the_index_alone_changes_the_fingerprint(self, home, lake):
        before = {u.unit_id: u.fingerprint for u in AntigravityAdapter(lake).discover()}
        db = sqlite3.connect(home / h.AGY_STORE / "conversation_summaries.db")
        db.execute("UPDATE conversation_summaries SET title = 'Renamed' WHERE conversation_id = ?", (h.AGY_ROOT,))
        db.commit()
        db.close()
        h.mirror_and_decode(home, lake, MACHINE)
        after = {u.unit_id: u.fingerprint for u in AntigravityAdapter(lake).discover()}
        assert after[h.AGY_ROOT] != before[h.AGY_ROOT]
        assert after[h.AGY_CHILD] == before[h.AGY_CHILD]

    def test_a_machine_decoded_by_an_older_format_is_skipped_and_named(self, lake, monkeypatch):
        """Its rows would lack whatever the newer format reads; nothing of it
        is read, and nothing of it is marked missing."""
        from ccutils.parsers.antigravity import shaped

        monkeypatch.setattr(shaped, "SHAPED_FORMAT_VERSION", shaped.SHAPED_FORMAT_VERSION + 1)
        adapter = AntigravityAdapter(lake)
        assert adapter.discover() == [] and adapter.scanned() == set()
        assert adapter.skipped_machines == {MACHINE: "decoded by an older format"}

    def test_no_lake_is_no_units_not_an_error(self, tmp_path):
        adapter = AntigravityAdapter(tmp_path / "no-lake-here")
        assert adapter.discover() == [] and adapter.scanned() == set()


class TestTheAdapterCleansUpAfterItself:
    """Deleting this lets every build leave a spill directory behind."""

    def test_close_removes_its_spill_directory(self, lake):
        from pathlib import Path

        adapter = AntigravityAdapter(lake)
        adapter.discover()
        spill = Path(adapter._tmp.name)
        assert spill.is_dir()
        adapter.close()
        assert not spill.exists()

    def test_an_adapter_dropped_without_close_leaves_nothing(self, lake):
        import gc
        from pathlib import Path

        adapter = AntigravityAdapter(lake)
        adapter.discover()
        spill = Path(adapter._tmp.name)
        del adapter
        gc.collect()
        assert not spill.exists()


class TestSessions:
    """Deleting this lets a conversation lose the tree it states, or lets one
    the app has dropped vanish with no row saying it existed."""

    def test_root_child_and_index_only(self, conn, lake):
        _build(conn, lake)
        rows = conn.execute(
            "SELECT c.session_native_id, c.session_kind, c.depth, c.title, c.agent_type, c.surface, c.store, "
            "p.session_native_id, r.session_native_id, c.source_present, c.in_index, c.line_count, "
            "(SELECT count(*) FROM fact_event e WHERE e.session_key = c.session_key) "
            "FROM dim_session c LEFT JOIN dim_session p ON p.session_key = c.parent_session_key "
            "LEFT JOIN dim_session r ON r.session_key = c.root_session_key ORDER BY 1").fetchall()
        assert rows == [
            (h.AGY_ROOT, "root", 0, "List files", None, h.AGY_STORE, h.AGY_STORE, None, h.AGY_ROOT, True, True, 4, 4),
            (h.AGY_CHILD, "subagent", 1, None, "worker", h.AGY_STORE, h.AGY_STORE, h.AGY_ROOT, h.AGY_ROOT,
             True, True, 4, 4),
            (h.AGY_INDEX_ONLY, "root", 0, "Pruned long ago", None, h.AGY_STORE, h.AGY_STORE, None, h.AGY_INDEX_ONLY,
             False, True, 9, 0),
        ]

    def test_a_conversation_the_index_does_not_list_is_still_loaded(self, conn, home, tmp_path):
        """The lake holds it; the index-driven view leaves it out."""
        unlisted = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
        db = home / h.AGY_STORE / "conversations" / f"{unlisted}.db"
        a.write_conversation_db(db, unlisted, [])
        h.agy_insert(db, [a.cli_step_row(0, a.USER_INPUT, a.BASE_TS, owner=unlisted, source=4, text="hello")])
        result = _build(conn, h.mirror_and_decode(home, tmp_path / "lake", MACHINE))
        assert result.units_loaded == 4
        assert conn.execute(
            "SELECT session_kind, depth, root_session_key, title, in_index, source_present FROM dim_session "
            "WHERE session_native_id = ?", [unlisted]).fetchone() == ("unknown", None, None, None, False, True)
        assert _events(conn, unlisted, "event_kind, text") == [("user_message", "hello")]

    def test_first_and_last_event_times(self, conn, lake):
        _build(conn, lake)
        assert conn.execute(
            "SELECT epoch(first_event_at)::BIGINT - ?, epoch(last_event_at)::BIGINT - ? FROM dim_session "
            "WHERE session_native_id = ?", [a.BASE_TS, a.BASE_TS, h.AGY_ROOT]).fetchone() == (0, 3)


class TestEvents:
    """Deleting this lets a step become the wrong kind of event, lose its
    turn, or be keyed on an index a revert can re-use."""

    def test_one_event_per_step(self, conn, lake):
        _build(conn, lake)
        rows = _events(conn, h.AGY_ROOT, "native_event_id, event_kind, native_type, actor, turn_id, response_id, "
                                         "text, text_source, thinking_text, has_thinking, is_inherited")
        t = a.BASE_TS
        assert rows == [
            (f"S0@{t}", "user_message", "USER_INPUT", "user", "exec-1", None, "list the files", "database",
             None, False, False),
            (f"S1@{t + 1}", "assistant_message", "PLANNER_RESPONSE", "assistant", "exec-1", "0", "Listing.",
             "database", "ls first", True, False),
            (f"S2@{t + 2}", "tool_call", "GENERIC", "assistant", "exec-1", None, None, None, None, False, False),
            (f"S3@{t + 3}", "assistant_message", "PLANNER_RESPONSE", "assistant", "exec-2", "1", "One file.",
             "database", None, False, False),
        ]

    def test_times_are_utc_and_keyed(self, conn, lake):
        _build(conn, lake)
        row = conn.execute(
            "SELECT epoch(event_ts)::BIGINT, date_key = CAST(strftime(event_ts, '%Y%m%d') AS INTEGER), "
            "turn_key IS NOT NULL FROM fact_event WHERE session_key = ? AND ordinal = 0", [_key(h.AGY_ROOT)]
        ).fetchone()
        assert row == (a.BASE_TS, True, True)

    def test_a_childs_replayed_steps_are_inherited_and_name_their_owner(self, conn, lake):
        _build(conn, lake)
        assert _events(conn, h.AGY_CHILD, "ordinal, event_kind, is_inherited, owner_session_key, turn_id") == [
            (0, "user_message", True, _key(h.AGY_ROOT), "exec-1"),
            (1, "assistant_message", True, _key(h.AGY_ROOT), "exec-1"),
            (2, "system", False, None, "exec-child"),
            (3, "assistant_message", False, None, "exec-child"),
        ]
        assert conn.execute("SELECT count(*) FROM etl.relationship_violations").fetchone()[0] == 0


class TestToolCalls:
    """Deleting this lets a tool step be an event with no call row, or a call
    lose the output its own step holds."""

    def test_the_call_and_its_result_are_the_step(self, conn, lake):
        _build(conn, lake)
        row = conn.execute(
            "SELECT c.tool_name, c.native_call_id, json_extract_string(c.args_json, '$.CommandLine'), c.has_result, "
            "c.is_error, c.result_text, c.result_text_source, c.result_at, c.status_native, c.is_inherited, "
            "t.tool_category, t.harness, e.ordinal FROM fact_tool_call c JOIN dim_tool t USING (tool_key) "
            "JOIN fact_event e USING (event_key)").fetchone()
        assert row == ("run_command", "call_1", "ls", True, False, "a.py\n", "database", None, "DONE", False,
                       "execute", "antigravity", 2)

    def test_a_failed_call_is_an_error(self, conn, home, tmp_path):
        db = home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db"
        h.agy_insert(db, [a.cli_step_row(4, a.GENERIC, a.BASE_TS + 4, owner=h.AGY_ROOT, status=7,
                                         tool=("call_2", "run_command", "{}"), output="boom")])
        _build(conn, h.mirror_and_decode(home, tmp_path / "lake", MACHINE))
        assert conn.execute(
            "SELECT native_call_id, is_error, status_native FROM fact_tool_call ORDER BY 1").fetchall() == [
            ("call_1", False, "DONE"), ("call_2", True, "ERROR")]


class TestUsage:
    """Deleting this lets a fork's replayed usage be counted as its own, or
    an enum number be mistaken for a model name."""

    def test_a_row_per_step_that_states_usage(self, conn, lake):
        _build(conn, lake)
        rows = conn.execute(
            "SELECT s.session_native_id, e.ordinal, u.usage_kind, u.input_tokens, u.output_tokens, "
            "u.cache_read_tokens, u.cache_write_tokens, u.thinking_tokens, u.is_inherited, m.model_ref, "
            "m.model_name, m.model_enum FROM fact_usage u JOIN dim_session s USING (session_key) "
            "JOIN fact_event e ON e.event_key = u.event_key LEFT JOIN dim_model m ON m.model_key = u.model_key "
            "ORDER BY 1, 2").fetchall()
        enum = ("antigravity/enum:1417", None, 1417)
        assert rows == [
            (h.AGY_ROOT, 1, "response", 100, 20, 5000, None, 7, False, *enum),
            (h.AGY_ROOT, 3, "response", 130, 4, None, None, None, False, *enum),
            (h.AGY_CHILD, 1, "response", 100, 20, 5000, None, 7, True, *enum),
            (h.AGY_CHILD, 3, "response", 50, 5, None, None, None, False, None, None, None),
        ]


class TestNoThinking:
    """Deleting this lets `--no-thinking` be ignored on the second harness."""

    def test_thinking_text_is_dropped_and_the_fact_that_it_existed_is_kept(self, conn, lake):
        _build(conn, lake, include_thinking=False)
        assert conn.execute(
            "SELECT count(*) FILTER (WHERE thinking_text IS NOT NULL), count(*) FILTER (WHERE has_thinking) "
            "FROM fact_event").fetchone() == (0, 3)
        assert conn.execute(
            "SELECT count(*) FROM fact_event WHERE concat_ws(' ', text, payload_json) LIKE '%ls first%'"
        ).fetchone()[0] == 0


class TestWorkspaces:
    """Deleting this lets what a conversation states about a repository be
    lost, or a credential in a remote URL reach the warehouse."""

    def test_stated_workspaces_with_their_repository(self, conn, lake):
        _build(conn, lake)
        rows = conn.execute(
            "SELECT b.ordinal, w.path, w.path_class, b.stated_by, b.git_root_path, b.repo_slug, b.git_remote, "
            "b.git_branch FROM bridge_session_workspace b JOIN dim_workspace w USING (workspace_key) "
            "WHERE b.session_key = ? ORDER BY 1", [_key(h.AGY_ROOT)]).fetchall()
        assert rows == [
            (0, h.CWD, "home", "workspace_metadata", h.CWD, "team/Proj", "https://git.example.com/team/Proj.git",
             "main"),
            (1, h.CWD + "/docs", "home", "workspace_metadata", None, None, None, None),
        ]
        assert conn.execute(
            "SELECT w.path FROM dim_session s JOIN dim_workspace w USING (workspace_key) "
            "WHERE s.session_key = ?", [_key(h.AGY_ROOT)]).fetchone()[0] == h.CWD

    def test_no_credential_survives_anywhere(self, conn, lake):
        _build(conn, lake)
        assert conn.execute(
            "SELECT count(*) FROM bridge_session_workspace WHERE git_remote LIKE '%s3cret%' OR git_remote LIKE '%dev%'"
        ).fetchone()[0] == 0

    def test_a_conversation_whose_blob_states_none_falls_back_to_its_index_row(self, conn, lake):
        _build(conn, lake)
        assert conn.execute(
            "SELECT w.path, b.stated_by FROM bridge_session_workspace b JOIN dim_workspace w USING (workspace_key) "
            "WHERE b.session_key = ?", [_key(h.AGY_CHILD)]).fetchall() == [(h.CWD, "conversation_index")]


class TestIncrementalOverTheLake:
    """Deleting this lets an unchanged lake be re-read, or a step the app
    emptied lose the text the archive kept."""

    def test_a_second_build_reads_nothing(self, conn, lake):
        _build(conn, lake)
        second = _build(conn, lake)
        assert (second.units_unchanged, second.units_loaded, second.rows_updated) == (3, 0, 0)

    def test_a_cleared_step_keeps_its_row_and_reads_the_archived_text(self, conn, home, lake):
        first = _build(conn, lake)
        db = sqlite3.connect(home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db")
        step_type, meta = db.execute("SELECT step_type, metadata FROM steps WHERE idx = 3").fetchone()
        db.execute("UPDATE steps SET status = 5, step_payload = ? WHERE idx = 3",
                   (a.step_payload(step_type, a.CLEARED, meta),))
        db.commit()
        db.close()
        h.mirror_and_decode(home, lake, MACHINE)
        second = _build(conn, lake)
        assert (second.units_changed, second.units_unchanged, second.rows_soft_deleted) == (1, 2, 0)
        assert _events(conn, h.AGY_ROOT, "ordinal, text, text_source, is_cleared, status_native, etl_build_id")[2:] == [
            (2, None, None, False, "DONE", first.build_id),
            (3, "One file.", "archive", True, "CLEARED", second.build_id),
        ]


class TestARevertedBranch:
    """A revert truncates a conversation and the new branch re-uses the
    indices (docs/ANTIGRAVITY_CONTRACT.md claim 14). Deleting this lets a
    revert merge the two branches' steps under one index, or fail the build."""

    def _revert(self, home):
        """Drop steps 2 and 3 and write a different branch under the same indices."""
        db = sqlite3.connect(home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db")
        db.execute("DELETE FROM steps WHERE idx >= 2")
        db.commit()
        db.close()
        t = a.BASE_TS + 600
        h.agy_insert(home / h.AGY_STORE / "conversations" / f"{h.AGY_ROOT}.db", [
            a.cli_step_row(2, a.USER_INPUT, t, owner=h.AGY_ROOT, source=4, text="no, count them instead",
                           execution_id="exec-3"),
            a.cli_step_row(3, a.PLANNER_RESPONSE, t + 1, owner=h.AGY_ROOT, text="There is one.",
                           usage={2: 140, 3: 6}, generation=1, model_enum=1417, execution_id="exec-3"),
        ])

    def test_the_new_branch_replaces_the_old_one_and_the_old_rows_say_so(self, conn, home, lake):
        first = _build(conn, lake)
        self._revert(home)
        h.mirror_and_decode(home, lake, MACHINE)
        second = _build(conn, lake)
        assert (second.status, second.units_failed, second.batches_retried) == ("success", 0, 0)
        t = a.BASE_TS
        rows = conn.execute(
            "SELECT native_event_id, event_kind, text, is_deleted, etl_build_id FROM fact_event "
            "WHERE session_key = ? ORDER BY ordinal, event_ts", [_key(h.AGY_ROOT)]).fetchall()
        assert rows == [
            (f"S0@{t}", "user_message", "list the files", False, first.build_id),
            (f"S1@{t + 1}", "assistant_message", "Listing.", False, first.build_id),
            # The abandoned branch: its rows stay, marked as no longer produced.
            (f"S2@{t + 2}", "tool_call", None, True, second.build_id),
            (f"S2@{t + 600}", "user_message", "no, count them instead", False, second.build_id),
            (f"S3@{t + 3}", "assistant_message", "One file.", True, second.build_id),
            (f"S3@{t + 601}", "assistant_message", "There is one.", False, second.build_id),
        ]

    def test_calls_usage_and_turns_follow_the_live_branch(self, conn, home, lake):
        _build(conn, lake)
        self._revert(home)
        h.mirror_and_decode(home, lake, MACHINE)
        _build(conn, lake)
        key = _key(h.AGY_ROOT)
        assert conn.execute(
            "SELECT count(*) FILTER (WHERE NOT is_deleted), count(*) FILTER (WHERE is_deleted) FROM fact_tool_call "
            "WHERE session_key = ?", [key]).fetchone() == (0, 1)
        assert conn.execute(
            "SELECT output_tokens, is_deleted FROM fact_usage WHERE session_key = ? ORDER BY usage_ts",
            [key]).fetchall() == [(20, False), (4, True), (6, False)]
        assert conn.execute(
            "SELECT turn_id, event_count FROM semantic_turn WHERE session_key = ? ORDER BY 1", [key]).fetchall() == [
            ("exec-1", 2), ("exec-3", 2)]
        assert conn.execute("SELECT count(*) FROM etl.relationship_violations WHERE is_required").fetchone()[0] == 0

    def test_a_warehouse_built_after_the_revert_holds_only_the_live_branch(self, conn, home, lake):
        self._revert(home)
        h.mirror_and_decode(home, lake, MACHINE)
        _build(conn, lake)
        assert _events(conn, h.AGY_ROOT, "ordinal, text") == [
            (0, "list the files"), (1, "Listing."), (2, "no, count them instead"), (3, "There is one.")]
        assert conn.execute("SELECT count(*) FROM fact_event WHERE is_deleted").fetchone()[0] == 0


class TestTwoMachines:
    """Deleting this lets two machines that hold the same conversation id
    share its rows."""

    def test_each_machine_has_its_own_sessions(self, conn, lake):
        shutil.copytree(lake / f"machine={MACHINE}", lake / "machine=box-b")
        result = _build(conn, lake)
        # Loaded in one batch the first time: a batch that mixed the two
        # machines' rows would fail and be saved by its unit-by-unit retry.
        assert (result.units_loaded, result.batches_retried) == (6, 0)
        assert conn.execute(
            "SELECT machine, count(*), count(DISTINCT session_key) FROM dim_session GROUP BY 1 ORDER BY 1"
        ).fetchall() == [("box-a", 3, 3), ("box-b", 3, 3)]
        assert conn.execute("SELECT count(*), count(DISTINCT event_key) FROM fact_event").fetchone() == (16, 16)
        assert _events(conn, h.AGY_CHILD, "owner_session_key", machine="box-b")[0] == (_key(h.AGY_ROOT, "box-b"),)
