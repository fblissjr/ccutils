# path-privacy: skip-file -- generic placeholder paths only
"""The Claude Code adapter of warehouse 2.0, through a real lake and a real build.

Fixtures use the measured transcript shape (tests/helpers_warehouse.py), and
every build here mirrors them into a lake first: the adapter reads the
archive, never the projects directory. Each class holds one thing the adapter
settles, named in docs/WAREHOUSE.md, and says what breaks if it is deleted.
"""

import json

import pytest

import helpers_warehouse as h
from ccutils.parsers.claude_code import git_observe
from ccutils.warehouse import build, ddl, keys

MACHINE = "box-a"


@pytest.fixture
def projects(tmp_path):
    root = tmp_path / "claude" / "projects"
    root.mkdir(parents=True)
    return root


@pytest.fixture
def conn():
    c = ddl.open_warehouse(":memory:")
    yield c
    c.close()


def _build(conn, projects, *, observe=None, **options):
    """Mirror the projects directory into its lake, then build from the lake."""
    return build.run_build(conn, [h.claude_adapter(projects, MACHINE, observe=observe)], **options)


def _session_key(relpath: str, machine: str = MACHINE) -> str:
    return keys.session_key(machine, "claude_code", relpath)


def _events(conn, relpath: str, columns: str = "native_event_id, event_kind, text"):
    return conn.execute(
        f"SELECT {columns} FROM fact_event WHERE session_key = ? AND NOT is_deleted ORDER BY ordinal, sub_ordinal",
        [_session_key(relpath)]).fetchall()


class TestDiscovery:
    """Deleting this lets a file that is not a transcript become a session, or
    lets an agent that grows under an unchanged parent go unread."""

    def test_units_are_transcripts_named_by_their_place(self, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u1", 1, "task", agent_id="a1")])
        h.write_transcript(projects, h.agent_relpath("w1", below="workflows/wf-1/"),
                           [h.prompt("u1", 1, "task", agent_id="w1")])
        (projects / h.PROJECT / h.S1 / "subagents" / "workflows" / "wf-1" / "journal.jsonl").write_text("{}\n")
        (projects / h.PROJECT / h.S1 / "tool-results").mkdir()
        (projects / h.PROJECT / h.S1 / "tool-results" / "toolu_1.txt").write_text("big output")
        units = h.claude_adapter(projects, MACHINE).discover()
        assert sorted(u.unit_id for u in units) == sorted([
            h.root_relpath(), h.agent_relpath("a1"), h.agent_relpath("w1", below="workflows/wf-1/")])
        assert {(u.machine, u.harness, u.unit_kind) for u in units} == {(MACHINE, "claude_code", "transcript")}

    def test_a_sidecar_change_is_a_change_of_its_agent(self, projects):
        path = h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u1", 1, "task", agent_id="a1")],
                                  sidecar={"agentType": "Explore"})
        before = h.claude_adapter(projects, MACHINE).discover()[0].fingerprint
        assert h.claude_adapter(projects, MACHINE).discover()[0].fingerprint == before
        path.with_name("agent-a1.meta.json").write_text(json.dumps({"agentType": "Explore", "spawnDepth": 1}))
        assert h.claude_adapter(projects, MACHINE).discover()[0].fingerprint != before


class TestSessionIdentity:
    """Deleting this lets two agents that share an id under different parents
    be one session, flip-flopping between two bodies with load order
    (docs/JSONL_CONTRACT.md claim 15)."""

    def test_the_same_agent_id_under_two_parents_is_two_sessions(self, conn, projects):
        h.write_transcript(projects, h.agent_relpath("a1", session_id=h.S1),
                           [h.prompt("u1", 1, "first task", agent_id="a1")], sidecar={"agentType": "Explore"})
        h.write_transcript(projects, h.agent_relpath("a1", session_id=h.S2),
                           [h.prompt("u1", 1, "second task", agent_id="a1", session_id=h.S2)],
                           sidecar={"agentType": "Plan"})
        _build(conn, projects)
        rows = conn.execute(
            "SELECT s.agent_type, e.text FROM dim_session s JOIN fact_event e USING (session_key) ORDER BY 1"
        ).fetchall()
        assert rows == [("Explore", "first task"), ("Plan", "second task")]

    def test_an_agent_is_not_its_parent_though_every_line_names_the_parent(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u9", 1, "task", agent_id="a1")])
        _build(conn, projects)
        assert conn.execute("SELECT count(*) FROM dim_session").fetchone()[0] == 2
        assert _events(conn, h.agent_relpath("a1")) == [("L1.0", "user_message", "task")]

    def test_the_machine_is_part_of_the_identity(self, conn, projects):
        """Two machines' lakes in one base hold the same transcript path."""
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        build.run_build(conn, [h.claude_adapter(projects, "box-a")])
        second = build.run_build(conn, [h.claude_adapter(projects, "box-b")])
        assert (second.units_new, second.units_unchanged, second.units_missing) == (1, 1, 0)
        assert conn.execute(
            "SELECT machine, count(*) FROM dim_session WHERE source_present GROUP BY 1 ORDER BY 1"
        ).fetchall() == [("box-a", 1), ("box-b", 1)]


class TestSessionRow:
    """Deleting this lets a session lose what only its own lines state: its
    title, where it ran, and how many of its lines are not events."""

    def test_a_root_session(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        row = conn.execute(
            "SELECT session_kind, depth, root_session_key = session_key, parent_session_key, title, surface, "
            "app_version, git_branch, native_uuid, line_count, state_line_count, unparsed_line_count, "
            "source_present, first_event_at::VARCHAR, last_event_at::VARCHAR FROM dim_session").fetchone()
        assert row == ("root", 0, True, None, "Fix the parser", "cli", "2.1.300", "main", h.S1, 9, 2, 0, True,
                       "2026-05-06 07:00:01", "2026-05-06 07:00:07")

    def test_a_custom_title_wins_over_the_generated_one(self, conn, projects):
        lines = [h.state("custom-title", customTitle="Mine"), *h.simple_session()]
        h.write_transcript(projects, h.root_relpath(), lines)
        _build(conn, projects)
        assert conn.execute("SELECT title FROM dim_session").fetchone()[0] == "Mine"

    def test_a_line_that_is_not_json_is_counted_not_lost_silently(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [*h.simple_session(), '{"type": "user", "uuid": "cut'])
        _build(conn, projects)
        assert conn.execute("SELECT line_count, unparsed_line_count FROM dim_session").fetchone() == (10, 1)

    def test_an_agent_states_its_tree_in_the_sidecar(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u1", 1, "outer", agent_id="a1")],
                           sidecar={"agentType": "general-purpose", "description": "outer job", "spawnDepth": 1,
                                    "toolUseId": "toolu_spawn"})
        h.write_transcript(projects, h.agent_relpath("b2"), [h.prompt("u1", 1, "inner", agent_id="b2")],
                           sidecar={"agentType": "Explore", "spawnDepth": 2, "parentAgentId": "a1"})
        _build(conn, projects)
        rows = conn.execute(
            "SELECT c.native_uuid, c.session_kind, c.depth, c.agent_type, c.agent_description, "
            "c.spawn_call_native_id, p.native_uuid, r.native_uuid, c.is_fork "
            "FROM dim_session c LEFT JOIN dim_session p ON p.session_key = c.parent_session_key "
            "LEFT JOIN dim_session r ON r.session_key = c.root_session_key "
            "WHERE c.session_kind = 'subagent' ORDER BY 1").fetchall()
        assert rows == [
            ("agent-a1", "subagent", 1, "general-purpose", "outer job", "toolu_spawn", h.S1, h.S1, False),
            ("agent-b2", "subagent", 2, "Explore", None, None, "agent-a1", h.S1, False),
        ]

    def test_an_agent_with_no_sidecar_states_no_depth(self, conn, projects):
        """Absent is not a value: depth is read, never walked or defaulted."""
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u1", 1, "task", agent_id="a1")])
        _build(conn, projects)
        assert conn.execute("SELECT depth, is_fork, agent_type FROM dim_session").fetchone() == (None, None, None)
        assert conn.execute(
            "SELECT child_column FROM etl.relationship_violations WHERE NOT is_required ORDER BY 1"
        ).fetchall() == [("parent_session_key",), ("root_session_key",)]


class TestEvents:
    """Deleting this lets the timeline lose a block, gain a row for a line
    that is not an event, or key an event on something that repeats."""

    def test_one_row_per_stated_unit_in_order(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        assert _events(conn, h.root_relpath(), "native_event_id, event_kind, native_type, native_subtype, actor, text") == [
            ("L2.0", "user_message", "user", None, "user", "fix the parser"),
            ("L3.0", "thinking", "assistant", "thinking", "assistant", None),
            ("L4.0", "assistant_message", "assistant", "text", "assistant", "I will read it."),
            ("L5.0", "tool_call", "assistant", "tool_use", "assistant", None),
            ("L7.0", "assistant_message", "assistant", "text", "assistant", "Done."),
            ("L8.0", "system", "system", "turn_duration", "harness", None),
        ]

    def test_an_entry_with_several_blocks_is_several_events(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"),
            h.assistant("a1", 2, [h.text("first"), h.thinking("why"), h.tool_use("toolu_1", "Bash", command="ls"),
                                  h.text("second")]),
        ])
        _build(conn, projects)
        assert _events(conn, h.root_relpath())[1:] == [
            ("L2.0", "assistant_message", "first"), ("L2.1", "thinking", None),
            ("L2.2", "tool_call", None), ("L2.3", "assistant_message", "second")]

    def test_a_repeated_uuid_is_two_events(self, conn, projects):
        """An entry uuid repeats inside a file; the line is the identity."""
        again = h.assistant("a1", 2, [h.text("same entry")])
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go"), again, again])
        _build(conn, projects)
        assert _events(conn, h.root_relpath(), "native_event_id, native_uuid")[1:] == [("L2.0", "a1"), ("L3.0", "a1")]

    def test_a_timestamped_type_nobody_listed_is_still_a_row(self, conn, projects):
        entry = {"type": "something-new", "uuid": "n1", "timestamp": "2026-05-06T07:00:09.000Z", "sessionId": h.S1,
                 "detail": {"k": 1}}
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go"), entry])
        _build(conn, projects)
        row = conn.execute(
            "SELECT event_kind, native_type, json_extract_string(payload_json, '$.detail.k') FROM fact_event "
            "WHERE native_type = 'something-new'").fetchone()
        assert row == ("harness_event", "something-new", "1")

    def test_an_entry_with_nothing_in_it_still_happened(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go"), h.assistant("a1", 2, [])])
        _build(conn, projects)
        assert _events(conn, h.root_relpath(), "native_event_id, event_kind, native_type")[1:] == [
            ("L2.0", "other", "assistant")]

    def test_user_text_and_images_are_one_message(self, conn, projects):
        content = [{"type": "text", "text": "look at"}, {"type": "image", "source": {"data": "AAAA"}},
                   {"type": "text", "text": "this"}]
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, content)])
        _build(conn, projects)
        assert _events(conn, h.root_relpath()) == [("L1.0", "user_message", "look at\nthis")]

    def test_the_images_of_a_user_message_are_on_its_row(self, conn, projects):
        """An image the user pasted is part of what they said. It was once
        dropped: the row held the text and nothing said an image was there
        (UAT, 2026-12-05)."""
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, [image, image, {"type": "text", "text": "what is this"}]),
            h.prompt("u2", 2, [image]),
            h.prompt("u3", 3, "words only"),
        ])
        _build(conn, projects)
        rows = _events(conn, h.root_relpath(), "native_event_id, text, payload_json")
        assert [(r[0], r[1], r[2] and json.loads(r[2])) for r in rows] == [
            ("L1.0", "what is this", [image, image]),
            ("L2.0", None, [image]),
            ("L3.0", "words only", None),
        ]

    def test_times_are_utc(self, conn, projects):
        entry = h.prompt("u1", 1, "go")
        entry["timestamp"] = "2026-05-06T09:00:01.500+02:00"
        h.write_transcript(projects, h.root_relpath(), [entry])
        _build(conn, projects)
        assert conn.execute("SELECT event_ts::VARCHAR, date_key, time_key FROM fact_event").fetchone() == (
            "2026-05-06 07:00:01.5", 20260506, 700)


class TestTurns:
    """Deleting this lets an event lose the turn its prompt started, or lets
    the first prompt's id reach back over what came before it
    (docs/JSONL_CONTRACT.md claim 16)."""

    def test_a_prompt_id_is_carried_to_what_follows_it(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [
            h.system("s0", 0, "informational"),
            h.prompt("u1", 1, "first", prompt_id="p1"),
            h.assistant("a1", 2, [h.text("one")], msg_id="m1"),
            h.prompt("u2", 3, "second", prompt_id="p2"),
            h.assistant("a2", 4, [h.text("two")], msg_id="m2"),
        ])
        _build(conn, projects)
        assert _events(conn, h.root_relpath(), "native_event_id, turn_id") == [
            ("L1.0", None), ("L2.0", "p1"), ("L3.0", "p1"), ("L4.0", "p2"), ("L5.0", "p2")]
        assert conn.execute("SELECT count(DISTINCT turn_key), count(turn_key) FROM fact_event").fetchone() == (2, 4)


class TestToolCalls:
    """Deleting this lets a call lose its result, pair with another call's,
    or report an error state the transcript does not state."""

    def test_a_call_and_its_result_are_one_row(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        row = conn.execute(
            "SELECT c.tool_name, c.native_call_id, json_extract_string(c.args_json, '$.file_path'), c.has_result, "
            "c.is_error, c.result_text, c.result_text_source, c.result_payload_json, c.result_native_event_id, "
            "c.called_at::VARCHAR, c.result_at::VARCHAR, c.turn_key IS NOT NULL, t.tool_category, e.event_kind "
            "FROM fact_tool_call c JOIN dim_tool t USING (tool_key) JOIN fact_event e USING (event_key)").fetchone()
        assert row == ("Read", "toolu_1", h.CWD + "/parser.py", True, False, "def parse(): ...", "transcript",
                       '{"numLines":1}', "L6.0", "2026-05-06 07:00:04", "2026-05-06 07:00:05", True, "read",
                       "tool_call")

    def test_is_error_is_stated_absent_or_unknown(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"),
            h.assistant("a1", 2, [h.tool_use("t_ok", "Bash", command="true")], msg_id="m1"),
            h.assistant("a2", 3, [h.tool_use("t_bad", "Bash", command="false")], msg_id="m1"),
            h.assistant("a3", 4, [h.tool_use("t_open", "Bash", command="sleep 9")], msg_id="m1"),
            h.tool_result("u2", 5, "t_ok", "fine"),
            h.tool_result("u3", 6, "t_bad", "exit 1", is_error=True, payload="Error: exit 1"),
        ])
        _build(conn, projects)
        assert conn.execute(
            "SELECT native_call_id, has_result, is_error, result_text FROM fact_tool_call ORDER BY 1").fetchall() == [
            ("t_bad", True, True, "exit 1"), ("t_ok", True, False, "fine"), ("t_open", False, None, None)]

    def test_a_result_made_of_blocks_keeps_its_text(self, conn, projects):
        content = [{"type": "text", "text": "part one"}, {"type": "image", "source": {}},
                   {"type": "text", "text": "part two"}]
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"), h.assistant("a1", 2, [h.tool_use("t1", "Read", file_path="x")]),
            h.tool_result("u2", 3, "t1", content)])
        _build(conn, projects)
        assert conn.execute("SELECT result_text FROM fact_tool_call").fetchone()[0] == "part one\npart two"

    def test_a_call_id_that_repeats_pairs_by_occurrence(self, conn, projects):
        """A transcript can replay a stretch of itself, id and all."""
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"),
            h.assistant("a1", 2, [h.tool_use("t1", "Bash", command="ls")]),
            h.tool_result("u2", 3, "t1", "first"),
            h.assistant("a1", 2, [h.tool_use("t1", "Bash", command="ls")]),
            h.tool_result("u2", 3, "t1", "second"),
        ])
        _build(conn, projects)
        assert conn.execute(
            "SELECT e.native_event_id, c.result_text, c.result_native_event_id FROM fact_tool_call c "
            "JOIN fact_event e USING (event_key) ORDER BY e.ordinal").fetchall() == [
            ("L2.0", "first", "L3.0"), ("L4.0", "second", "L5.0")]

    def test_a_result_whose_call_is_not_in_the_file_is_an_event(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"), h.tool_result("u2", 2, "toolu_elsewhere", "orphaned output")])
        _build(conn, projects)
        assert _events(conn, h.root_relpath())[1:] == [("L2.0", "tool_result", "orphaned output")]
        assert conn.execute("SELECT count(*) FROM fact_tool_call").fetchone()[0] == 0

    def test_a_payload_beside_two_results_belongs_to_neither(self, conn, projects):
        """The payload is stated on the entry, not on a block."""
        both = h.tool_result("u2", 4, "t1", "one", payload={"numLines": 1},
                             extra_blocks=[{"type": "tool_result", "tool_use_id": "t2", "content": "two"}])
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"),
            h.assistant("a1", 2, [h.tool_use("t1", "Read", file_path="x")]),
            h.assistant("a2", 3, [h.tool_use("t2", "Read", file_path="y")]), both])
        _build(conn, projects)
        assert conn.execute(
            "SELECT native_call_id, result_text, result_payload_json FROM fact_tool_call ORDER BY 1").fetchall() == [
            ("t1", "one", None), ("t2", "two", None)]

    def test_a_result_beside_a_prompt_keeps_both(self, conn, projects):
        """The measured shape of a fork's first own entry."""
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"), h.assistant("a1", 2, [h.tool_use("t1", "Agent", prompt="x")]),
            h.tool_result("u2", 3, "t1", "Fork started", extra_blocks=[{"type": "text", "text": "your task"}])])
        _build(conn, projects)
        assert _events(conn, h.root_relpath())[2:] == [("L3.1", "user_message", "your task")]
        assert conn.execute("SELECT result_text FROM fact_tool_call").fetchone()[0] == "Fork started"


class TestUsage:
    """Deleting this lets usage be read from a response's first entry, which
    understates output tokens (docs/JSONL_CONTRACT.md claim 17), or counted
    once per entry."""

    def test_one_row_per_response_with_its_final_usage(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        rows = conn.execute(
            "SELECT u.response_id, u.output_tokens, u.input_tokens, u.cache_read_tokens, u.cache_write_tokens, "
            "u.thinking_tokens, u.usage_kind, m.model_name, m.provider, m.model_family, e.native_event_id, "
            "u.turn_key IS NOT NULL FROM fact_usage u JOIN dim_model m USING (model_key) "
            "JOIN fact_event e ON e.event_key = u.event_key ORDER BY 1").fetchall()
        assert rows == [
            ("msg_1", 42, 3, 100, 20, None, "response", "claude-opus-5", "anthropic", "opus", "L5.0", True),
            ("msg_2", 7, 3, 100, 20, None, "response", "claude-opus-5", "anthropic", "opus", "L7.0", True),
        ]


class TestNoThinking:
    """Deleting this lets `--no-thinking` be accepted and ignored: the flag's
    effect is asserted, not its acceptance."""

    def test_thinking_text_is_present_by_default(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        assert conn.execute(
            "SELECT thinking_text, has_thinking, text FROM fact_event WHERE event_kind = 'thinking'"
        ).fetchone() == ("let me look", True, None)

    def test_no_thinking_keeps_the_block_and_drops_its_text(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects, include_thinking=False)
        assert conn.execute(
            "SELECT thinking_text, has_thinking FROM fact_event WHERE event_kind = 'thinking'").fetchone() == (None, True)
        hits = conn.execute(
            "SELECT count(*) FROM fact_event WHERE concat_ws(' ', text, thinking_text, payload_json) LIKE '%let me look%'"
        ).fetchone()[0]
        assert hits == 0

    def test_an_empty_thinking_block_has_no_text(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go"), h.assistant("a1", 2, [h.thinking("")])])
        _build(conn, projects)
        assert conn.execute(
            "SELECT thinking_text, has_thinking FROM fact_event WHERE event_kind = 'thinking'").fetchone() == (None, True)


class TestInheritedHistory:
    """Deleting this lets a fork be described by its spawner's conversation
    (docs/JSONL_CONTRACT.md claims 12 and 18)."""

    def _fork(self, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("f1"), [
            h.prompt("u1", 1, "fix the parser", agent_id="f1"),
            h.assistant("a3", 4, [h.tool_use("toolu_1", "Read", file_path="x")], msg_id="msg_1", agent_id="f1"),
            h.assistant("a9", 8, [h.tool_use("toolu_fork", "Agent", prompt="branch off")], msg_id="msg_3",
                        agent_id="f1"),
            h.tool_result("u9", 9, "toolu_fork", "Fork started", agent_id="f1",
                          extra_blocks=[{"type": "text", "text": "branch off"}]),
            h.assistant("b1", 10, [h.text("fork's own work")], msg_id="msg_4", agent_id="f1"),
        ], sidecar={"agentType": "fork", "isFork": True, "toolUseId": "toolu_fork", "spawnDepth": 1})

    def test_a_forks_prefix_is_inherited_and_the_rest_is_its_own(self, conn, projects):
        self._fork(projects)
        _build(conn, projects)
        rows = _events(conn, h.agent_relpath("f1"), "native_event_id, is_inherited, owner_session_key")
        root = _session_key(h.root_relpath())
        assert rows == [("L1.0", True, root), ("L2.0", True, root), ("L3.0", True, root),
                        ("L4.1", False, None), ("L5.0", False, None)]
        assert conn.execute("SELECT is_fork FROM dim_session WHERE native_uuid = 'agent-f1'").fetchone()[0] is True

    def test_calls_and_usage_carry_the_same_mark(self, conn, projects):
        self._fork(projects)
        _build(conn, projects)
        fork = _session_key(h.agent_relpath("f1"))
        assert conn.execute(
            "SELECT native_call_id, is_inherited FROM fact_tool_call WHERE session_key = ? ORDER BY called_at",
            [fork]).fetchall() == [("toolu_1", True), ("toolu_fork", True)]
        assert conn.execute(
            "SELECT response_id, is_inherited FROM fact_usage WHERE session_key = ? ORDER BY usage_ts",
            [fork]).fetchall() == [("msg_1", True), ("msg_3", True), ("msg_4", False)]

    def test_an_entry_that_states_where_it_was_copied_from(self, conn, projects):
        copied = h.prompt("u1", 1, "earlier work", session_id=h.S2,
                          forkedFrom={"sessionId": h.S1, "messageUuid": "u1"})
        h.write_transcript(projects, h.root_relpath(h.S2), [copied, h.prompt("u2", 2, "new work", session_id=h.S2)])
        _build(conn, projects)
        assert _events(conn, h.root_relpath(h.S2), "text, is_inherited, owner_native_session_id") == [
            ("earlier work", True, h.root_relpath(h.S1)), ("new work", False, None)]

    def test_a_session_that_is_not_a_fork_inherits_nothing(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), h.simple_session())
        _build(conn, projects)
        assert conn.execute("SELECT DISTINCT is_inherited FROM fact_event").fetchall() == [(False,)]


class TestWorkspaces:
    """Deleting this lets a session that moved between directories be filed
    under one, or two machines' same path be one workspace."""

    def test_every_directory_a_session_ran_in(self, conn, projects):
        worktree = h.CWD + "/.claude/worktrees/feature-x"
        h.write_transcript(projects, h.root_relpath(), [
            h.prompt("u1", 1, "go"),
            h.assistant("a1", 2, [h.text("moving")], cwd=worktree),
            h.assistant("a2", 3, [h.text("still there")], msg_id="m2", cwd=worktree + "/"),
            h.assistant("a3", 4, [h.text("scratch")], msg_id="m3", cwd="/private/tmp/claude-501/scratch"),
        ])
        _build(conn, projects)
        rows = conn.execute(
            "SELECT b.ordinal, w.path, w.path_class, w.dir_name, w.worktree_of_path, b.event_count, b.stated_by, "
            "b.git_branch FROM bridge_session_workspace b JOIN dim_workspace w USING (workspace_key) ORDER BY 1"
        ).fetchall()
        assert rows == [
            (0, h.CWD, "home", "proj", None, 1, "cwd", "main"),
            (1, worktree, "worktree", "feature-x", h.CWD, 2, "cwd", "main"),
            (2, "/private/tmp/claude-501/scratch", "temp", "scratch", None, 1, "cwd", "main"),
        ]
        assert conn.execute(
            "SELECT w.path FROM dim_session s JOIN dim_workspace w USING (workspace_key)").fetchone()[0] == h.CWD


class TestTheArchiveIsTheSource:
    """Deleting this lets the warehouse forget a session because Claude Code
    removed its transcript, which is why the lake is read and not the
    projects directory (docs/JSONL_CONTRACT.md claim 15)."""

    def test_a_transcript_removed_at_the_source_keeps_its_session_and_events(self, conn, projects):
        path = h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.agent_relpath("a1"), [h.prompt("u9", 1, "task", agent_id="a1")])
        _build(conn, projects)
        path.unlink()
        second = _build(conn, projects)
        assert (second.units_changed, second.units_missing, second.rows_soft_deleted) == (1, 0, 0)
        assert conn.execute(
            "SELECT session_kind, source_present, is_pruned, "
            "(SELECT count(*) FROM fact_event e WHERE e.session_key = s.session_key AND NOT e.is_deleted) "
            "FROM dim_session s ORDER BY 1").fetchall() == [("root", False, True, 6), ("subagent", True, False, 1)]
        # The agent's parent still resolves: the archive kept it.
        assert conn.execute("SELECT count(*) FROM etl.relationship_violations").fetchone()[0] == 0

    def test_a_line_that_is_not_utf8_is_counted_and_the_rest_is_read(self, conn, projects):
        path = h.write_transcript(projects, h.root_relpath(), h.simple_session())
        with path.open("ab") as f:
            f.write(b'{"type": "user", "broken": "\xff\xfe"}\n')
        _build(conn, projects)
        assert conn.execute("SELECT line_count, unparsed_line_count FROM dim_session").fetchone() == (10, 1)
        assert len(_events(conn, h.root_relpath())) == 6


class TestRepositoryObservation:
    """Deleting this lets what the lake saw of a directory's repository stop
    at the lake: a Claude Code session would be named for its directory even
    where the repository was read."""

    def test_an_observed_repository_names_the_project_without_antigravity(self, conn, projects):
        seen = git_observe.Observation(h.CWD, "https://git.example.com/team/Proj.git", "team/Proj", "observed-branch")
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go", cwd=h.CWD + "/src/pkg/")])
        _build(conn, projects, observe=lambda directory: seen)
        assert conn.execute(
            "SELECT w.path, b.stated_by, b.git_root_path, b.repo_slug, b.git_remote, b.git_branch "
            "FROM bridge_session_workspace b JOIN dim_workspace w USING (workspace_key)").fetchall() == [
            (h.CWD + "/src/pkg", "cwd_and_lake_observation", h.CWD, "team/Proj",
             "https://git.example.com/team/Proj.git", "main")]
        assert conn.execute(
            "SELECT project_name, project_source, project_root_path FROM semantic_session").fetchall() == [
            ("proj", "git_remote", h.CWD)]

    @pytest.mark.parametrize("remote, slug, kept", [
        ("https://s3cret@x@git.example.com/team/Proj.git", "team/Proj", ("https://git.example.com/team/Proj.git",
                                                                           "team/Proj")),
        ("dev:s3cret@git.example.com:team/Proj.git", "dev:s3cret@git.example.com:team/Proj", (None, None)),
    ])
    def test_a_credential_the_lake_kept_does_not_reach_the_warehouse(self, conn, projects, remote, slug, kept):
        """A lake run before the reader cut at the last @ stored what it
        left, and the lake carries a row forward once the directory is gone."""
        seen = git_observe.Observation(h.CWD, remote, slug, "main")
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go", cwd=h.CWD)])
        _build(conn, projects, observe=lambda directory: seen)
        assert conn.execute("SELECT git_remote, repo_slug FROM bridge_session_workspace").fetchall() == [kept]

    def test_no_observation_is_a_directory_and_nothing_more(self, conn, projects):
        h.write_transcript(projects, h.root_relpath(), [h.prompt("u1", 1, "go", cwd=h.CWD + "/src/pkg")])
        _build(conn, projects, observe=lambda directory: None)
        assert conn.execute(
            "SELECT stated_by, git_root_path, repo_slug FROM bridge_session_workspace").fetchall() == [
            ("cwd", None, None)]
        assert conn.execute("SELECT project_name, project_source FROM semantic_session").fetchall() == [
            ("pkg", "directory_name")]


class TestMemory:
    """Deleting this lets staging's memory grow with the number of JSON
    functions over a line again. Each holds a parse of its whole input
    vector, and with one per field (and a window over the whole entry row)
    one 95 MB transcript needed more than 2 GB and a 3.3 GB one more than
    100 GB (UAT, 2026-12-05). Calibrated with 4 threads on this fixture: the
    adapter before the fix needed between 3 and 4 GB, the fixed one less than
    600 MB."""

    def test_large_tool_results_stage_under_a_bounded_memory(self, conn, projects):
        lines = [h.prompt("u0", 0, "go")]
        for i in range(400):
            lines.append(h.assistant(f"a{i}", 1 + 2 * i, [h.tool_use(f"toolu_{i}", "Read", file_path="/x")],
                                     msg_id=f"m{i}"))
            lines.append(h.tool_result(f"r{i}", 2 + 2 * i, f"toolu_{i}", "x" * 100_000))
        h.write_transcript(projects, h.root_relpath(), lines)
        conn.execute("SET threads = 4")
        conn.execute("SET memory_limit = '1500MB'")
        result = _build(conn, projects)
        assert (result.units_loaded, result.units_failed) == (1, 0)
        assert conn.execute("SELECT count(*), sum(length(result_text)) FROM fact_tool_call").fetchone() == (
            400, 400 * 100_000)


class TestIncrementalOnRealFiles:
    """Deleting this lets a transcript that grew be skipped, or re-read with
    every row rewritten."""

    def test_an_appended_line_is_one_new_event(self, conn, projects):
        path = h.write_transcript(projects, h.root_relpath(), h.simple_session())
        h.write_transcript(projects, h.root_relpath(h.S2), [h.prompt("u1", 1, "other", session_id=h.S2)])
        first = _build(conn, projects)
        with path.open("a") as f:
            f.write(json.dumps(h.assistant("a5", 20, [h.text("More.")], msg_id="msg_3")) + "\n")
        second = _build(conn, projects)
        assert (second.units_changed, second.units_unchanged) == (1, 1)
        assert conn.execute(
            "SELECT count(*) FILTER (WHERE etl_build_id = ?), count(*) FILTER (WHERE etl_build_id = ?) FROM fact_event",
            [first.build_id, second.build_id]).fetchone() == (7, 1)
        third = _build(conn, projects)
        assert (third.units_loaded, third.rows_inserted, third.rows_updated) == (0, 0, 0)

    def test_a_half_written_last_line_arrives_when_it_is_whole(self, conn, projects):
        whole = json.dumps(h.assistant("a5", 20, [h.text("More.")], msg_id="msg_3"))
        path = h.write_transcript(projects, h.root_relpath(), [*h.simple_session(), whole[:40]])
        _build(conn, projects)
        assert conn.execute("SELECT unparsed_line_count FROM dim_session").fetchone()[0] == 1
        path.write_text(path.read_text()[: -len(whole[:40]) - 1] + whole + "\n")
        _build(conn, projects)
        assert conn.execute(
            "SELECT s.unparsed_line_count, count(*) FILTER (WHERE e.text = 'More.') FROM dim_session s "
            "JOIN fact_event e USING (session_key) GROUP BY 1").fetchone() == (0, 1)
