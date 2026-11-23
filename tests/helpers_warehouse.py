# path-privacy: skip-file -- generic placeholder paths only
"""Fixtures for the warehouse 2.0 tests: Claude Code transcripts in the measured shape.

Every shape here was read off real transcripts on 2026-11-23
(docs/JSONL_CONTRACT.md claims 1, 2, 3, 6, 7, 11 and 14 to 18):

- an agent's file sits under `<project>/<parent-uuid>/subagents/` and every
  line carries the PARENT's `sessionId`
- one content block per assistant entry, several entries sharing `message.id`,
  each restating `usage`, the last one final
- a tool result is a user entry with one `tool_result` block and the payload
  beside it on the entry
- `promptId` on user entries, prompts and tool results alike
- state lines (`ai-title`, `custom-title`, `last-prompt`) state no timestamp
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT = "-Users-dev-workspace-proj"
CWD = "/Users/dev/workspace/proj"
S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"


def _ts(second: int) -> str:
    return f"2026-05-06T07:{second // 60:02d}:{second % 60:02d}.000Z"


def _envelope(kind: str, uuid: str, second: int, session_id: str, *, cwd: str = CWD, agent_id: str | None = None,
              **extra) -> dict:
    entry = {
        "type": kind, "uuid": uuid, "parentUuid": None, "timestamp": _ts(second), "sessionId": session_id,
        "cwd": cwd, "gitBranch": "main", "version": "2.1.300", "entrypoint": "cli", "isSidechain": agent_id is not None,
        "userType": "external",
    }
    if agent_id is not None:
        entry["agentId"] = agent_id
    entry.update(extra)
    return entry


def prompt(uuid: str, second: int, text, *, session_id: str = S1, prompt_id: str | None = "p1", **extra) -> dict:
    entry = _envelope("user", uuid, second, session_id, message={"role": "user", "content": text}, **extra)
    if prompt_id is not None:
        entry["promptId"] = prompt_id
    return entry


def assistant(uuid: str, second: int, blocks: list[dict], *, msg_id: str = "msg_1", session_id: str = S1,
              output_tokens: int = 10, model: str = "claude-opus-5", **extra) -> dict:
    usage = {"input_tokens": 3, "output_tokens": output_tokens, "cache_read_input_tokens": 100,
             "cache_creation_input_tokens": 20}
    message = {"id": msg_id, "role": "assistant", "model": model, "content": blocks, "usage": usage}
    return _envelope("assistant", uuid, second, session_id, message=message, requestId="req_" + msg_id, **extra)


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def thinking(value: str = "") -> dict:
    return {"type": "thinking", "thinking": value, "signature": "sig"}


def tool_use(call_id: str, name: str, **tool_input) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}


def tool_result(uuid: str, second: int, call_id: str, content, *, session_id: str = S1, is_error=None,
                payload=None, prompt_id: str | None = "p1", extra_blocks: list[dict] | None = None, **extra) -> dict:
    block = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    if is_error is not None:
        block["is_error"] = is_error
    entry = _envelope("user", uuid, second, session_id,
                      message={"role": "user", "content": [block, *(extra_blocks or [])]}, **extra)
    if payload is not None:
        entry["toolUseResult"] = payload
    if prompt_id is not None:
        entry["promptId"] = prompt_id
    return entry


def system(uuid: str, second: int, subtype: str, *, session_id: str = S1, **extra) -> dict:
    return _envelope("system", uuid, second, session_id, subtype=subtype, **extra)


def state(kind: str, session_id: str = S1, **fields) -> dict:
    """A line that states no timestamp: it restates session state, and is not an event."""
    return {"type": kind, "sessionId": session_id, **fields}


def write_transcript(projects: Path, relpath: str, lines: list, *, sidecar: dict | None = None) -> Path:
    """Write `<projects>/<relpath>.jsonl`. A str in `lines` is written as it
    is, so a test can plant a line that is not JSON."""
    path = projects / f"{relpath}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    if sidecar is not None:
        path.with_name(path.stem + ".meta.json").write_text(json.dumps(sidecar))
    return path


def root_relpath(session_id: str = S1, project: str = PROJECT) -> str:
    return f"{project}/{session_id}"


def agent_relpath(agent_id: str, session_id: str = S1, project: str = PROJECT, below: str = "") -> str:
    return f"{project}/{session_id}/subagents/{below}agent-{agent_id}"


def simple_session() -> list[dict]:
    """One prompt, one response of three entries (thinking, text, a tool call), its result, a closing text."""
    return [
        state("ai-title", aiTitle="Fix the parser"),
        prompt("u1", 1, "fix the parser"),
        assistant("a1", 2, [thinking("let me look")], msg_id="msg_1", output_tokens=1),
        assistant("a2", 3, [text("I will read it.")], msg_id="msg_1", output_tokens=1),
        assistant("a3", 4, [tool_use("toolu_1", "Read", file_path=CWD + "/parser.py")], msg_id="msg_1",
                  output_tokens=42),
        tool_result("u2", 5, "toolu_1", "def parse(): ...", payload={"numLines": 1}),
        assistant("a4", 6, [text("Done.")], msg_id="msg_2", output_tokens=7),
        system("s1", 7, "turn_duration", durationMs=6000),
        state("last-prompt", lastPrompt="fix the parser"),
    ]


# ---------------------------------------------------------------------------
# Antigravity: a CLI store in the measured shape, mirrored into a lake and
# decoded (docs/ANTIGRAVITY_CONTRACT.md claims 17, 18 and 20).
# ---------------------------------------------------------------------------

AGY_STORE = "antigravity-cli"
AGY_ROOT = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
AGY_CHILD = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
AGY_INDEX_ONLY = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
AGY_CALL = ("call_1", "run_command", '{"CommandLine": "ls", "Cwd": "/Users/dev/workspace/proj"}')
AGY_REMOTE = "https://dev:s3cret@git.example.com/team/Proj.git"


def _agy():
    import helpers_antigravity as a

    return a


def agy_root_rows(t: int) -> list[tuple]:
    a = _agy()
    return [
        a.cli_step_row(0, a.USER_INPUT, t, owner=AGY_ROOT, source=4, text="list the files"),
        a.cli_step_row(1, a.PLANNER_RESPONSE, t + 1, owner=AGY_ROOT, text="Listing.", thinking="ls first",
                       calls=(AGY_CALL,), usage={2: 100, 3: 20, 5: 5000, 9: 7}, generation=0, model_enum=1417),
        a.cli_step_row(2, a.GENERIC, t + 2, owner=AGY_ROOT, tool=AGY_CALL, output="a.py\n"),
        a.cli_step_row(3, a.PLANNER_RESPONSE, t + 3, owner=AGY_ROOT, text="One file.", usage={2: 130, 3: 4},
                       generation=1, model_enum=1417, execution_id="exec-2"),
    ]


def agy_child_rows(t: int) -> list[tuple]:
    """A child that opens with two steps replayed from its parent."""
    a = _agy()
    return [
        a.cli_step_row(0, a.USER_INPUT, t, owner=AGY_ROOT, source=4, text="list the files"),
        a.cli_step_row(1, a.PLANNER_RESPONSE, t + 1, owner=AGY_ROOT, text="Listing.", thinking="ls first",
                       calls=(AGY_CALL,), usage={2: 100, 3: 20, 5: 5000, 9: 7}, generation=0, model_enum=1417),
        a.cli_step_row(2, a.SYSTEM_MESSAGE, t + 10, owner=AGY_CHILD, source=5, text="You are a worker.",
                       execution_id="exec-child"),
        a.cli_step_row(3, a.PLANNER_RESPONSE, t + 11, owner=AGY_CHILD, thinking="worker plan",
                       usage={2: 50, 3: 5}, generation=0, execution_id="exec-child"),
    ]


def agy_insert(db: Path, rows: list[tuple]) -> None:
    import sqlite3

    a = _agy()
    conn = sqlite3.connect(db)
    conn.executemany(
        f"INSERT INTO steps ({', '.join(a._STEP_COLUMNS)}) VALUES ({', '.join('?' for _ in a._STEP_COLUMNS)})", rows)
    conn.commit()
    conn.close()


def agy_workspaces(db: Path, *entries: tuple[str, str | None, str | None, str | None, str | None]) -> None:
    """State workspaces in a conversation's metadata blob: (uri, git root uri, owner/repo, remote, branch)."""
    import sqlite3

    a = _agy()
    blob = b""
    for uri, git_root, slug, remote, branch in entries:
        parts = [a.f_str(1, uri)]
        if git_root:
            parts.append(a.f_str(2, git_root))
        if slug or remote:
            parts.append(a.f_msg(3, *([a.f_str(1, slug)] if slug else []), *([a.f_str(2, remote)] if remote else [])))
        if branch:
            parts.append(a.f_str(4, branch))
        blob += a.f_msg(1, *parts)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE trajectory_metadata_blob SET data = ?", (blob,))
    conn.commit()
    conn.close()


def make_agy_home(root: Path) -> Path:
    """A data root with one CLI store: a root conversation, its child, and a
    third conversation the index lists and the disk no longer holds."""
    a = _agy()
    store = root / AGY_STORE
    t = a.BASE_TS
    for conv, rows in ((AGY_ROOT, agy_root_rows(t)), (AGY_CHILD, agy_child_rows(t))):
        db = store / "conversations" / f"{conv}.db"
        a.write_conversation_db(db, conv, [])
        agy_insert(db, rows)
    agy_workspaces(store / "conversations" / f"{AGY_ROOT}.db",
                   ("file://" + CWD, "file://" + CWD, "team/Proj", AGY_REMOTE, "main"),
                   ("file://" + CWD + "/docs", None, None, None, None))
    logs = store / "brain" / AGY_ROOT / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    (logs / "transcript_full.jsonl").write_text("\n".join([
        a.cli_transcript_line(0, "USER_INPUT", t, content="<USER_REQUEST>\nlist the files\n</USER_REQUEST>",
                              source="USER_EXPLICIT"),
        a.cli_transcript_line(1, "PLANNER_RESPONSE", t + 1, content="Listing.", thinking="ls first"),
        a.cli_transcript_line(2, "GENERIC", t + 2, content="Output:\na.py\n"),
        a.cli_transcript_line(3, "PLANNER_RESPONSE", t + 3, content="One file."),
    ]) + "\n")
    a.write_summaries_db(store / "conversation_summaries.db", [
        {"conversation_id": AGY_ROOT, "step_count": 4, "title": "List files", "app_data_dir": AGY_STORE,
         "workspace_uris": json.dumps(["file://" + CWD])},
        {"conversation_id": AGY_CHILD, "step_count": 4, "parent_conversation_id": AGY_ROOT, "nesting_depth": 1,
         "agent_name": "worker", "app_data_dir": AGY_STORE, "workspace_uris": json.dumps(["file://" + CWD])},
        {"conversation_id": AGY_INDEX_ONLY, "step_count": 9, "title": "Pruned long ago", "app_data_dir": AGY_STORE,
         "workspace_uris": "[]"},
    ])
    return root


def mirror_and_decode(home: Path, lake_base: Path, machine: str = "box-a", *, include_thinking: bool = True) -> Path:
    """Run the lake and the decode for `machine`; returns the lake base."""
    from ccutils.parsers.antigravity import AntigravitySource, shaped
    from ccutils.parsers.lake import write_lake

    machine_root = lake_base / f"machine={machine}"
    result = write_lake(AntigravitySource(app_bundle=None), lake_root=machine_root, root=home)
    assert not result.has_errors, result.counts()
    shaped.shape_lake(machine_root, include_thinking=include_thinking)
    return lake_base


# ---------------------------------------------------------------------------
# Claude Code through its lake: the warehouse reads the archive, never the
# projects directory, so every warehouse test mirrors first.
# ---------------------------------------------------------------------------


def mirror_claude(home: Path, lake_base: Path, machine: str = "box-a", *, observe=None) -> Path:
    """Run the Claude Code lake for `machine`; returns the lake base. `observe`
    is the repository reader; None (the default here) looks at no directory,
    so no test reads the developer's own repositories."""
    from ccutils.parsers.claude_code import ClaudeCodeSource
    from ccutils.parsers.lake import write_lake

    result = write_lake(ClaudeCodeSource(observe=observe), lake_root=lake_base / f"machine={machine}", root=home)
    assert not result.has_errors, result.counts()
    return lake_base


def claude_adapter(projects: Path, machine: str = "box-a", *, observe=None):
    """Mirror `<home>/projects` into a lake beside it and return the adapter over that lake."""
    from ccutils.warehouse.sources.claude_code import ClaudeCodeAdapter

    assert projects.name == "projects", "the lake source reads <home>/projects"
    return ClaudeCodeAdapter(mirror_claude(projects.parent, projects.parent / "claude-lake", machine, observe=observe))
