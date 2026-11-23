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
