"""The shared vocabulary: event kinds, and each harness's tools by category.

Two harnesses name different tools for the same act (`Read` and `view_file`,
`Bash` and `run_command`), and the same kind of event differently (an
`assistant` entry and a `PLANNER_RESPONSE` step). The neutral names live
here, as data, so a loader never branches on a harness and a new tool is one
line. Each tool list was read off the corpus it describes
(docs/WAREHOUSE_V2.md, "What was measured"); a name that is not listed is
`other`, never NULL, so an unmapped tool is visible in a GROUP BY.

The native name always stays on the row beside the neutral one.
"""

from __future__ import annotations

# What a row of `fact_event` is. `tool_result` is only a result whose call the
# transcript does not hold; a paired result lives on its call's row.
EVENT_KINDS = (
    "user_message", "assistant_message", "thinking", "tool_call", "tool_result",
    "system", "checkpoint", "error", "attachment", "harness_event", "other",
)

TOOL_CATEGORIES = (
    "read", "search", "mutate", "execute", "web", "delegate", "plan", "interact", "mcp", "other",
)

CLAUDE_CODE = "claude_code"
ANTIGRAVITY = "antigravity"

# Lower-cased tool name -> category. A definitional grouping of what the tool
# does to the world, not a classifier.
_TOOLS: dict[str, dict[str, str]] = {
    CLAUDE_CODE: {
        "read": "read", "notebookread": "read",
        "grep": "search", "glob": "search", "toolsearch": "search", "lsp": "search",
        "edit": "mutate", "write": "mutate", "notebookedit": "mutate", "multiedit": "mutate",
        "bash": "execute", "bashoutput": "execute", "killshell": "execute", "monitor": "execute",
        "webfetch": "web", "websearch": "web", "web_search": "web", "web_fetch": "web",
        "agent": "delegate", "task": "delegate", "skill": "delegate", "workflow": "delegate",
        "sendmessage": "delegate", "listagents": "delegate", "subagenthandback": "delegate",
        "exitplanmode": "plan", "enterplanmode": "plan", "todowrite": "plan", "taskcreate": "plan",
        "taskupdate": "plan", "taskget": "plan", "tasklist": "plan", "taskoutput": "plan",
        "taskstop": "plan", "schedulewakeup": "plan",
        "askuserquestion": "interact", "senduserfile": "interact", "artifact": "interact",
        "structuredoutput": "interact", "artifactdata": "interact", "reportfindings": "interact",
        "readnotifications": "interact", "sendfeedback": "interact",
    },
    ANTIGRAVITY: {
        "read_file": "read", "view_file": "read",
        "grep_search": "search", "list_dir": "search", "find_by_name": "search",
        "edit_file": "mutate", "write_to_file": "mutate", "write_file": "mutate",
        "replace_file_content": "mutate", "multi_replace_file_content": "mutate",
        "run_command": "execute", "command_status": "execute", "schedule": "execute",
        "search_web": "web", "read_url_content": "web",
        "invoke_subagent": "delegate", "swarm": "delegate", "swarm_wait": "delegate",
        "manage_subagents": "delegate", "define_subagent": "delegate", "browser_subagent": "delegate",
        "send_message": "delegate", "post_message": "delegate", "read_board": "delegate",
        "manage_task": "plan", "exit_plan_mode": "plan", "enter_plan_mode": "plan",
        "ask_question": "interact", "ask_permission": "interact", "generate_image": "interact",
        "call_mcp_tool": "mcp",
    },
}

# How each harness names a tool an MCP server provides (a LIKE pattern on the
# lower-cased name, `\` as the escape).
_MCP_PATTERN = {CLAUDE_CODE: r"mcp\_\_%", ANTIGRAVITY: r"mcp\_%"}

# The tools whose call starts a subagent session.
SPAWN_TOOLS = {
    CLAUDE_CODE: ("agent", "task"),
    ANTIGRAVITY: ("invoke_subagent", "browser_subagent"),
}

HARNESSES = tuple(_TOOLS)


def tool_category_sql(harness: str, tool_name: str) -> str:
    """SQL expression: the category of `tool_name` in `harness` (both SQL expressions)."""
    arms = []
    for name, tools in _TOOLS.items():
        arms.append(
            f"WHEN {harness} = '{name}' AND lower({tool_name}) LIKE '{_MCP_PATTERN[name]}' ESCAPE '\\' THEN 'mcp'"
        )
        by_category: dict[str, list[str]] = {}
        for tool, category in tools.items():
            by_category.setdefault(category, []).append(tool)
        for category, members in by_category.items():
            listed = ", ".join(f"'{m}'" for m in sorted(members))
            arms.append(f"WHEN {harness} = '{name}' AND lower({tool_name}) IN ({listed}) THEN '{category}'")
    return "CASE " + " ".join(arms) + " ELSE 'other' END"


def is_spawn_tool_sql(harness: str, tool_name: str) -> str:
    """SQL predicate: a call of this tool starts a subagent session."""
    arms = " OR ".join(
        f"({harness} = '{name}' AND lower({tool_name}) IN ({', '.join(repr(t) for t in tools)}))"
        for name, tools in SPAWN_TOOLS.items()
    )
    return f"({arms})"


def tool_category(harness: str, tool_name: str) -> str:
    """Python form of `tool_category_sql`, held equal to it by a test."""
    lowered = tool_name.lower()
    if harness not in _TOOLS:
        return "other"
    prefix = _MCP_PATTERN[harness].replace("\\", "").rstrip("%")
    if lowered.startswith(prefix):
        return "mcp"
    return _TOOLS[harness].get(lowered, "other")
