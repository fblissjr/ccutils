"""Export format handlers.

This package provides functions for exporting session data to various formats
as HTML archives and Markdown. The warehouse is not an export format: it is
built from the lake by `ccutils warehouse build` (`ccutils.warehouse`).
"""

from .html import (
    CSS,
    JS,
    COMMIT_PATTERN,
    GITHUB_REPO_PATTERN,
    LONG_TEXT_THRESHOLD,
    _macros,  # Template macros for CLI functions
    detect_github_repo,
    detect_github_repo_from_cwd,
    format_json,
    generate_batch_html,
    generate_html,
    generate_multi_session_index,
    get_github_repo,
    get_template,
    is_json_like,
    is_tool_result_message,
    make_msg_id,
    render_assistant_message,
    render_bash_tool,
    render_content_block,
    render_edit_tool,
    render_markdown_text,
    render_message,
    render_todo_write,
    render_user_message_content,
    render_write_tool,
    set_github_repo,
)
from .markdown import (
    generate_batch_markdown,
    generate_markdown,
)

__all__ = [
    # DuckDB archive
    # HTML generation
    "CSS",
    "JS",
    "COMMIT_PATTERN",
    "GITHUB_REPO_PATTERN",
    "LONG_TEXT_THRESHOLD",
    "detect_github_repo",
    "detect_github_repo_from_cwd",
    "format_json",
    "generate_batch_html",
    "generate_html",
    "generate_multi_session_index",
    "get_github_repo",
    "get_template",
    "is_json_like",
    "is_tool_result_message",
    "make_msg_id",
    "render_assistant_message",
    "render_bash_tool",
    "render_content_block",
    "render_edit_tool",
    "render_markdown_text",
    "render_message",
    "render_todo_write",
    "render_user_message_content",
    "render_write_tool",
    "set_github_repo",
    # Markdown generation
    "generate_batch_markdown",
    "generate_markdown",
]
