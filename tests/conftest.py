# path-privacy: skip-file -- generic placeholder paths only
"""Pytest configuration and fixtures for claude-code-transcripts tests."""

import json
import tempfile
from pathlib import Path

import pytest
import webbrowser


@pytest.fixture(scope="session")
def isolated_claude_home(tmp_path_factory):
    """An empty stand-in for the developer's Claude home, shared by the run."""
    return tmp_path_factory.mktemp("claude-home")


@pytest.fixture(autouse=True)
def no_real_claude_home_in_global_sources(monkeypatch, isolated_claude_home):
    """No test reads the real `~/.claude` through a global source.

    The batch drivers call `run_global_sources` with no home, which falls
    back to `default_claude_home()`. Unpatched, every test that builds a
    warehouse through one imported the developer's real prompt history and
    auto memory into a temp warehouse: private data copied on every run, and
    most of the time those tests took. A test that needs a home passes
    `claude_home=`, or writes into `isolated_claude_home`.

    The corpus canaries are untouched: they read transcripts directly and
    never through this function.
    """
    from ccutils import paths
    from ccutils.etl import global_sources

    monkeypatch.setattr(
        global_sources, "default_claude_home", lambda: isolated_claude_home
    )
    # The same fallback for everything that is not v1: the Claude Code lake
    # source and the warehouse command read it from `ccutils.paths`.
    monkeypatch.setattr(paths, "default_claude_home", lambda: isolated_claude_home)


@pytest.fixture(autouse=True)
def mock_webbrowser_open(monkeypatch):
    """Automatically mock webbrowser.open to prevent browsers opening during tests."""
    opened_urls = []

    def mock_open(url):
        opened_urls.append(url)
        return True

    # Patch the stdlib webbrowser.open directly
    monkeypatch.setattr(webbrowser, "open", mock_open)
    return opened_urls


@pytest.fixture
def sample_session_file():
    """Create a sample JSONL session file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        # User message
        f.write(
            json.dumps(
                {
                    "type": "user",
                    "uuid": "user-001",
                    "parentUuid": None,
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:00.000Z",
                    "cwd": "/home/user/project",
                    "gitBranch": "main",
                    "version": "2.0.0",
                    "message": {
                        "role": "user",
                        "content": "Help me write a hello world program",
                    },
                }
            )
            + "\n"
        )
        # Assistant message with tool_use
        f.write(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "asst-001",
                    "parentUuid": "user-001",
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:05.000Z",
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-4-5-20251101",
                        "content": [
                            {"type": "text", "text": "I'll create that for you."},
                            {
                                "type": "tool_use",
                                "id": "tool-001",
                                "name": "Write",
                                "input": {
                                    "file_path": "/home/user/project/hello.py",
                                    "content": "print('Hello, World!')",
                                },
                            },
                        ],
                    },
                }
            )
            + "\n"
        )
        # User message with tool_result
        f.write(
            json.dumps(
                {
                    "type": "user",
                    "uuid": "user-002",
                    "parentUuid": "asst-001",
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:10.000Z",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tool-001",
                                "content": "File written successfully",
                            }
                        ],
                    },
                }
            )
            + "\n"
        )
        # Assistant message with Read tool
        f.write(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "asst-002",
                    "parentUuid": "user-002",
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:15.000Z",
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-4-5-20251101",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "The file was created. Let me verify it.",
                            },
                            {"type": "text", "text": "Let me verify the file."},
                            {
                                "type": "tool_use",
                                "id": "tool-002",
                                "name": "Read",
                                "input": {"file_path": "/home/user/project/hello.py"},
                            },
                        ],
                    },
                }
            )
            + "\n"
        )
        # User message with tool_result for Read
        f.write(
            json.dumps(
                {
                    "type": "user",
                    "uuid": "user-003",
                    "parentUuid": "asst-002",
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:20.000Z",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tool-002",
                                "content": "print('Hello, World!')",
                            }
                        ],
                    },
                }
            )
            + "\n"
        )
        # Final assistant message
        f.write(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "asst-003",
                    "parentUuid": "user-003",
                    "sessionId": "session-123",
                    "timestamp": "2025-01-15T10:00:25.000Z",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [
                            {
                                "type": "text",
                                "text": "Done! I've created hello.py with a hello world program.",
                            },
                        ],
                    },
                }
            )
            + "\n"
        )
        f.flush()
        yield Path(f.name)


@pytest.fixture
def output_dir():
    """Create a temporary output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_projects_dir(sample_session_file):
    """Create a mock projects directory structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        projects_dir = Path(tmpdir)

        # Create a project folder
        project_dir = projects_dir / "-home-user-project"
        project_dir.mkdir(parents=True)

        # Copy sample session to project
        session_file = project_dir / "session-123.jsonl"
        session_file.write_text(sample_session_file.read_text())

        yield projects_dir

