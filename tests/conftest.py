# path-privacy: skip-file -- generic placeholder paths only
"""Pytest configuration and fixtures for claude-code-transcripts tests."""

import json
import os
import pwd
import tempfile
from pathlib import Path

import pytest
import webbrowser

# Every failure's message in full at the end of the run, which pytest's
# one-line summary drops for a long test id (failure_messages.py).
pytest_plugins = ["failure_messages"]

# The developer's home, from the password database: unlike `Path.home()` it
# does not follow `HOME`, which `no_real_home` points elsewhere for every
# test. Only the corpus canaries may read it.
REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)


@pytest.fixture(autouse=True)
def no_real_home(monkeypatch, tmp_path_factory):
    """No test writes under the developer's home through a default.

    The lake, the warehouse and the rendered archive all default under
    `Path.home() / ".ccutils"`. A test that ran `ccutils lake` without `-o`
    once wrote the real lake base and named the machine there
    (`test_test_isolation.py`). Each test gets its own empty home, so a
    default also cannot carry one test's state into the next.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(scope="session")
def isolated_claude_home(tmp_path_factory):
    """An empty stand-in for the developer's Claude home, shared by the run."""
    return tmp_path_factory.mktemp("claude-home")


@pytest.fixture(autouse=True)
def no_real_claude_home(monkeypatch, isolated_claude_home):
    """No test reads the real `~/.claude` through a default.

    `ccutils.paths.default_claude_home` is the one fallback, used by the
    Claude Code lake source when no root is named. Unpatched, a test that
    ran the lake with defaults would archive the developer's real
    transcripts into a temp lake. A test that needs a home passes one, or
    writes into `isolated_claude_home`.

    The corpus canaries are untouched: they read transcripts directly and
    never through this function.
    """
    from ccutils import paths

    monkeypatch.setattr(paths, "default_claude_home", lambda: isolated_claude_home)


@pytest.fixture(scope="session")
def isolated_gemini_home(tmp_path_factory):
    return tmp_path_factory.mktemp("isolated-gemini-home")


@pytest.fixture(autouse=True)
def no_real_gemini_home(monkeypatch, isolated_gemini_home):
    """No test reads the real `~/.gemini` through a default.

    The Antigravity lake source falls back to `stores.default_root()` when
    no root is named, and that directory holds OAuth tokens beside the
    transcripts. `ccutils lake all` and `warehouse build --archive` take no
    root for it, so without this a test of either would archive the
    developer's real conversations. The corpus canaries name their paths
    themselves and are untouched.
    """
    from ccutils.parsers.antigravity import stores

    monkeypatch.setattr(stores, "default_root", lambda: isolated_gemini_home)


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

