"""Where the harnesses keep their data by default.

`default_claude_home` is the one place that reaches for the real Claude home
directory. It is a function, and not an expression at each call site, so the
test suite can replace it (`tests/conftest.py`): no test reads the
developer's real transcripts through a default.
"""

from __future__ import annotations

from pathlib import Path


def default_claude_home() -> Path:
    return Path.home() / ".claude"
