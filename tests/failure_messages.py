"""Repeat every failure's message in full at the end of a run.

pytest's short summary drops a failure's message when the test's id leaves no
room for it on the line, and piped output is 80 columns wide. A failure that
does not happen again on demand (a canary reading a store the app is writing)
then leaves nothing to diagnose it with. `tests/test_failure_messages.py`.
"""

from __future__ import annotations


def _message(report) -> str:
    crash = getattr(report.longrepr, "reprcrash", None)
    return crash.message if crash is not None else str(report.longrepr)


def pytest_terminal_summary(terminalreporter):
    reports = [r for key in ("failed", "error") for r in terminalreporter.stats.get(key, [])]
    if not reports:
        return
    terminalreporter.write_sep("=", "failure messages")
    for report in reports:
        terminalreporter.write_line(report.nodeid)
        for line in _message(report).splitlines() or [""]:
            terminalreporter.write_line(f"    {line}")
