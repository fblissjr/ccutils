"""A failed run states why each test failed, whatever the width of its terminal.

pytest's short summary appends a failure's message only when it fits beside
the test's id on one line, and drops it otherwise. Piped output is 80 columns,
and `tests/test_antigravity_contract.py::TestStepFieldReadings::test_corpus_holds`
alone is longer, so two contract canaries failed on 2026-12-05 with no message
left in the output that was kept, and the cause went unrecorded
(`docs/ROADMAP.md`). `failure_messages.py` repeats every failure's message in
full after the summary.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

LONG_NAME = "test_" + "a_name_longer_than_any_terminal_line_" * 3


class TestFailureMessages:
    """Deleting this lets a failure whose id fills the line report nothing."""

    @pytest.fixture(autouse=True)
    def importable(self, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))

    def _run(self, pytester, *args):
        pytester.makepyfile(**{"test_long": f"""
def {LONG_NAME}():
    raise RuntimeError("database disk image is malformed")

def test_passes():
    pass
"""})
        return pytester.runpytest_subprocess("-p", "failure_messages", "-q", "-p", "no:cacheprovider", *args)

    def test_pytest_alone_drops_the_message(self, pytester):
        """The control: without the plugin the message is not in the output."""
        pytester.makepyfile(**{"test_long": f"""
def {LONG_NAME}():
    raise RuntimeError("database disk image is malformed")
"""})
        result = pytester.runpytest_subprocess("-q", "--tb=no", "-p", "no:cacheprovider")
        assert result.ret == 1
        assert "database disk image is malformed" not in result.stdout.str()

    def test_a_long_id_keeps_its_message(self, pytester):
        result = self._run(pytester, "--tb=no")
        assert result.ret == 1
        out = result.stdout.lines
        at = out.index(f"test_long.py::{LONG_NAME}")
        assert "RuntimeError: database disk image is malformed" in out[at + 1]

    def test_a_passing_run_prints_nothing_more(self, pytester):
        pytester.makepyfile(test_ok="def test_ok():\n    pass\n")
        result = pytester.runpytest_subprocess("-p", "failure_messages", "-q", "-p", "no:cacheprovider",
                                               "test_ok.py")
        assert result.ret == 0
        assert "failure messages" not in result.stdout.str()
