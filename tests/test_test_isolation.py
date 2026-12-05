"""No test writes under, or reads through a default from, the developer's home.

Found 2026-12-05: `test_cli_lake.py` ran `ccutils lake claude_code` with no
`-o`, and the run wrote `~/.ccutils/lake/_this_machine` naming the machine
`m1` in the developer's real lake base. The next real `ccutils lake all`
would have archived under `machine=m1`. A README recipe test passed only
because a real lake happened to exist at the default path.

`conftest.py::no_real_home` points `HOME` at a fresh directory for every
test; the corpus canaries read `conftest.REAL_HOME`, which comes from the
password database and not from `HOME`. Delete this and a default path can
reach the real home again without anything going red.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REAL_HOME
from ccutils.cli import utils


@pytest.mark.parametrize("default", [
    utils.default_lake_root, utils.default_warehouse_output, utils.default_archive_output,
])
def test_home_anchored_defaults_resolve_outside_the_real_home(default):
    assert not default().is_relative_to(REAL_HOME), default()


def test_path_home_is_not_the_real_home():
    assert Path.home() != REAL_HOME
    assert not Path.home().is_relative_to(REAL_HOME)


def test_the_corpus_canaries_still_read_the_real_home():
    """Non-vacuity in the other direction: isolating HOME must not empty the canaries."""
    import test_jsonl_contract

    assert test_jsonl_contract.CLAUDE_PROJECTS == REAL_HOME / ".claude" / "projects"
