"""`ccutils lake antigravity`: assert what the command does, not only its exit code.

An exit-code-only test of a CLI flag once stayed green while the flag did
nothing; every test here checks files on disk or the manifest as well.
"""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from ccutils.cli import cli
from ccutils.parsers.lake import _exclusive_lock, read_manifest

from helpers_antigravity import CONV_A, CONV_B, Step, make_gemini_home, unlock, write_conversation_db


@pytest.fixture
def home(tmp_path):
    h = make_gemini_home(tmp_path / "gemini")
    yield h
    h.close()
    unlock(h)


def invoke(*args):
    return CliRunner().invoke(cli, ["lake", *args, "--machine", "m1"])


def test_writes_the_lake_under_output(home, tmp_path):
    out = tmp_path / "out"
    result = invoke("antigravity", "-o", str(out), "--source", str(home.root))
    assert result.exit_code == 0, result.output
    steps = out / "machine=m1" / "antigravity" / "antigravity" / "conversations" / CONV_A / "steps.parquet"
    assert pq.read_table(steps).num_rows == 3
    units = {(r["store"], r["unit_id"]): r["status"] for r in read_manifest(out / "machine=m1" / "antigravity")}
    assert units[("antigravity", CONV_A)] == "written"
    assert "antigravity-cli" in result.output
    assert "weird-store" in result.output  # skipped stores are reported, not silent


def test_second_run_reports_unchanged(home, tmp_path):
    out = tmp_path / "out"
    invoke("antigravity", "-o", str(out), "--source", str(home.root))
    result = invoke("antigravity", "-o", str(out), "--source", str(home.root))
    assert result.exit_code == 0
    assert "written 0" in result.output
    assert {r["status"] for r in read_manifest(out / "machine=m1" / "antigravity")} == {"unchanged"}


def test_default_root_is_home_anchored_never_cwd(home, tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(cwd)
    result = invoke("antigravity", "--source", str(home.root))
    assert result.exit_code == 0, result.output
    assert (fake_home / ".ccutils" / "lake" / "machine=m1" / "antigravity" / "_manifest.parquet").exists()
    assert list(cwd.iterdir()) == []


def test_store_filter(home, tmp_path):
    out = tmp_path / "out"
    result = invoke("antigravity", "-o", str(out), "--source", str(home.root), "--store", "antigravity-cli")
    assert result.exit_code == 0, result.output
    assert {r["store"] for r in read_manifest(out / "machine=m1" / "antigravity")} == {"antigravity-cli", "_global"}


def test_unit_error_exits_1_and_names_the_unit(home, tmp_path):
    db = home.store() / "conversations" / f"{CONV_B}.db"
    db.unlink()
    write_conversation_db(db, CONV_B, [Step(0, 14)], drop_steps_column="render_info")
    result = invoke("antigravity", "-o", str(tmp_path / "out"), "--source", str(home.root))
    assert result.exit_code == 1
    assert CONV_B in result.output and "render_info" in result.output


def test_unknown_store_exits_2_before_touching_anything(home, tmp_path):
    out = tmp_path / "out"
    result = invoke("antigravity", "-o", str(out), "--source", str(home.root), "--store", "antigravity-backup")
    assert result.exit_code == 2
    assert "not an Antigravity store" in result.output
    assert not out.exists()


def test_unknown_harness_exits_2(tmp_path):
    # It once named `claude_code`, which became a harness: the test then ran a
    # real lake through the default output and stayed red only by luck.
    out = tmp_path / "out"
    result = invoke("codex", "-o", str(out))
    assert result.exit_code == 2
    assert "'codex' is not one of" in result.output
    assert not out.exists()


def test_held_lock_exits_1(home, tmp_path):
    out = tmp_path / "out"
    (out / "machine=m1" / "antigravity").mkdir(parents=True)
    with _exclusive_lock(out / "machine=m1" / "antigravity" / ".lock"):
        result = invoke("antigravity", "-o", str(out), "--source", str(home.root))
    assert result.exit_code == 1
    assert "another lake run" in result.output


def test_help_says_experimental():
    result = invoke("--help")
    assert result.exit_code == 0
    assert "EXPERIMENTAL" in result.output


def test_carried_and_superseded_units_are_reported(home, tmp_path):
    # What the archive kept that the app dropped must be visible in the
    # output, not only in the manifest.
    out = tmp_path / "out"
    invoke("antigravity", "-o", str(out), "--source", str(home.root))
    (home.store() / "brain" / CONV_A / "task.md").unlink()
    (home.store() / "conversations" / f"{CONV_B}.db").unlink()
    result = invoke("antigravity", "-o", str(out), "--source", str(home.root))
    assert result.exit_code == 0, result.output
    assert "Carried forward" in result.output and "files 1" in result.output
    assert "source gone, kept in the archive: 1" in result.output
    assert "Schema drift" not in result.output
