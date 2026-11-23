# path-privacy: skip-file -- generic placeholder paths only
"""The 0.20.0 command surface.

One command does the conversion work. `ccutils` with no positional and no
`--source` opens the picker; with paths it converts those; with `--source`
it walks everything under it. `import` and `open` remain as subcommands.

`local`, `all`, `convert`, `web` and `schema` are gone, with no aliases --
decided 2026-08-05, and 0.20.0 is the last release where breaking the CLI
is free. `web` and `schema` are deleted outright rather than renamed: one
depended on an undocumented Claude API plus a keychain token, the other was
a generic JSON introspector, and neither had a path to the warehouse.

These tests assert the surface. Behaviour of each mode is covered by
test_convert_cmd.py and test_all.py.
"""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from ccutils.cli import cli


def _session(dir_path, name="sess-a"):
    dir_path.mkdir(parents=True, exist_ok=True)
    f = dir_path / f"{name}.jsonl"
    f.write_text(
        json.dumps({
            "type": "user", "uuid": "u1", "sessionId": name,
            "timestamp": "2026-01-15T10:00:00.000Z", "cwd": "/home/user/demo",
            "message": {"role": "user", "content": "hello there"},
        }) + "\n"
    )
    return f


class TestRemovedCommands:
    """A hard break means the old names fail, not silently redirect."""

    # `convert` is not in this list: the merged command is NAMED convert, so
    # it is no longer a redundant alias of `local` -- it is the one
    # conversion command. What the restructure removes is the duplicate, and
    # the local/all split that let the two paths drift apart.
    REMOVED = ("local", "all", "web", "schema")
    # Went with the v1 warehouse they audited and described.
    REMOVED_WITH_V1 = ("audit", "guide")

    def test_removed_names_fail_loudly(self):
        """A removed command must not silently redirect.

        `--help` is the case that matters: a DefaultGroup forwards an
        unknown token to the default command, so `ccutils local --help`
        printed the conversion help and exited 0. That reads as "local still
        works" to anyone checking.
        """
        runner = CliRunner()
        for name in self.REMOVED:
            result = runner.invoke(cli, [name, "--help"])
            assert result.exit_code != 0, f"`ccutils {name} --help` still works"
            assert "removed in 0.20.0" in result.output, name
        for name in self.REMOVED_WITH_V1:
            for argv in ([name], [name, "--help"], [name, "-o", "somewhere"]):
                result = runner.invoke(cli, argv)
                assert result.exit_code == 2, f"`ccutils {' '.join(argv)}` still works"
                assert "removed with the v1 warehouse" in result.output, argv

    def test_removed_names_say_what_to_use_instead(self):
        runner = CliRunner()
        assert "ccutils --source" in runner.invoke(cli, ["all"]).output
        assert "no arguments" in runner.invoke(cli, ["local"]).output
        # web and schema were deleted, not renamed -- say so rather than
        # pointing at something that does not do the same job.
        assert "no replacement" in runner.invoke(cli, ["web"]).output
        assert "no replacement" in runner.invoke(cli, ["schema"]).output
        assert "etl.relationship_violations" in runner.invoke(cli, ["audit"]).output
        assert "no replacement" in runner.invoke(cli, ["guide"]).output

    def test_help_lists_only_the_surviving_subcommands(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])

        assert result.exit_code == 0
        commands = result.output.split("Commands:")[-1]
        for kept in ("convert", "import", "open", "lake", "warehouse"):
            assert kept in commands
        for gone in (*self.REMOVED, *self.REMOVED_WITH_V1):
            assert f"  {gone}" not in commands, f"{gone} still advertised"


class TestRemovedWarehouseFormats:
    """`--format duckdb`, `json` and `both` built the v1 warehouse. Deleting
    this lets one of them be accepted again and write nothing, or fail with
    a bare "invalid choice" that does not say where the warehouse went."""

    @pytest.mark.parametrize("fmt", ["duckdb", "json", "both"])
    def test_a_removed_format_exits_2_and_points_at_the_warehouse_command(self, tmp_path, fmt):
        f = _session(tmp_path / "proj")
        for argv in ([str(f), "--format", fmt, "-o", str(tmp_path / "o")],
                     ["--source", str(tmp_path), "--format", fmt, "-o", str(tmp_path / "o2")]):
            result = CliRunner().invoke(cli, argv)
            assert result.exit_code == 2, result.output
            assert "ccutils warehouse build" in result.output and "removed with the v1 warehouse" in result.output
        assert not (tmp_path / "o").exists() and not (tmp_path / "o2").exists(), "a removed format must not write"

    def test_an_unknown_format_is_still_an_error(self, tmp_path):
        f = _session(tmp_path / "proj")
        result = CliRunner().invoke(cli, [str(f), "--format", "docx", "-o", str(tmp_path / "o")])
        assert result.exit_code == 2 and "html, markdown" in result.output

    def test_the_render_formats_still_work(self, tmp_path):
        f = _session(tmp_path / "proj")
        result = CliRunner().invoke(cli, [str(f), "--format", "markdown", "-o", str(tmp_path / "md")])
        assert result.exit_code == 0, result.output
        assert list((tmp_path / "md").rglob("*.md"))


class TestRemovedEmbed:
    """`--embed` and the ColBERT pipeline behind it are gone, and so is the
    warehouse it wrote into. Guard against the flag coming back half-wired:
    accepted, and doing nothing."""

    def test_the_flag_is_not_an_option(self, tmp_path):
        f = _session(tmp_path / "proj")
        for argv in (
            [str(f), "--embed", "-o", str(tmp_path / "o")],
            ["--source", str(tmp_path), "--embed", "-o", str(tmp_path / "o2")],
        ):
            result = CliRunner().invoke(cli, argv)
            assert result.exit_code == 2, result.output
            assert "No such option" in result.output and "--embed" in result.output
        assert not (tmp_path / "o").exists(), "a rejected flag must not write"


class TestModeDispatch:
    """Which mode runs is decided by the positional and --source."""


    def test_source_walks_everything_under_it(self, tmp_path):
        _session(tmp_path / "projects" / "-home-user-projects-demo", "s1")
        _session(tmp_path / "projects" / "-home-user-projects-other", "s2")
        out = tmp_path / "out"
        result = CliRunner().invoke(
            cli, ["--source", str(tmp_path / "projects"), "-o", str(out)]
        )

        assert result.exit_code == 0, result.output
        written = {f.name for f in out.rglob("*.html")}
        assert "s1.html" in written and "s2.html" in written

    def test_paths_and_source_together_are_a_usage_error(self, tmp_path):
        f = _session(tmp_path / "proj")
        result = CliRunner().invoke(
            cli, [str(f), "--source", str(tmp_path), "-o", str(tmp_path / "o")]
        )

        assert result.exit_code != 0
        assert "--source" in result.output


class TestOpenCommand:
    """`ccutils open` launches a SQL UI; it never builds anything."""

    def test_open_exists_and_documents_itself(self):
        """Asserted on the usage line, not on the word "duckdb".

        A DefaultGroup forwards an unknown token to the default command, so
        `ccutils open --help` printed the CONVERSION help -- which mentions
        duckdb among its formats -- and a laxer assertion here passed while
        the command did not exist.
        """
        result = CliRunner().invoke(cli, ["open", "--help"])

        assert result.exit_code == 0
        assert "Usage: cli open" in result.output

    def test_open_reports_a_missing_warehouse_clearly(self, tmp_path):
        """Asserted on the warehouse wording specifically.

        "not found" alone was satisfied by the default command's
        "File not found: open" when `open` was being parsed as a path.
        """
        result = CliRunner().invoke(
            cli, ["open", "-o", str(tmp_path / "nothing-here")]
        )

        assert result.exit_code != 0
        combined = (result.output + str(result.exception or "")).lower()
        assert "warehouse" in combined

    def test_open_points_at_the_command_that_builds_one(self, tmp_path):
        result = CliRunner().invoke(cli, ["open", "-o", str(tmp_path / "nothing-here")])
        assert "ccutils warehouse build" in (result.output + str(result.exception or ""))

    def test_open_does_not_build_anything(self, tmp_path):
        """It launches a UI; the README's no-SQL-UI boundary holds."""
        target = tmp_path / "nothing-here"
        CliRunner().invoke(cli, ["open", "-o", str(target)])

        assert not target.exists()


class TestModeOnlyFlagsFailLoudly:
    """A flag that does nothing in the chosen mode must say so.

    These were
    missed: `ccutils session.jsonl --dry-run -q -j 4` wrote files and
    printed output -- a dry run that creates things and a quiet run that
    talks. `--dry-run` is the worst of them, because being ignored produces
    writes rather than a no-op.
    """

    def test_dry_run_rejected_without_source(self, tmp_path):
        f = _session(tmp_path / "proj")
        result = CliRunner().invoke(
            cli, [str(f), "--dry-run", "-o", str(tmp_path / "o")]
        )

        assert result.exit_code != 0
        assert "--dry-run" in result.output
        assert not (tmp_path / "o").exists(), "a rejected dry run wrote files"

    def test_batch_flags_rejected_without_source(self, tmp_path):
        f = _session(tmp_path / "proj")
        for flag in (["--no-search-index"], ["--quiet"]):
            result = CliRunner().invoke(
                cli, [str(f), *flag, "-o", str(tmp_path / "o")]
            )
            assert result.exit_code != 0, f"{flag} accepted outside --source"

    def test_picker_flags_rejected_with_paths(self, tmp_path):
        f = _session(tmp_path / "proj")
        result = CliRunner().invoke(
            cli, [str(f), "--flat", "-o", str(tmp_path / "o")]
        )

        assert result.exit_code != 0
        assert "--flat" in result.output

