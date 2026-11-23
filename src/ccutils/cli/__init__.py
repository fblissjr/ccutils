"""CLI commands for ccutils (Claude Code utilities)."""

import click
from click_default_group import DefaultGroup

from .local import convert_cmd
from .import_cmd import import_cmd
from .open_cmd import open_cmd
from .lake_cmd import lake_cmd
from .warehouse_cmd import warehouse_cmd


@click.group(cls=DefaultGroup, default="convert", default_if_no_args=True)
@click.version_option(None, "-v", "--version", package_name="ccutils")
def cli():
    """Render Claude Code sessions, archive agent harnesses, build the warehouse.

    Converting is the default command: no arguments picks sessions
    interactively, PATHS converts the files you name, and --source walks
    everything under a directory. `lake` archives a harness's transcripts,
    and `warehouse build` builds one star schema from the lake.
    """
    pass


# One conversion command (the default) for the render formats, plus the ones
# that are not conversion: importing a Claude.ai export, `lake`, which
# archives a harness's native store into the Parquet lake, `warehouse`, which
# builds the star schema from that lake, and `open`, which launches a SQL UI
# on it.
#
# `local`, `all`, `convert`, `web` and `schema` were removed in 0.20.0 with
# no aliases, and `audit` and `guide` went with the v1 warehouse they checked
# and described. Each removed name is a tombstone below.
cli.add_command(convert_cmd, "convert")
cli.add_command(import_cmd, "import")
cli.add_command(open_cmd, "open")
cli.add_command(lake_cmd, "lake")
# `warehouse` builds warehouse 2.0 (experimental): both harnesses, every
# machine in the lake, incremental. docs/WAREHOUSE.md.
cli.add_command(warehouse_cmd, "warehouse")


# Tombstones for the removed names.
#
# Not aliases -- each one exits nonzero and says what to run instead. They
# exist because without them a DefaultGroup FORWARDS an unknown token to the
# default command, so `ccutils local --help` printed the conversion help and
# exited 0: a silent redirect, which is the one thing a hard break must not
# do. `ccutils local` on its own was no better, failing with "File not
# found: local" and leaving the user to guess why.
_REMOVED = {
    "local": ("0.20.0", "ccutils (no arguments picks sessions; PATHS converts them)"),
    "all": ("0.20.0", "ccutils --source"),
    "web": ("0.20.0", None),
    "schema": ("0.20.0", None),
    # They audited and described the v1 warehouse. The current one states
    # its own unresolved references: `SELECT * FROM etl.relationship_violations`.
    "audit": ("the v1 warehouse", "ccutils warehouse build, then query etl.relationship_violations"),
    "guide": ("the v1 warehouse", None),
}


def _tombstone(name, removed_with, replacement):
    @click.command(
        name,
        context_settings={"ignore_unknown_options": True,
                          "help_option_names": []},
    )
    @click.argument("ignored", nargs=-1, type=click.UNPROCESSED)
    def _cmd(ignored):
        when = f"in {removed_with}" if removed_with[0].isdigit() else f"with {removed_with}"
        if replacement:
            raise click.UsageError(f"`ccutils {name}` was removed {when}. Use: {replacement}")
        raise click.UsageError(f"`ccutils {name}` was removed {when} and has no replacement.")

    _cmd.hidden = True
    return _cmd


for _name, (_removed_with, _replacement) in _REMOVED.items():
    cli.add_command(_tombstone(_name, _removed_with, _replacement), _name)


def main():
    cli()


__all__ = [
    "cli",
    "main",
    "convert_cmd",
    "import_cmd",
    "open_cmd",
]
