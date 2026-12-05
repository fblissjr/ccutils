"""`ccutils warehouse build` -- the warehouse: both harnesses in one star schema.

EXPERIMENTAL and outside semver: the command and the schema may change
before they are declared stable. Design: docs/WAREHOUSE.md.

The warehouse is built from the lake and from nothing else. `ccutils lake
all` archives this machine's harnesses into it; `--archive` here does that
first. Both steps are incremental: the lake skips a unit whose source is
unchanged, and the build reads only units whose lake copy, extractor version
or thinking setting differs from what it last loaded, and says how many.

Exits 0 when every unit it had to read was loaded, 1 when any failed or the
file holds another schema, 2 on a usage error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from ..warehouse import build as wh_build
from ..warehouse import ddl, vocab
from ..warehouse.sources.antigravity import AntigravityAdapter
from ..warehouse.sources.claude_code import ClaudeCodeAdapter
from .lake_cmd import mirror
from .utils import default_lake_root, default_warehouse_output, require_reachable

_EXPERIMENTAL = "EXPERIMENTAL: the warehouse schema may change and is not covered by semver."


@click.group("warehouse")
def warehouse_cmd():
    """The warehouse: Claude Code and Antigravity in one star schema (experimental)."""


@warehouse_cmd.command("build")
@click.option(
    "-o", "--output", type=click.Path(file_okay=False, path_type=Path), default=None,
    help="Directory for warehouse.duckdb (default: ~/.ccutils/warehouse).",  # path-privacy: ignore
)
@click.option(
    "--lake", "lake_base", type=click.Path(file_okay=False, path_type=Path), default=None,
    help="Lake base to build from, every machine in it (default: ~/.ccutils/lake).",  # path-privacy: ignore
)
@click.option(
    "--harness", "harnesses", multiple=True, type=click.Choice(vocab.HARNESSES),
    help="Build only this harness (repeatable). The other's rows are left as they are.",
)
@click.option(
    "--no-thinking", is_flag=True,
    help="Store no thinking text. Units loaded with it are read again, so text already stored is removed.",
)
@click.option("--batch-mb", type=click.IntRange(min=1), default=wh_build.DEFAULT_BATCH_BYTES // (1024 * 1024),
              show_default=True, help="Megabytes of transcripts loaded per batch. Staging needs "
                   "several times this in memory; a larger transcript is a batch of its own.")
@click.option(
    "--archive", is_flag=True,
    help="First archive this machine's harnesses into the lake (what `ccutils lake all --decode` does), "
         "then build. Only what changed is archived, and only what was archived is read.",
)
@click.option("--machine", default=None, help="With --archive: this machine's name in the lake, needed once at most.")
@click.option(
    "--claude-home", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
    help="With --archive: Claude Code's home (default: ~/.claude).",  # path-privacy: ignore
)
@click.option(
    "--gemini-home", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
    help="With --archive: Antigravity's data root (default: ~/.gemini).",  # path-privacy: ignore
)
@click.option("--no-repo-read", is_flag=True,
              help="With --archive: do not read which repository a Claude Code working directory is in.")
def build_cmd(output, lake_base, harnesses, no_thinking, batch_mb, archive, machine, claude_home, gemini_home,
              no_repo_read):
    """Build or update the warehouse from what changed in the lake."""
    if not archive and (machine or claude_home or gemini_home or no_repo_read):
        raise click.UsageError(
            "--machine, --claude-home, --gemini-home and --no-repo-read say what to archive; they need --archive. "
            "Without it the warehouse is built from the lake as it is.")
    click.echo(_EXPERIMENTAL, err=True)
    output = output or default_warehouse_output()
    lake_base = lake_base or default_lake_root()
    wanted = set(harnesses) or set(vocab.HARNESSES)
    # Before the lake is touched: an archive pass that succeeded and a build
    # that then could not write would leave the two out of step for no reason.
    require_reachable(lake_base, "The lake base")
    require_reachable(output, "The warehouse directory")

    lake_failed = False
    if archive:
        if vocab.CLAUDE_CODE in wanted:
            lake_failed |= mirror("claude_code", lake_base, machine=machine, source_root=claude_home,
                                  repo_read=not no_repo_read)
        if vocab.ANTIGRAVITY in wanted:
            lake_failed |= mirror("antigravity", lake_base, machine=machine, source_root=gemini_home, decode=True)

    claude = ClaudeCodeAdapter(lake_base) if vocab.CLAUDE_CODE in wanted else None
    antigravity = AntigravityAdapter(lake_base) if vocab.ANTIGRAVITY in wanted else None
    adapters = [a for a in (claude, antigravity) if a is not None]

    def on_batch(event: wh_build.BatchEvent) -> None:
        if sys.stderr.isatty():
            click.echo(f"\r  {event.harness}: {event.units_done}/{event.units_total} units", err=True, nl=False)

    try:
        result = wh_build.build_warehouse(
            output, adapters, include_thinking=not no_thinking, max_batch_bytes=batch_mb * 1024 * 1024,
            on_batch=on_batch,
        )
    except ddl.WarehouseSchemaMismatch as e:
        raise click.ClickException(str(e)) from e
    if sys.stderr.isatty():
        click.echo("", err=True)

    # A harness with nothing in the lake is said, never left to look like "no sessions".
    if claude is not None and not claude.scanned():
        click.echo(f"No Claude Code lake under {lake_base}: run `ccutils lake claude_code`, or pass --archive.",
                   err=True)
    if antigravity is not None:
        for name, why in sorted(antigravity.skipped_machines.items()):
            click.echo(
                f"Antigravity on machine {name} was not read ({why}): run `ccutils lake antigravity --decode` "
                "there, or on its copy in this lake base.", err=True)
        if not antigravity.scanned() and not antigravity.skipped_machines:
            click.echo(f"No Antigravity lake under {lake_base}: run `ccutils lake antigravity --decode`, "
                       "or pass --archive.", err=True)
    click.echo(f"Warehouse: {output / wh_build.WAREHOUSE_FILE}")
    click.echo(
        f"Units: {result.units_discovered} discovered; {result.units_new} new, {result.units_changed} changed, "
        f"{result.units_reprocess} to re-read, {result.units_unchanged} unchanged, {result.units_missing} gone "
        f"from the lake")
    click.echo(f"Loaded: {result.units_loaded} units; {result.units_failed} failed")
    click.echo(
        f"Rows: {result.rows_inserted} inserted, {result.rows_updated} updated, "
        f"{result.rows_soft_deleted} soft-deleted")
    if result.batches_retried:
        click.echo(
            f"{result.batches_retried} batch(es) failed as a whole and were loaded one unit at a time; "
            "etl.build_step holds each error (status 'retried').", err=True)
    for unit, error in result.failures[:20]:
        click.echo(f"  failed: {unit.harness} {unit.unit_id}: {error.splitlines()[0][:300]}", err=True)
    if len(result.failures) > 20:
        click.echo(f"  ... and {len(result.failures) - 20} more (etl.source_unit lists every one)", err=True)
    if result.units_failed or lake_failed:
        sys.exit(1)
