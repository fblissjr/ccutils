"""`ccutils warehouse build` -- warehouse 2.0, both harnesses in one star schema.

EXPERIMENTAL and outside semver: the command and the schema may change
before they are declared stable. Design: docs/WAREHOUSE_V2.md. The v1
warehouse (`ccutils --source --format duckdb`) is separate and untouched.

A build is incremental by construction. It reads only the source units whose
fingerprint, extractor version or thinking setting differs from what the
warehouse last loaded, and says how many it read.

Exits 0 when every unit it had to read was loaded, 1 when any failed or the
file holds another schema, 2 on a usage error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from ..etl import global_sources
from ..parsers.lake import this_machine
from ..warehouse import build as wh_build
from ..warehouse import ddl, vocab
from ..warehouse.sources.antigravity import AntigravityAdapter
from ..warehouse.sources.claude_code import ClaudeCodeAdapter
from .utils import default_lake_root, default_warehouse_output

_EXPERIMENTAL = "EXPERIMENTAL: the warehouse 2.0 schema may change and is not covered by semver."


@click.group("warehouse")
def warehouse_cmd():
    """Warehouse 2.0: Claude Code and Antigravity in one star schema (experimental)."""


@warehouse_cmd.command("build")
@click.option(
    "-o", "--output", type=click.Path(file_okay=False, path_type=Path), default=None,
    help="Directory for warehouse.duckdb (default: ~/.ccutils/warehouse).",  # path-privacy: ignore
)
@click.option(
    "--lake", "lake_base", type=click.Path(file_okay=False, path_type=Path), default=None,
    help="Lake base to read Antigravity from, every machine in it (default: ~/.ccutils/lake). "  # path-privacy: ignore
         "Run `ccutils lake antigravity --decode` first.",
)
@click.option(
    "--claude-home", type=click.Path(file_okay=False, path_type=Path), default=None,
    help="Claude Code's home; its projects/ directory is read in place (default: ~/.claude).",  # path-privacy: ignore
)
@click.option(
    "--machine", default=None,
    help="The name this machine's Claude Code sessions are filed under. Default: the name the lake "
         "base recorded for this machine, else the hostname's first label.",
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
              show_default=True, help="Source megabytes read into memory per batch.")
def build_cmd(output, lake_base, claude_home, machine, harnesses, no_thinking, batch_mb):
    """Build or update the warehouse from what changed since the last build."""
    click.echo(_EXPERIMENTAL, err=True)
    output = output or default_warehouse_output()
    lake_base = lake_base or default_lake_root()
    wanted = set(harnesses) or set(vocab.HARNESSES)

    adapters: list = []
    antigravity = None
    if vocab.CLAUDE_CODE in wanted:
        try:
            name = this_machine(lake_base, machine)
        except ValueError as e:
            raise click.UsageError(str(e)) from e
        home = claude_home or global_sources.default_claude_home()
        adapters.append(ClaudeCodeAdapter(home / "projects", machine=name))
    if vocab.ANTIGRAVITY in wanted:
        antigravity = AntigravityAdapter(lake_base)
        adapters.append(antigravity)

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

    if antigravity is not None:
        for name, why in sorted(antigravity.skipped_machines.items()):
            click.echo(
                f"Antigravity on machine {name} was not read ({why}): run `ccutils lake antigravity --decode` "
                "there, or on its copy in this lake base.", err=True)
    click.echo(f"Warehouse: {output / wh_build.WAREHOUSE_FILE}")
    click.echo(
        f"Units: {result.units_discovered} discovered; {result.units_new} new, {result.units_changed} changed, "
        f"{result.units_reprocess} to re-read, {result.units_unchanged} unchanged, {result.units_missing} gone "
        f"from their source")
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
    if result.units_failed:
        sys.exit(1)
