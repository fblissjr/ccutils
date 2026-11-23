"""Batch conversion command for all sessions."""

import sys
from datetime import datetime
from pathlib import Path

import click
from click_option_group import optgroup

from ..parsers import find_all_sessions
from ..export import (
    generate_batch_html,
    generate_batch_markdown,
)
from .utils import (
    render_format,
    default_archive_output,
    maybe_open_browser,
    warn_private_best_effort,
)


@click.command("all")
@optgroup.group("Output")
@optgroup.option(
    "-s",
    "--source",
    type=click.Path(exists=True),
    help="Source directory (default: ~/.claude/projects).",  # path-privacy: ignore
)
@optgroup.option(
    "-o",
    "--output",
    type=click.Path(),
    default=None,
    help="Output directory (default: ~/.ccutils/claude-archive).",  # path-privacy: ignore
)
@optgroup.option(
    "--format",
    "output_format",
    default="html",
    callback=render_format,
    help="Output format: html (default) or markdown.",
)
@optgroup.option(
    "--open",
    "open_browser",
    is_flag=True,
    help="Open result in browser.",
)
@optgroup.group("Selection")
@optgroup.option(
    "-p",
    "--project",
    "project_filter",
    help="Filter by project name (partial match).",
)
@optgroup.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be converted without creating files.",
)
@optgroup.group("Content")
@optgroup.option(
    "--no-thinking",
    is_flag=True,
    help="Exclude thinking blocks from export.",
)
@optgroup.option(
    "--no-agents",
    is_flag=True,
    help="Exclude agent-* session files.",
)
@optgroup.option(
    "--include-temp-sessions",
    is_flag=True,
    help=(
        "Include sessions whose cwd is under the OS temp directory "
        "(excluded by default -- typically sandboxed/ephemeral tooling "
        "like eval harnesses, not real projects)."
    ),
)
@optgroup.option(
    "--private",
    is_flag=True,
    help="Sanitize file paths for sharing.",
)
@optgroup.group("Processing")
@optgroup.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress all output except errors.",
)
@optgroup.option(
    "--no-search-index",
    is_flag=True,
    help="Skip search index generation.",
)
def all_cmd(
    source,
    output,
    output_format,
    open_browser,
    project_filter,
    dry_run,
    no_thinking,
    no_agents,
    include_temp_sessions,
    private,
    quiet,
    no_search_index,
):
    """Convert all local Claude Code sessions to an HTML or Markdown archive.

    Use --format to choose output:

    \b
    - html: Browsable HTML archive with master index and per-project pages
    - markdown: One .md transcript per session in per-project directories

    The warehouse is not a conversion format: `ccutils warehouse build`.

    Thinking blocks and agent sessions are included by default. Use --no-thinking
    or --no-agents to exclude them.
    """
    include_thinking = not no_thinking
    include_agents = not no_agents

    if private:
        warn_private_best_effort()

    # Default source folder
    if source is None:
        source = Path.home() / ".claude" / "projects"
    else:
        source = Path(source)

    if not source.exists():
        raise click.ClickException(f"Source directory not found: {source}")

    # No -o: land outside any worktree (see default_archive_output --
    # the archive holds unredacted transcripts for every project on the
    # machine and must never default into a checkout).
    output = Path(output) if output else default_archive_output()

    if not quiet:
        click.echo(f"Scanning {source}...")

    # One scan, passed through to the exporter below (also the only way -p
    # reaches it). The exporters apply the curated skip of warmup and
    # no-summary sessions themselves (curate_projects).
    projects = find_all_sessions(
        source,
        include_agents=include_agents,
        project_filter=project_filter,
        include_unsummarized=False,
        include_temp_sessions=include_temp_sessions,
    )

    if not projects:
        if not quiet:
            click.echo("No sessions found.")
        return

    # Calculate totals
    total_sessions = sum(len(p["sessions"]) for p in projects)

    if not quiet:
        click.echo(f"Found {len(projects)} projects with {total_sessions} sessions")

    if dry_run:
        # Dry-run always outputs (it's the point of dry-run), but respects --quiet
        if not quiet:
            click.echo("\nDry run - would convert:")
            for project in projects:
                click.echo(
                    f"\n  {project['name']} ({len(project['sessions'])} sessions)"
                )
                for session in project["sessions"][:3]:  # Show first 3
                    mod_time = datetime.fromtimestamp(session["mtime"])
                    click.echo(
                        f"    - {session['path'].stem} ({mod_time.strftime('%Y-%m-%d')})"
                    )
                if len(project["sessions"]) > 3:
                    click.echo(f"    ... and {len(project['sessions']) - 3} more")
        return

    if not quiet:
        click.echo(f"\nGenerating archive in {output}...")

    def on_progress(project_name, session_name, current, total):
        if not quiet and current % 10 == 0:
            click.echo(f"  Processed {current}/{total} sessions...")

    stats = None

    if output_format == "html":
        stats = generate_batch_html(
            source,
            output,
            include_agents=include_agents,
            progress_callback=on_progress,
            include_thinking=include_thinking,
            no_search_index=no_search_index,
            private=private,
            projects=projects,
        )

    # Generate markdown if requested (render-only: one .md per session in
    # per-project directories, no index pages, no ETL)
    if output_format == "markdown":
        stats = generate_batch_markdown(
            source,
            output,
            include_agents=include_agents,
            include_thinking=include_thinking,
            private=private,
            progress_callback=on_progress,
            projects=projects,
        )

    # Report any failures
    failed_sessions = (stats or {}).get("failed_sessions") or []
    if failed_sessions:
        click.echo(f"\nWarning: {len(failed_sessions)} session(s) failed:")
        for failure in failed_sessions:
            click.echo(
                f"  {failure['project']}/{failure['session']}: {failure['error']}"
            )

    if not quiet and stats:
        click.echo(
            f"\nGenerated archive with {stats['total_projects']} projects, "
            f"{stats['total_sessions']} sessions"
        )
        click.echo(f"Output: {output.resolve()}")

    if open_browser and output_format == "html":
        maybe_open_browser(output)

    # Everything that could be written has been. A build that skipped a
    # session is not a finished build: exit non-zero so a script or agent
    # cannot mistake it for one (tests/test_failed_sessions_exit_code.py).
    if failed_sessions:
        sys.exit(1)
