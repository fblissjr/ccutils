"""Session selection and conversion command."""

import tempfile
from pathlib import Path

import click
from click.core import ParameterSource
import questionary
from click_option_group import optgroup
from rich.console import Console

from ..parsers import (
    find_agent_sessions,
    flatten_selected_sessions,
)
from ..parsers.discovery import (
    find_local_sessions_rich,
    group_by_project,
)
from ..tui import (
    build_flat_choices,
    build_project_choices,
    build_session_choices,
    questionary_style,
    render_project_table,
    render_session_table,
)
from ..export import (
    generate_html,
    generate_markdown,
    generate_multi_session_index,
)
from .utils import (
    default_archive_output,
    maybe_open_browser,
    render_format,
    warn_private_best_effort,
)


@click.command("convert")
@click.argument("paths", nargs=-1, type=click.Path())
@optgroup.group("Output")
@optgroup.option(
    "-s",
    "--source",
    type=click.Path(),
    default=None,
    help=(
        "Walk every session under this directory instead of picking. "
        "Pass it with no value to use the Claude projects directory. "
        "Mutually exclusive with PATHS."
    ),
    is_flag=False,
    flag_value="__default__",
)
@optgroup.option(
    "-o",
    "--output",
    type=click.Path(),
    help=(
        "Output directory (default: ~/.ccutils/claude-archive, or a temp "  # path-privacy: ignore
        "dir for single-file conversion)."
    ),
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
    "--flat",
    is_flag=True,
    help="Flat single-list mode (skip project grouping).",
)
@optgroup.option(
    "--expand-chains",
    is_flag=True,
    help="Show individual sessions in resumed chains.",
)
@optgroup.option(
    "-p",
    "--project",
    "project_filter",
    help="Filter by project name (partial match).",
)
@optgroup.group("Content")
@optgroup.option(
    "--no-thinking",
    is_flag=True,
    help="Exclude thinking blocks from export.",
)
@optgroup.option(
    "--no-subagents",
    is_flag=True,
    help="Exclude related agent sessions.",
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
@optgroup.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be converted without creating files (--source only).",
)
@optgroup.group("Processing")
@optgroup.option(
    "-q", "--quiet", is_flag=True,
    help="Suppress all output except errors.",
)
@optgroup.option(
    "--no-search-index", is_flag=True,
    help="Skip search index generation (--source only).",
)
def convert_cmd(
    paths,
    source,
    output,
    output_format,
    open_browser,
    flat,
    expand_chains,
    project_filter,
    no_thinking,
    no_subagents,
    include_temp_sessions,
    private,
    dry_run,
    quiet,
    no_search_index,
):
    """Convert Claude Code sessions to HTML or Markdown.

    Three modes, chosen by what you pass. No PATHS and no --source opens an
    interactive picker. PATHS converts exactly those session files. --source
    walks every session under a directory.

    \b
    Examples:
      ccutils                                  # pick sessions interactively
      ccutils session.jsonl                    # convert one file, open it
      ccutils a.jsonl b.jsonl -o ./out         # convert several
      ccutils --source -o ./archive            # everything, HTML archive
      ccutils --source --format markdown -o ./md  # everything, as Markdown
      ccutils --source -p myproject -o ./out   # one project
    """
    include_thinking = not no_thinking

    # A flag that cannot act in the chosen mode is an error, not a no-op.
    # Checked against
    # click's parameter SOURCE so a default never trips it: only a value the
    # user actually typed counts.
    ctx = click.get_current_context()

    def _typed(name):
        return ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE

    def _reject(names, mode, advice):
        offenders = [n for n in names if _typed(n)]
        if offenders:
            flags = ", ".join("--" + n.replace("_", "-") for n in offenders)
            raise click.UsageError(f"{flags} {mode}. {advice}")

    if source is None:
        # --dry-run is the one that matters most: ignored, it produces
        # writes rather than nothing.
        _reject(
            ["dry_run", "quiet", "no_search_index"],
            "only applies to a --source run",
            "Add --source to walk a directory, or drop the flag.",
        )
    if paths:
        _reject(
            ["flat", "expand_chains"],
            "only applies to the interactive picker",
            "Drop the PATHS to pick sessions, or drop the flag.",
        )

    if paths and source is not None:
        raise click.UsageError(
            "PATHS and --source are alternatives: PATHS converts exactly the "
            "files you name, --source walks every session under a directory. "
            "Drop one."
        )

    if private:
        warn_private_best_effort()

    if source is not None:
        # Batch mode: every session under a directory. Delegates to the
        # batch implementation rather than duplicating it -- one scan, one
        # set of exporters.
        #
        # `--source` with no value means the Claude projects directory,
        # which the batch path resolves itself.
        from .all import all_cmd

        all_cmd.callback(
            source=None if source == "__default__" else source,
            output=output,
            output_format=output_format,
            open_browser=open_browser,
            project_filter=project_filter,
            dry_run=dry_run,
            no_thinking=no_thinking,
            no_agents=no_subagents,
            include_temp_sessions=include_temp_sessions,
            private=private,
            quiet=quiet,
            no_search_index=no_search_index,
        )
        return

    if paths:
        # ONE pipeline call for all named files, not one per file. Running it
        # per file pointed every run at the same -o: the html index was
        # rewritten from the last file's session list so earlier transcripts
        # became unreachable, and with no -o a browser window opened per file.
        _convert_files(
            paths, output, output_format, open_browser,
            include_thinking, private,
            include_subagents=not no_subagents,
        )
    else:
        # Interactive picker mode
        _interactive_mode(
            output, output_format, open_browser, flat, expand_chains,
            project_filter, include_thinking, not no_subagents, private,
            include_temp_sessions,
        )


def _convert_files(input_files, output, output_format, open_browser,
                   include_thinking, private,
                   include_subagents=True):
    """Convert the named session files, in ONE pipeline run.

    All of them together, because the output is shared: one index, one
    warehouse, one batch-run row. Converting them one at a time made each
    run overwrite the previous one's shared artifacts.

    Subagents are attached for the same reason the picker attaches them:
    they are part of the session the user named. This path built no
    agent_map at all, so a session with agent transcripts beside it exported
    one file and said nothing -- the 0.19.1 discovery fix never reached the
    README's headline invocation.
    """
    paths = [Path(f) for f in input_files]
    for f in paths:
        if not f.exists():
            raise click.ClickException(f"File not found: {f}")

    # No -o: a temp dir named after the first file, and auto-open. Only
    # meaningful for a single file; with several it is still one shared dir,
    # which is the point.
    if output is None:
        open_browser = True
        output = Path(tempfile.gettempdir()) / f"claude-session-{paths[0].stem}"
    output = Path(output)

    session_files = list(paths)
    agent_map = {}
    if include_subagents:
        agent_map = find_agent_sessions(paths, recursive=True)
        attached = [a for agents in agent_map.values() for a in agents
                    if a not in session_files]
        if attached:
            click.echo(f"Including {len(attached)} related agent session(s)")
            session_files.extend(attached)

    _run_export_pipeline(
        session_files=session_files,
        requested_files=paths,
        output=output,
        output_format=output_format,
        include_thinking=include_thinking,
        private=private,
        project_name=paths[0].parent.name or "unknown",
        open_browser=open_browser,
        agent_map=agent_map,
    )


def _interactive_mode(output, output_format, open_browser, flat, expand_chains,
                      project_filter, include_thinking, include_subagents,
                      private,
                      include_temp_sessions=False):
    """Interactive session picker followed by export."""
    projects_folder = Path.home() / ".claude" / "projects"

    if not projects_folder.exists():
        click.echo(f"Projects folder not found: {projects_folder}")
        click.echo("No local Claude Code sessions available.")
        return

    console = Console()
    style = questionary_style()

    if flat:
        selected = _flat_mode_selection(
            projects_folder, 100, project_filter, expand_chains, style,
            include_temp_sessions,
        )
    else:
        selected = _two_phase_selection(
            projects_folder, 100, project_filter, expand_chains, console, style,
            include_temp_sessions,
        )

    if not selected:
        click.echo("No sessions selected.")
        return

    selected = flatten_selected_sessions(selected)
    click.echo(f"Selected {len(selected)} session(s)")

    # Auto-include subagents (default behavior, opt out with --no-subagents)
    agent_map = {}
    if include_subagents:
        agent_map = find_agent_sessions(selected, recursive=True)
        agent_count = sum(len(agents) for agents in agent_map.values())
        if agent_count > 0:
            click.echo(f"Including {agent_count} related agent session(s)")
            for parent, agents in agent_map.items():
                for agent_path in agents:
                    if agent_path not in selected:
                        selected.append(agent_path)

    # Picker mode: no -o lands outside any worktree (see
    # default_archive_output -- the archive holds unredacted transcripts
    # for every project on the machine and must never default into a
    # checkout).
    #
    # ...but in a SUBDIRECTORY of it, not the archive root. A pick and a
    # full `--source` archive are different outputs that both write
    # `index.html`, so sharing a directory meant a two-session pick silently
    # replaced the whole archive's master index with a two-card one. The
    # transcripts survived; the way back to them did not.
    if output is None:
        output = default_archive_output() / "picked"
    output = Path(output)

    _run_export_pipeline(
        session_files=selected,
        output=output,
        output_format=output_format,
        include_thinking=include_thinking,
        private=private,
        open_browser=open_browser,
        agent_map=agent_map,
    )


def _run_export_pipeline(
    session_files,
    output,
    output_format,
    include_thinking,
    private,
    requested_files=None,
    open_browser=False,
    project_name=None,
    agent_map=None,
):
    """Shared export pipeline for all output formats.

    Args:
        session_files: List of Path objects to session JSONL files.
        output: Output directory, or a `.md` file for one Markdown session.
        output_format: html or markdown. Both render transcripts; neither
            builds a warehouse (`ccutils warehouse build` does).
        include_thinking: Whether to include thinking blocks.
        private: Whether to sanitize file paths.
        open_browser: Open result in browser after HTML export.
        project_name: Override project name (for single-file mode).
        agent_map: Agent session relationships (from interactive picker).
    """
    if agent_map is None:
        agent_map = {}

    # github_repo is auto-detected by generate_html() from git push output
    # in the JSONL session data, or from the current working directory's git remote.
    # What the user actually named, before subagents were attached. The
    # `.md` single-file case must key on this: attaching agents must not
    # change how `-o notes.md` is interpreted.
    requested_files = list(requested_files or session_files)

    if output_format == "html":
        output.mkdir(parents=True, exist_ok=True)
        for idx, session_file in enumerate(session_files, 1):
            if len(session_files) > 1:
                click.echo(f"[{idx}/{len(session_files)}] {session_file.name}")
            # Flat: one self-contained file per session, no per-session dir.
            generate_html(session_file, output, private=private,
                          include_thinking=include_thinking)
        # An index is written even for a lone session: `--open` targets
        # <output>/index.html unconditionally, and with no -o the browser
        # opens automatically -- so the single-file branch, which wrote only
        # <stem>.html, made the DEFAULT invocation open a file that was
        # never created. That is the README's own quick-start.
        generate_multi_session_index(output, session_files, agent_map=agent_map)
        if len(session_files) > 1:
            click.echo(f"Generated {len(session_files)} session(s) with master index")

        click.echo(f"Output: {output.resolve()}")
        if open_browser:
            maybe_open_browser(output)

    elif output_format == "markdown":
        # Render-only format like html: no ETL, no warehouse. Single file
        # with an explicit .md output path writes that file; everything
        # else writes one <session-stem>.md per session into the output
        # directory (no index pages).
        # The `.md` path is keyed on what the USER asked for, not on how
        # many files the pipeline ended up with. Keying it on
        # len(session_files) == 1 broke the moment single-file conversion
        # started attaching subagents: `-o notes.md` fell into the directory
        # branch, mkdir created a DIRECTORY named notes.md, and
        # generate_markdown then opened it as a file -- IsADirectoryError,
        # non-zero exit, stray directory left behind.
        if output.suffix == ".md" and len(requested_files) == 1:
            md_path = generate_markdown(
                session_files[0], output,
                include_thinking=include_thinking, private=private,
            )
            click.echo(f"Output: {md_path.resolve()}")
        else:
            output.mkdir(parents=True, exist_ok=True)
            for idx, session_file in enumerate(session_files, 1):
                click.echo(f"[{idx}/{len(session_files)}] {session_file.name}")
                generate_markdown(
                    session_file, output,
                    include_thinking=include_thinking, private=private,
                )
            click.echo(f"Output: {output.resolve()}")


def _flat_mode_selection(projects_folder, limit, project_filter, expand_chains, style,
                          include_temp_sessions=False):
    """Flat mode: single list of all sessions sorted by date with rich metadata."""
    click.echo("Scanning sessions...")
    sessions = find_local_sessions_rich(
        projects_folder, limit=limit, project_filter=project_filter,
        include_temp_sessions=include_temp_sessions,
    )

    if not sessions:
        return None

    grouped = group_by_project(sessions)

    choices = build_flat_choices(grouped, expand_chains=expand_chains)

    selected = questionary.checkbox(
        "Select sessions to convert (SPACE to select, ENTER to confirm):",
        choices=choices,
        style=style,
    ).ask()

    return selected


def _two_phase_selection(
    projects_folder,
    limit,
    project_filter,
    expand_chains,
    console,
    style,
    include_temp_sessions=False,
):
    """Two-phase selection: pick projects, then pick sessions."""
    click.echo("Scanning sessions...")
    sessions = find_local_sessions_rich(
        projects_folder, limit=limit, project_filter=project_filter,
        include_temp_sessions=include_temp_sessions,
    )

    if not sessions:
        return None

    grouped = group_by_project(sessions)

    # If only one project found (or -p narrowed to one), skip phase 1
    if len(grouped) == 1:
        selected_projects = list(grouped.keys())
    else:
        # Phase 1: Project selection
        render_project_table(grouped, console=console)

        project_choices = build_project_choices(grouped)
        selected_projects = questionary.checkbox(
            "Select projects (SPACE to select, ENTER to confirm):",
            choices=project_choices,
            style=style,
        ).ask()

        if not selected_projects:
            return None

    # Phase 2: Session selection within chosen projects
    # Print session tables for selected projects
    for project_path in selected_projects:
        if project_path in grouped:
            project_sessions = grouped[project_path]
            project_name = project_sessions[0].project_name
            render_session_table(project_name, project_sessions, console=console)

    session_choices = build_session_choices(
        sessions, selected_projects, expand_chains=expand_chains
    )

    selected = questionary.checkbox(
        "Select sessions to convert (SPACE to select, ENTER to confirm):",
        choices=session_choices,
        style=style,
    ).ask()

    return selected
