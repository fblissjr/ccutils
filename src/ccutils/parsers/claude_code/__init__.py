# path-privacy: skip-file -- references universal Claude Code data paths (not personal)
"""The Claude Code lake source: transcripts mirrored into the machine lake.

Claude Code's own store is not durable: it removes a session's transcript
while the session's agents stay on disk (docs/JSONL_CONTRACT.md claim 15). So
this lake is an archive like Antigravity's, not a cache. A transcript that
disappears is kept, with its rows marked absent. A transcript is appended to,
so a file that got shorter or whose lines changed is not a continuation of
what the lake holds: the earlier snapshot is superseded whole, never
overwritten, and the unit's current lines are exactly the file as it is now.
Lines are deliberately not carried forward one by one: a rewritten file would
leave a unit holding lines of two different conversations.

A unit is one transcript file, root or agent, and its id is the file's place
below the projects directory without the extension (claims 14 and 15: neither
the session uuid nor the agent id is unique alone). Per unit:

    lines.parquet      every line, byte for byte, with its physical number
    sidecar.parquet    an agent's `.meta.json`, as bytes
    workspace.parquet  for each working directory the transcript states, the
                       repository it was in when this run looked

The last one is not a mirror. A transcript states a directory and no
repository, the repository can only be read off the machine that has the
directory, and only while it is still there. So the lake run looks, with
`git_observe` (it reads two files and runs nothing), and archives what it
saw. A directory with no repository gets no row, and an earlier row for it is
carried forward: it was a repository when the lake last saw it.

Nothing else is interpreted here. The one thing read out of a line is its
top-level `cwd`.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ccutils import paths
from ccutils.parsers.claude_code import git_observe
from ccutils.parsers.lake import Discovery, Envelope, LakeUnit, TableWriter, UnitWrite, envelope_fields

HARNESS = "claude_code"
STORE = "projects"
UNIT_KIND = "transcript"
# Bump when what a unit's tables hold changes: every unit is then rewritten.
LAKE_FORMAT_VERSION = 1

# `<project>/<uuid>/subagents/[<group>/...]agent-<id>`: the layout rule of
# docs/JSONL_CONTRACT.md claim 6, on a path relative to the projects directory.
_AGENT = re.compile(r"^[^/]+/[^/]+/subagents/(?:[^/]+/)*agent-[^/]+$")
_ROOT = re.compile(r"^[^/]+/[^/]+$")
_CWD = re.compile(rb'"cwd"\s*:\s*("(?:[^"\\]|\\.)*")')

_LINES = pa.schema([*envelope_fields(), ("line_no", pa.int64()), ("raw", pa.large_binary())])
_SIDECAR = pa.schema([*envelope_fields(), ("content", pa.large_binary())])
_WORKSPACE = pa.schema([
    *envelope_fields(), ("path", pa.string()), ("git_root_path", pa.string()), ("git_remote", pa.string()),
    ("repo_slug", pa.string()), ("git_branch", pa.string()), ("observed_at", pa.timestamp("us", tz="UTC")),
])

Observer = Callable[[str], "git_observe.Observation | None"]


def is_agent(unit_id: str) -> bool:
    return _AGENT.match(unit_id) is not None


def out_relpath(unit_id: str) -> str:
    """Where a unit's tables go. Units never nest: an agent's file sits below
    its parent's directory at the source, and a unit directory is replaced
    whole, so a root's and its agents' are siblings here."""
    project, session, *rest = unit_id.split("/")
    if not rest:
        return f"{STORE}/{project}/{session}/root"
    return f"{STORE}/{project}/{session}/agent/" + "__".join(rest[1:])


def _read_bytes(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read()
    finally:
        os.close(fd)


class ClaudeCodeSource:
    harness_id = HARNESS
    lake_format_version = LAKE_FORMAT_VERSION
    record_sources = frozenset({"claude_code_jsonl", "claude_code_sidecar", "claude_code_git_observation"})

    def __init__(self, *, observe: Observer | None = git_observe.observe):
        """`observe=None` writes no repository observation at all."""
        self._observe = observe
        self._seen: dict[str, git_observe.Observation | None] = {}

    # -- discovery -----------------------------------------------------------

    def discover(self, root: Path | None) -> Discovery:
        home = Path(root) if root is not None else paths.default_claude_home()
        projects = home / STORE
        units: list[LakeUnit] = []
        notes: list[str] = []
        if projects.is_dir():
            for path in sorted(projects.rglob("*.jsonl")):
                if path.is_symlink() or not path.is_file():
                    notes.append(f"{path.relative_to(projects).as_posix()}: not a regular file; skipped")
                    continue
                rel = path.relative_to(projects).as_posix()
                unit_id = rel[: -len(".jsonl")]
                agent = is_agent(unit_id)
                if not (agent or _ROOT.match(unit_id)):
                    continue  # a workflow journal, or anything else that is not a transcript
                # The sidecar is listed whether or not it exists, so one that
                # is written after its transcript changes the fingerprint.
                rels = (rel, f"{unit_id}.meta.json") if agent else (rel,)
                units.append(LakeUnit(
                    store=STORE, unit_kind=UNIT_KIND, unit_id=unit_id, source_root=projects, source_relpaths=rels,
                    out_relpath=out_relpath(unit_id),
                    # An observation is carried when the repository is no
                    # longer there to be seen. Lines are not carried: see
                    # `supersedes`.
                    carry_keys=(("workspace", "path"),),
                ))
        else:
            notes.append(f"no {STORE} directory under the Claude home")
        return Discovery(units=units, notes=notes, scanned_stores=frozenset({STORE}))

    # -- writing -------------------------------------------------------------

    def _look(self, directory: str) -> "git_observe.Observation | None":
        if directory not in self._seen:
            assert self._observe is not None
            self._seen[directory] = self._observe(directory)
        return self._seen[directory]

    def write_unit(self, unit: LakeUnit, out_dir: Path, envelope: Envelope) -> UnitWrite:
        rel = unit.source_relpaths[0]
        data = _read_bytes(unit.source_root / rel)
        base = envelope.row("claude_code_jsonl", rel)
        lines = TableWriter(out_dir / "lines.parquet", _LINES)
        directories: dict[str, None] = {}
        pieces = data.split(b"\n")
        if pieces and pieces[-1] == b"":
            pieces.pop()  # the file ends with a newline; there is no line after it
        for line_no, raw in enumerate(pieces, 1):
            lines.add({**base, "line_no": line_no, "raw": raw})
            for found in _CWD.finditer(raw):
                try:
                    candidate = json.loads(found.group(1))
                except ValueError:
                    continue
                if not isinstance(candidate, str) or candidate in directories:
                    continue
                # The pattern also matches a `cwd` nested in a payload; only
                # the entry's own counts, so a new candidate is confirmed.
                try:
                    stated = json.loads(raw).get("cwd")
                except (ValueError, AttributeError):
                    continue
                if stated == candidate:
                    directories[candidate] = None
        counts = {"lines": lines.close()}

        sidecar = TableWriter(out_dir / "sidecar.parquet", _SIDECAR)
        if len(unit.source_relpaths) > 1:
            side_rel = unit.source_relpaths[1]
            try:
                sidecar.add({**envelope.row("claude_code_sidecar", side_rel),
                             "content": _read_bytes(unit.source_root / side_rel)})
            except FileNotFoundError:
                pass
        counts["sidecar"] = sidecar.close()

        workspace = TableWriter(out_dir / "workspace.parquet", _WORKSPACE)
        if self._observe is not None:
            now = datetime.now(timezone.utc)
            for directory in directories:
                seen = self._look(directory)
                if seen is None:
                    continue  # no repository there now; an earlier row is carried forward
                workspace.add({**envelope.row("claude_code_git_observation", rel), "path": directory,
                               "git_root_path": seen.git_root_path, "git_remote": seen.git_remote,
                               "repo_slug": seen.repo_slug, "git_branch": seen.git_branch, "observed_at": now})
        counts["workspace"] = workspace.close()
        return UnitWrite(tables=counts)

    # -- continuity ----------------------------------------------------------

    def supersedes(self, unit: LakeUnit, old_dir: Path, new_dir: Path) -> str | None:
        """A transcript is appended to. When the lines the lake holds are no
        longer how the file starts, or the file is shorter than the lake read
        it, overwriting would lose what it used to say."""
        old_path, new_path = old_dir / "lines.parquet", new_dir / "lines.parquet"
        if not old_path.exists():
            return None
        present = pq.read_table(old_path, columns=["line_no", "source_present"])
        numbers = pc.filter(present["line_no"], present["source_present"])
        if len(numbers) == 0:
            return None
        first, last = pc.min(numbers).as_py(), pc.max(numbers).as_py()
        for line_no in {first, last}:
            old = _line(old_path, line_no)
            new = _line(new_path, line_no)
            if new is None:
                return f"line {line_no} is gone: the file is shorter than the lake read it"
            # The last line the lake read may have been half written.
            if old is not None and not new.startswith(old):
                return f"line {line_no} is no longer what the lake read: the file was rewritten, not appended to"
        return None


def _line(path: Path, line_no: int) -> bytes | None:
    rows = pq.read_table(path, columns=["raw", "source_present"], filters=[("line_no", "=", line_no)]).to_pylist()
    rows.sort(key=lambda r: r["source_present"] is not True)
    return rows[0]["raw"] if rows else None
