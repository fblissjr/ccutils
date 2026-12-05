"""Which repository a directory belongs to, read without running anything.

A Claude Code transcript states a working directory and no repository, so a
project can only be named by looking at the directory itself. This module is
the whole of that look, and it is built to be safe to point at a path a
transcript states, which is untrusted input:

- **Nothing is executed.** No `git`, no subprocess. A repository's own
  configuration can make `git` run commands (a filesystem monitor, a pager,
  an ssh command), so asking `git` about an untrusted directory is not safe.
- **Two files are read, by name, inside a directory named `.git`**: `config`
  and `HEAD`. A `.git` that is a file (a worktree, a submodule) points at
  another directory; the pointer is followed only when it lands inside a
  directory named `.git`, so it cannot be aimed at an arbitrary `config`.
- **No symlink is followed.** `.git`, `config` and `HEAD` are opened
  `O_NOFOLLOW` and must be a real directory and regular files.
- **Reads are bounded** (`_MAX_CONFIG`, `_MAX_SMALL`).
- **Credentials do not leave the file.** A remote URL's user and password
  are dropped; only the host and path are kept.

What comes back is what the files state: the repository's root, one remote
(`origin`, else the first by name) and the checked-out branch. A directory
with no repository above it gives None.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

_MAX_CONFIG = 1024 * 1024
_MAX_SMALL = 4096
_MAX_DEPTH = 64
GIT_DIR = ".git"

_SECTION = re.compile(r'^\s*\[\s*([A-Za-z0-9.-]+)(?:\s+"((?:[^"\\]|\\.)*)")?\s*\]')
_URL = re.compile(r"^\s*url\s*=\s*(.*?)\s*$", re.I)
# The user part of a URL runs to the LAST @ before the path: a password can
# hold an @. Greedy, so it backtracks to that one.
_SCHEME_URL = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://(?:[^/?#]*@)?(.*)$")
# What is left must be a host, an optional port and a path with no @ in any
# of them. A /, ? or # inside a password ends the host where the URL's own
# would (`user:123?pw@host` reads as host, port and query), so an @ that is
# left means a secret may be too.
_CLEAN_SCHEME_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://(?:[^/?#:@\[]*|\[[^\]/?#@]*\])(?::[0-9]*)?(?:[/?#][^@]*)?$")
# Kept as written though it holds an @: a local path, or `user@host:path`,
# whose user is an SSH login and cannot carry a password.
_KEPT_AS_WRITTEN = re.compile(r"^(?:[/.~]|[A-Za-z0-9._-]+@[^@/:]+:)")
_CONFIG_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "b": "\b"}
_SCP_LIKE = re.compile(r"^(?:[^@/:]+@)?([^/:]+):(?!/)(.+)$")


@dataclass(frozen=True)
class Observation:
    git_root_path: str
    git_remote: str | None
    repo_slug: str | None
    git_branch: str | None


def _read(path: Path, limit: int) -> str | None:
    """A regular file's text, or None when it is absent, a symlink, not a
    regular file or larger than `limit`."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        return os.read(fd, limit).decode("utf-8", errors="replace")
    except OSError:
        return None
    finally:
        os.close(fd)


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def sanitize_remote(url: str) -> str | None:
    """A remote URL with no user and no password, or None when what is left
    cannot be shown to be free of one. `git@host:path` keeps its
    conventional user: that form cannot carry a secret. The SQL form is
    `warehouse/keys.py::sanitize_remote_sql`; a test holds the two equal."""
    url = url.strip()
    scheme = _SCHEME_URL.match(url)
    if scheme:
        kept = f"{scheme.group(1)}://{scheme.group(2)}"
        return kept if _CLEAN_SCHEME_URL.match(kept) else None
    return url if "@" not in url or _KEPT_AS_WRITTEN.match(url) else None


def config_value(raw: str) -> str | None:
    """A git config value as git reads it: quotes removed, escapes resolved,
    a comment outside quotes dropped. None when a quote is left open or an
    escape is one git refuses."""
    out: list[str] = []
    quoted = False
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == "\\":
            escaped = _CONFIG_ESCAPES.get(raw[i + 1]) if i + 1 < len(raw) else None
            if escaped is None:
                return None
            out.append(escaped)
            i += 2
            continue
        if c == '"':
            quoted = not quoted
        elif c in ";#" and not quoted:
            break
        else:
            out.append(c)
        i += 1
    return None if quoted else "".join(out).strip()


def repo_slug(remote: str) -> str | None:
    """`owner/repo` from a remote: the last two segments of its path."""
    scheme = _SCHEME_URL.match(remote)
    if scheme:
        path = scheme.group(2).partition("/")[2]
    else:
        scp = _SCP_LIKE.match(remote)
        path = scp.group(2) if scp else remote
    parts = [p for p in path.split("/") if p]
    if not parts:
        return None
    parts[-1] = parts[-1][: -len(".git")] if parts[-1].endswith(".git") else parts[-1]
    return "/".join(parts[-2:]) if parts[-1] else None


def _remotes(config: str) -> dict[str, str]:
    remotes: dict[str, str] = {}
    current = None
    for line in config.splitlines():
        section = _SECTION.match(line)
        if section:
            current = section.group(2) if section.group(1).lower() == "remote" else None
            continue
        url = _URL.match(line)
        value = config_value(url.group(1)) if url else None
        if value and current is not None and current not in remotes:
            remotes[current] = value
    return remotes


def _pointed_git_dir(holder: Path, pointer: str) -> tuple[Path, Path] | None:
    """Where a `.git` FILE points, as (the directory it names, the `.git`
    directory that contains it), or None when it does not land inside one."""
    if not pointer.startswith("gitdir:"):
        return None
    target = Path(os.path.normpath(holder / pointer[len("gitdir:"):].strip()))
    parts = target.parts
    if GIT_DIR not in parts[:-1]:
        return None
    main = Path(*parts[: parts.index(GIT_DIR) + 1])
    return target, main


def observe(directory: str) -> Observation | None:
    """The repository `directory` is in, from what its files state now."""
    start = Path(directory)
    if not start.is_absolute():
        return None
    start = Path(os.path.normpath(start))
    for depth, holder in enumerate((start, *start.parents)):
        if depth > _MAX_DEPTH:
            return None
        git = holder / GIT_DIR
        try:
            mode = os.lstat(git).st_mode
        except OSError:
            continue
        if stat.S_ISDIR(mode):
            own, main, root = git, git, holder
            config = _read(git / "config", _MAX_CONFIG) or ""
        elif stat.S_ISREG(mode):
            pointed = _pointed_git_dir(holder, _read(git, _MAX_SMALL) or "")
            if pointed is None or not _is_real_dir(pointed[1]):
                return None
            own, main = pointed
            own_config = _read(own / "config", _MAX_CONFIG)
            if own_config is not None:
                # A submodule: it has a config, and so a remote, of its own.
                config, root = own_config, holder
            else:
                # A worktree: its repository's config. One cut inside its
                # repository is filed under that repository's root.
                config = _read(main / "config", _MAX_CONFIG) or ""
                root = main.parent if main.parent in holder.parents else holder
        else:
            return None  # a symlink or something else: not followed
        remotes = _remotes(config)
        name = "origin" if "origin" in remotes else min(remotes, default=None)
        remote = sanitize_remote(remotes[name]) if name is not None else None
        head = (_read(own / "HEAD", _MAX_SMALL) or "").strip()
        branch = head[len("ref: refs/heads/"):] if head.startswith("ref: refs/heads/") else None
        return Observation(git_root_path=str(root), git_remote=remote,
                           repo_slug=repo_slug(remote) if remote else None, git_branch=branch or None)
    return None
