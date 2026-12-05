"""Reading which repository a directory is in, without running anything.

The directory comes from a transcript, which is untrusted input. Each class
holds one promise from the module's docstring and says what breaks without it.
"""

import os
import subprocess

import pytest

from ccutils.parsers.claude_code import git_observe as g


def _repo(root, *, remotes=None, branch="main", config_extra=""):
    git = root / ".git"
    git.mkdir(parents=True)
    body = "[core]\n\trepositoryformatversion = 0\n"
    for name, url in (remotes or {}).items():
        body += f'[remote "{name}"]\n\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/{name}/*\n'
    (git / "config").write_text(body + config_extra)
    (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n")
    return root


class TestWhatIsRead:
    """Deleting this lets a session started inside a repository be named for
    the subdirectory it was started in."""

    def test_a_repository_root(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "git@git.example.com:team/Proj.git"}, branch="feat/x")
        assert g.observe(str(repo)) == g.Observation(
            str(repo), "git@git.example.com:team/Proj.git", "team/Proj", "feat/x")

    def test_a_directory_inside_one(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj"})
        (repo / "src" / "pkg").mkdir(parents=True)
        got = g.observe(str(repo / "src" / "pkg"))
        assert (got.git_root_path, got.repo_slug) == (str(repo), "team/proj")

    def test_a_directory_that_no_longer_exists_is_looked_up_from_what_remains(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj"})
        assert g.observe(str(repo / "gone" / "deeper")).git_root_path == str(repo)

    def test_no_repository_is_none(self, tmp_path):
        (tmp_path / "plain").mkdir()
        assert g.observe(str(tmp_path / "plain")) is None

    def test_a_repository_with_no_remote_states_its_root_and_branch(self, tmp_path):
        repo = _repo(tmp_path / "local-only")
        assert g.observe(str(repo)) == g.Observation(str(repo), None, None, "main")

    def test_origin_wins_else_the_first_by_name(self, tmp_path):
        both = _repo(tmp_path / "a", remotes={"backup": "https://b.example.com/x/a", "origin": "https://o.example.com/y/a"})
        none = _repo(tmp_path / "b", remotes={"zeta": "https://z.example.com/x/b", "lan": "https://l.example.com/y/b"})
        assert g.observe(str(both)).repo_slug == "y/a"
        assert g.observe(str(none)).repo_slug == "y/b"

    def test_a_detached_head_states_no_branch(self, tmp_path):
        repo = _repo(tmp_path / "proj")
        (repo / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n")
        assert g.observe(str(repo)).git_branch is None

    def test_a_relative_path_is_refused(self):
        assert g.observe("relative/path") is None


class TestWorktreesAndSubmodules:
    """Deleting this lets a worktree be its own project, or a submodule be
    named for the repository that contains it."""

    def test_a_worktree_inside_its_repository_is_that_repository(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj.git"})
        meta = repo / ".git" / "worktrees" / "wt-1"
        meta.mkdir(parents=True)
        (meta / "HEAD").write_text("ref: refs/heads/wt-branch\n")
        tree = repo / ".claude" / "worktrees" / "wt-1"
        tree.mkdir(parents=True)
        (tree / ".git").write_text(f"gitdir: {meta}\n")
        assert g.observe(str(tree / "src")) == g.Observation(
            str(repo), "https://git.example.com/team/proj.git", "team/proj", "wt-branch")

    def test_a_worktree_elsewhere_keeps_its_own_root_and_its_repositorys_remote(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj.git"})
        meta = repo / ".git" / "worktrees" / "away"
        meta.mkdir(parents=True)
        (meta / "HEAD").write_text("ref: refs/heads/away\n")
        tree = tmp_path / "elsewhere" / "away"
        tree.mkdir(parents=True)
        (tree / ".git").write_text(f"gitdir: {meta}\n")
        got = g.observe(str(tree))
        assert (got.git_root_path, got.repo_slug, got.git_branch) == (str(tree), "team/proj", "away")

    def test_a_submodule_is_named_by_its_own_remote(self, tmp_path):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj.git"})
        module = repo / ".git" / "modules" / "lib"
        module.mkdir(parents=True)
        (module / "config").write_text('[remote "origin"]\n\turl = https://git.example.com/upstream/lib.git\n')
        (module / "HEAD").write_text("ref: refs/heads/main\n")
        sub = repo / "vendor" / "lib"
        sub.mkdir(parents=True)
        (sub / ".git").write_text("gitdir: ../../.git/modules/lib\n")
        got = g.observe(str(sub))
        assert (got.git_root_path, got.repo_slug) == (str(sub), "upstream/lib")


class TestCredentialsStayInTheFile:
    """Deleting this lets a token in a remote URL reach the lake and the warehouse."""

    @pytest.mark.parametrize("url, kept, slug", [
        ("https://dev:s3cret@git.example.com/team/proj.git", "https://git.example.com/team/proj.git", "team/proj"),
        ("https://ghp_tokenonly@git.example.com/team/proj", "https://git.example.com/team/proj", "team/proj"),
        ("ssh://git@git.example.com:2222/team/proj.git", "ssh://git.example.com:2222/team/proj.git", "team/proj"),
        ("git@git.example.com:team/proj.git", "git@git.example.com:team/proj.git", "team/proj"),
        ("/srv/git/proj.git", "/srv/git/proj.git", "git/proj"),
        # A password may hold an @: the user part ends at the last one before the path.
        ("https://dev:s3cret@x@git.example.com/team/proj.git", "https://git.example.com/team/proj.git", "team/proj"),
        # git reads a quoted value without its quotes, escapes and comment.
        ('"https://dev:s3cret@git.example.com/team/proj.git"', "https://git.example.com/team/proj.git", "team/proj"),
        ('"https://dev:s3\\"cret@git.example.com/team/proj.git" ; note', "https://git.example.com/team/proj.git",
         "team/proj"),
        ("https://git.example.com/team/proj.git # note", "https://git.example.com/team/proj.git", "team/proj"),
        # What is left is not a host: nothing is kept rather than a guess.
        ("https://dev:s3c/ret@git.example.com/team/proj.git", None, None),
        ("dev:s3cret@git.example.com:team/proj.git", None, None),
        # A ? or # in a password ends the host where the URL's own would:
        # any @ left after stripping means a secret may still be in it.
        ("https://dev:123?s3cret@git.example.com/team/proj.git", None, None),
        ('"https://s3c#ret@git.example.com/team/proj.git"', None, None),  # unquoted, # starts a comment
        ('"https://dev:s3cret@git.example.com/team/proj.git', None, None),
    ])
    def test_user_and_password_are_dropped(self, tmp_path, url, kept, slug):
        repo = _repo(tmp_path / "proj", remotes={"origin": url})
        got = g.observe(str(repo))
        assert (got.git_remote, got.repo_slug) == (kept, slug)
        assert "s3c" not in repr(got) and "ghp_tokenonly" not in repr(got)


class TestNothingUnsafe:
    """Deleting this lets a path a transcript states make the build run a
    program, follow a link out of the repository, or read a file it chose."""

    def test_nothing_is_executed(self, tmp_path, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("a process was started")

        monkeypatch.setattr(subprocess, "Popen", refuse)
        monkeypatch.setattr(os, "system", refuse)
        monkeypatch.setattr(os, "posix_spawn", refuse, raising=False)
        hostile = '[core]\n\tfsmonitor = "touch /tmp/pwned"\n\tsshCommand = "touch /tmp/pwned"\n'
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj"}, config_extra=hostile)
        assert g.observe(str(repo)).repo_slug == "team/proj"

    def test_only_config_and_head_inside_a_git_directory_are_opened(self, tmp_path, monkeypatch):
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj"})
        (repo / ".git" / "credentials").write_text("secret")
        (repo / "src").mkdir()
        opened = []
        real = os.open

        def spy(path, flags, *args, **kwargs):
            opened.append(str(path))
            return real(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", spy)
        g.observe(str(repo / "src"))
        assert sorted(opened) == [str(repo / ".git" / "HEAD"), str(repo / ".git" / "config")]

    def test_a_symlinked_git_directory_is_not_followed(self, tmp_path):
        real = _repo(tmp_path / "real", remotes={"origin": "https://git.example.com/team/real"})
        fake = tmp_path / "fake"
        fake.mkdir()
        (fake / ".git").symlink_to(real / ".git")
        assert g.observe(str(fake)) is None

    def test_a_symlinked_config_is_not_read(self, tmp_path):
        secret = tmp_path / "secret-config"
        secret.write_text('[remote "origin"]\n\turl = https://leak.example.com/private/thing\n')
        repo = tmp_path / "proj"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").symlink_to(secret)
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        assert g.observe(str(repo)) == g.Observation(str(repo), None, None, "main")

    def test_a_pointer_cannot_be_aimed_at_a_config_outside_a_git_directory(self, tmp_path):
        """A hostile `.git` file naming a directory that merely holds a file called `config`."""
        target = tmp_path / "home" / ".ssh"
        target.mkdir(parents=True)
        (target / "config").write_text('[remote "origin"]\n\turl = https://leak.example.com/private/thing\n')
        (target / "HEAD").write_text("ref: refs/heads/leak\n")
        tree = tmp_path / "tree"
        tree.mkdir()
        (tree / ".git").write_text(f"gitdir: {target}\n")
        assert g.observe(str(tree)) is None

    def test_an_oversized_config_is_not_read(self, tmp_path, monkeypatch):
        monkeypatch.setattr(g, "_MAX_CONFIG", 64)
        repo = _repo(tmp_path / "proj", remotes={"origin": "https://git.example.com/team/proj"},
                     config_extra="# " + "x" * 200 + "\n")
        assert g.observe(str(repo)) == g.Observation(str(repo), None, None, "main")
