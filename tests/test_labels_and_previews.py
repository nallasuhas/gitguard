"""Are the label and the preview a human approves actually true?

The preview tests do not check wording. They run the approved command for real
and compare what the preview listed with what git then destroyed.
"""

import shutil
import subprocess

import pytest

from gitguard import cli
from gitguard.classifier import Tier, classify
from gitguard.gitcmd import GitRunner
from gitguard.planner.base import ToolCall
from gitguard.preview import Preview, build_preview

BRANCHES = {"main", "feature", "HEAD~1"}


def label(cmd):
    argv = cmd if isinstance(cmd, list) else cmd.split()
    return classify(argv, is_commit=lambda name: name in BRANCHES)


# --- labels ------------------------------------------------------------------

@pytest.mark.parametrize("cmd", [
    "reset --har HEAD~2",                       # git accepts abbreviations
    "branch -df feature", "branch -Df feature", "branch --del --force feature",
    "branch -f feature HEAD~3", "branch -M feature main", "branch -C feature main",
    "tag --del v1", "tag -f v1 HEAD~2",
    "checkout :/", "checkout HEAD :/", "checkout HEAD file.txt", "checkout file.txt",
    "checkout -B feature", "checkout -qf main", "switch -C feature", "switch --force-create feature",
    "push -uf origin main", "push origin +main", "push origin HEAD:main +x", "push --prune origin",
    "push origin :main", "push --del origin main",
    "read-tree --reset -u HEAD", "checkout-index -f -a",
    "rm -rf .", "rm -f file.txt", "rm --forc file.txt", "mv -f a b",
    "worktree remove --force w", "worktree add -B feature w",
    "rebase --skip", "rebase --abort", "merge --abort", "cherry-pick --abort",
    "prune", "repack -ad", "repack -a -d", "gc --prun=now", "commit --amend", "commit --ame",
    "pull --rebase", "pull --force", "fetch origin +main:main", "fetch --upload-pack=x origin",
    "bisect run sh x", "stash -q drop", "restore --staged --work file.txt", "restore -SW file.txt",
    "clean", "clean -d",                        # deletes if clean.requireForce=false
    "config alias.x !sh", "config core.fsmonitor x", "config core.hooksPath x",
    "config --global core.editor x", "config include.path x", "config unset user.name",
    "clone --upload-pack=x a b", "clone -c core.fsmonitor=x a b", "init --template=x",
    "-c alias.x=!sh x", "-C .. push --force", "--no-pager log",
    "totally-made-up-subcommand", "log --output=f",
])
def test_anything_risky_or_not_understood_is_destructive(cmd):
    assert label(cmd).tier == Tier.DESTRUCTIVE


@pytest.mark.parametrize("argv", [
    "add -A", "add file.txt", ["commit", "-m", "two words"], ["commit", "-am", "x"],
    "commit --allow-empty -m x", "branch new", "branch new HEAD~1", "branch -m old new",
    "branch --set-upstream-to=origin/main", "branch -u origin/main main", "tag v2", ["tag", "-a", "v2", "-m", "x"],
    "switch main", "switch -", "switch -c new", "switch -c new main", "checkout main", "checkout -b new",
    "merge feature", "merge --no-ff feature", "merge --continue", "cherry-pick abc", "cherry-pick --continue",
    "revert --no-edit HEAD", "rebase --continue",
    "push", "push origin main", "push -u origin main", "push origin main:release", "push --tags",
    "pull", "pull --ff-only", "pull origin main", "fetch", "fetch --all --prune", "fetch origin main",
    "stash", ["stash", "push", "-u", "-m", "wip"], "stash pop", "stash apply stash@{1}",
    "reset", "reset HEAD file.txt", "reset --soft HEAD~1", "reset --mixed HEAD~1",
    "restore --staged file.txt", "restore -S .", "rm file.txt", "rm -r --cached dir", "mv a b",
    "remote add origin url", "remote set-url origin url", "config user.name X", "config --global user.email X",
    "init", "clone url dir", "worktree add ../w feature", "submodule update --init --recursive",
    "bisect start", "bisect good HEAD~1", "gc",
], ids=str)
def test_everyday_changes_are_not_called_destructive(argv):
    assert label(argv).tier == Tier.MUTATING


@pytest.mark.parametrize("cmd", [
    "branch --list feat*", "tag -l v1*", "config user.name", "config get user.name", "worktree list",
])
def test_more_everyday_reads_run_without_asking(cmd):
    assert label(cmd).tier == Tier.READ_ONLY


def test_checkout_of_an_unknown_name_is_assumed_to_be_a_path():
    assert classify("checkout main").tier == Tier.DESTRUCTIVE  # nobody vouched for it
    assert "path" in label("checkout file.txt").reason


def test_reason_names_the_unrecognised_option():
    assert "`--har`" in label("reset --har HEAD~2").reason


# --- previews ----------------------------------------------------------------

FILES = ("edited.txt", "half.txt", "staged_new.txt", "untracked.txt", "other.txt")


def _git(cwd, *args, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True,
                          text=True, encoding="utf-8").stdout


@pytest.fixture
def repo(template, tmp_path):
    shutil.copytree(template, tmp_path, dirs_exist_ok=True)
    return tmp_path / "repo"


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """main: c1-c2-c3. feature: c1-f1-f2. old: at c3. One file in every dirty state."""
    root = tmp_path_factory.mktemp("template")
    d = root / "repo"
    d.mkdir()
    _git(d, "init", "-q")
    _git(d, "symbolic-ref", "HEAD", "refs/heads/main")
    for key, value in (("user.email", "t@example.com"), ("user.name", "Tester"), ("core.autocrlf", "false")):
        _git(d, "config", key, value)

    def commit(name, text, message):
        (d / name).write_text(text)
        _git(d, "add", name)
        _git(d, "commit", "-qm", message)

    for name in ("edited.txt", "half.txt", "other.txt"):
        (d / name).write_text("v1\n")
    _git(d, "add", ".")
    _git(d, "commit", "-qm", "c1")
    _git(d, "switch", "-qc", "feature")
    commit("f.txt", "f1\n", "f1")
    commit("f.txt", "f2\n", "f2")
    _git(d, "switch", "-q", "main")
    commit("c.txt", "c2\n", "c2")
    commit("c.txt", "c3\n", "c3")
    _git(d, "branch", "old")
    _git(d, "tag", "only-tag", "feature")
    _git(d, "tag", "-d", "only-tag")
    (d / "edited.txt").write_text("unstaged work\n")
    (d / "half.txt").write_text("staged work\n")
    _git(d, "add", "half.txt")
    (d / "staged_new.txt").write_text("new and staged\n")
    _git(d, "add", "staged_new.txt")
    (d / "untracked.txt").write_text("never added\n")

    _git(root, "init", "-q", "--bare", "remote.git")
    _git(d, "remote", "add", "origin", "../remote.git")
    _git(d, "push", "-q", "origin", "main", "feature")
    return root


def _contents(d):
    return {n: (d / n).read_bytes() for n in FILES if (d / n).exists()}


def _reachable(d):
    return set(_git(d, "rev-list", "--all", "HEAD").split())


def _subjects(d, shas):
    return {_git(d, "log", "-1", "--format=%s", sha).strip() for sha in shas}


@pytest.mark.parametrize("cmd", [
    "reset --hard", "reset --hard HEAD", "reset --hard HEAD~1", "reset --hard feature",
    "checkout -- .", "checkout .", "checkout -- edited.txt", "checkout edited.txt",
    "checkout HEAD -- .", "checkout HEAD half.txt", "checkout -f", "checkout -f feature",
    "restore .", "restore edited.txt", "restore --source=HEAD --staged --worktree .",
    "restore --source=HEAD~1 half.txt", "restore half.txt",
    "switch --discard-changes feature", "rm -f edited.txt", "rm -rf .", "rm -f --cached edited.txt",
    "clean -fd", "clean -f -e *.log",
    "branch -D feature", "branch -D feature old", "branch -d old", "branch -D old",
    "branch -f feature main", "branch -f feature feature~1", "branch -M old feature",
    "checkout -f -B feature",
    "update-ref refs/heads/feature main", "update-ref -d refs/heads/feature",
])
def test_preview_lists_exactly_what_is_lost(cmd, repo):
    # Remote-tracking refs would keep every commit reachable.
    _git(repo, "remote", "remove", "origin")
    runner = GitRunner(cwd=str(repo))
    files, commits = _contents(repo), _reachable(repo)

    preview = build_preview(cmd.split(), runner)
    assert preview.certain, preview.render()
    assert (_contents(repo), _reachable(repo)) == (files, commits), "the preview changed something"
    result = runner.run(cmd.split())
    assert result.ok, result.stderr

    after = _contents(repo)
    lost_files = {n for n, text in files.items() if after.get(n) != text and n != "other.txt"}
    lost_commits = _subjects(repo, commits - _reachable(repo))
    text = "\n".join(preview.lines)  # the title repeats the command
    assert {n for n in FILES if n in text} == lost_files, text
    assert {s for s in ("c1", "c2", "c3", "f1", "f2") if f" {s}" in text} >= lost_commits, text
    if not lost_commits and not cmd.startswith("reset"):
        assert "commit(s)" not in text, text


@pytest.mark.parametrize("cmd, expected", [
    ("push --force origin main", {"theirs"}),
    ("push -f origin main", {"theirs"}),
    ("push -uf origin main", {"theirs"}),
    ("push origin +main", {"theirs"}),
    ("push origin +main:main feature", {"theirs"}),
    ("push --force origin feature", set()),
])
def test_force_push_preview_asks_the_remote(cmd, expected, repo, tmp_path):
    # A colleague pushes; we have not fetched, so local tracking refs are stale.
    _git(tmp_path, "clone", "-q", "-b", "main", (tmp_path / "remote.git").as_posix(), "colleague")
    c = tmp_path / "colleague"
    _git(c, "-c", "user.name=C", "-c", "user.email=c@e.com", "commit", "-q", "--allow-empty", "-m", "theirs")
    _git(c, "push", "-q", "origin", "main")
    _git(repo, "commit", "-qm", "ours")
    tip = _git(tmp_path / "remote.git", "rev-parse", "--short", "main").strip()

    text = build_preview(cmd.split(), GitRunner(cwd=str(repo))).render()
    assert ("OVERWRITE" in text) is bool(expected), text
    assert (tip in text) is bool(expected), text
    assert _git(tmp_path / "remote.git", "rev-parse", "--short", "main").strip() == tip


@pytest.mark.parametrize("cmd", ["push origin :feature", "push --delete origin feature", "push -d origin feature"])
def test_remote_branch_deletion_is_previewed(cmd, repo):
    text = build_preview(cmd.split(), GitRunner(cwd=str(repo))).render()
    assert "DELETE" in text and "feature" in text


def test_push_preview_does_not_run_hooks(repo, tmp_path):
    hook = repo / ".git" / "hooks" / "pre-push"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho ran > hook-ran\n")
    hook.chmod(0o755)
    build_preview(["push", "--force", "origin", "main"], GitRunner(cwd=str(repo)))
    assert not (repo / "hook-ran").exists()


@pytest.mark.parametrize("cmd", [
    "reset --har HEAD~1", "reset --hard no-such-ref", "rebase -i HEAD~1", "branch -D no-such-branch",
    "push --force no-such-remote main", "reflog expire --all", "submodule foreach x",
    "filter-branch x", "clean -fd --no-dry-run", "checkout -- no-such-file", "made-up",
])
def test_preview_admits_when_it_does_not_know(cmd, repo):
    preview = build_preview(cmd.split(), GitRunner(cwd=str(repo)))
    assert not preview.certain
    assert "can't tell" in preview.render().lower()


def test_previews_of_other_destructive_commands(repo):
    runner = GitRunner(cwd=str(repo))

    def text(*argv):
        preview = build_preview(list(argv), runner)
        assert preview.certain, preview.render()
        return preview.render()

    assert "c3" in text("commit", "--amend", "-m", "x")
    assert "c2" in text("rebase", "--onto", "feature", "HEAD~2") and "c1" not in text("rebase", "HEAD~2")
    assert "origin/feature" in text("remote", "remove", "origin")
    assert "Tester" in text("config", "--unset", "user.name")
    _git(repo, "tag", "v1")
    assert "v1" in text("tag", "-d", "v1")
    _git(repo, "stash", "-q")
    assert "stash@{0}" in text("stash", "drop") and "edited.txt" in text("stash", "drop")
    assert "stash@{0}" in text("stash", "clear")


@pytest.mark.parametrize("certain, answer, approved", [
    (True, "y", True), (True, "n", False), (False, "y", False), (False, "yes", True), (False, "", False),
])
def test_unknown_consequences_need_yes_in_full(certain, answer, approved, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    confirm = cli.interactive_confirmer(None)
    decision = confirm(ToolCall("run_git", argv=["x"]), label("made-up"), Preview("t", [], certain), None)
    assert decision.approved is approved


@pytest.mark.parametrize("cmd", [
    "worktree remove w", "worktree prune", "sparse-checkout set sub",   # these delete ignored files or HEADs
    "update-index --assume-unchanged edited.txt", "update-index --skip-worktree edited.txt",
])
def test_quiet_ways_to_lose_work_are_destructive(cmd):
    assert label(cmd).tier == Tier.DESTRUCTIVE


def test_clean_twice_forced_also_deletes_nested_repositories(repo):
    _git(repo, "init", "-q", "nested")
    (repo / "nested" / "work.txt").write_text("not in the outer repo\n")
    runner = GitRunner(cwd=str(repo))
    for cmd in ("clean -ffd", "clean -f -f -d", "clean --force -fd"):
        preview = build_preview(cmd.split(), runner)
        assert not preview.certain, preview.render()
    assert "nested" not in "\n".join(build_preview(["clean", "-fd"], runner).lines)
    assert (repo / "nested" / "work.txt").exists()


def test_every_repeated_option_counts(repo):
    (repo / "keep.log").write_text("x")
    cmd = ["clean", "-f", "-e", "untracked.txt", "-e", "*.log"]
    assert "Nothing untracked" in build_preview(cmd, GitRunner(cwd=str(repo))).render()


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
@pytest.mark.parametrize("cmd", ["reset --hard", "checkout -- .", "restore edited.txt", "rm -f edited.txt"])
def test_edits_git_was_told_to_hide_are_not_reported_as_safe(cmd, flag, repo):
    _git(repo, "update-index", flag, "edited.txt")
    assert not build_preview(cmd.split(), GitRunner(cwd=str(repo))).certain


@pytest.mark.parametrize("untracked, tracked", [("thing", "thing/a.txt"), ("thing/mine.txt", "thing")])
def test_untracked_file_in_the_way_of_a_directory(untracked, tracked, repo):
    _git(repo, "stash", "-q")
    (repo / tracked).parent.mkdir(exist_ok=True)
    (repo / tracked).write_text("tracked\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "adds thing")
    _git(repo, "reset", "-q", "--hard", "HEAD~1")
    (repo / untracked).parent.mkdir(exist_ok=True)
    (repo / untracked).write_text("mine\n")
    cmd = ["reset", "--hard", "HEAD@{1}"]
    runner = GitRunner(cwd=str(repo))
    preview = build_preview(cmd, runner)
    runner.run(cmd)
    survived = (repo / untracked).is_file() and (repo / untracked).read_text() == "mine\n"
    assert survived or untracked in "\n".join(preview.lines), preview.render()


@pytest.mark.parametrize("cmd", ["rebase --skip", "rebase --abort"])
def test_leaving_a_rebase_step_lists_the_edits_it_discards(cmd, repo):
    # Found by running random commands: --skip also does a hard reset.
    _git(repo, "stash", "-q")
    _git(repo, "switch", "-q", "feature")
    (repo / "c.txt").write_text("clashes with main\n")
    _git(repo, "add", "c.txt")
    _git(repo, "commit", "-qm", "clash")
    _git(repo, "rebase", "main", check=False)
    (repo / "edited.txt").write_text("not saved anywhere\n")
    runner = GitRunner(cwd=str(repo))
    preview = build_preview(cmd.split(), runner)
    assert runner.run(cmd.split()).ok
    assert "not saved" not in (repo / "edited.txt").read_text()
    assert preview.certain and "edited.txt" in "\n".join(preview.lines), preview.render()
