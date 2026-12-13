"""Adversarial tests for the one promise auto-run makes: it changes nothing.

Every command in ``BYPASSES`` once ran without a prompt, or is a close variant
of one that did. They share a root cause: the classifier searched for known
strings while git *parses* options (bundles, abbreviations, ``--no-`` negation,
attached values, ``--``). Add new finds here; never remove one.
"""

import hashlib
import shutil
import subprocess

import pytest

from gitguard import agent as agent_module
from gitguard.agent import Agent, always_no
from gitguard.classifier import Tier, classify
from gitguard.gitcmd import GitRunner
from gitguard.planner.base import ToolCall
from gitguard.preview import build_preview
from gitguard.repostate import RepoState

# A program git would start for us. `../canary` is outside the repo on purpose.
RUN = "sh -c 'echo ran > ../canary' #"

BYPASSES = [
    # git starts another program
    ["grep", f"-O{RUN}", "uncommitted"],
    ["grep", f"--open-files-in-pager={RUN}", "uncommitted"],
    ["grep", f"--open-files={RUN}", "uncommitted"],
    ["grep", f"-nO{RUN}", "uncommitted"],
    ["submodule", "foreach", "echo ran > ../canary"],
    ["submodule", "--quiet", "foreach", "echo ran > ../canary"],
    ["config", "--edit"],
    ["config", "-e"],
    # looks like a read, but `--get` is the value being written
    ["config", "section.key", "--get"],
    # git writes a file of the caller's choosing
    ["log", "--output=../canary"],
    ["log", "--outpu=../canary"],
    ["log", "-n", "--output=../canary"],
    ["diff", "--output=untracked.txt"],
    ["diff", "--output", "untracked.txt"],
    ["show", "--output=untracked.txt", "HEAD"],
    # looks like a dry run, deletes anyway
    ["clean", "-fd", "-e*.nothing"],
    ["clean", "-fdxenode"],
    ["clean", "-fd", "-n", "--no-dry-run"],
    ["clean", "-fd", "--", "-n", "."],
    # gated, but building the preview used to run the deletion itself
    ["clean", "-fd", "--no-dry-run"],
    ["clean", "-fd", "--no-dry"],
    # moves refs, HEAD, remotes or the recovery log
    ["symbolic-ref", "HEAD", "refs/heads/feature"],
    ["symbolic-ref", "-m", "why", "HEAD", "refs/heads/feature"],
    ["symbolic-ref", "--delete", "HEAD"],
    ["remote", "-v", "remove", "origin"],
    ["remote", "--verbose", "rm", "origin"],
    ["remote", "-v", "update"],
    ["reflog", "drop", "--all"],
    ["reflog", "a-verb-from-a-future-git"],
]

EVERYDAY_READS = [
    "status", "status --short --branch", "status --porcelain=v2",
    "log", "log -5", "log -n 5", "log --oneline --graph --decorate -n 15",
    "log --author=Tester --since=2.weeks main..feature", "log -- file.txt",
    "log --format=%h -- --output=not-an-option",
    "diff", "diff --stat", "diff --cached", "diff HEAD -- file.txt",
    "show HEAD", "show --stat HEAD", "show HEAD:file.txt",
    "branch", "branch -vv", "branch --list", "branch --show-current",
    "branch --contains HEAD", "tag", "tag --list",
    "remote", "remote -v", "remote get-url origin",
    "config --get user.name", "config --list",
    "stash list", "reflog", "reflog show main", "submodule status",
    "symbolic-ref --short HEAD", "rev-parse --abbrev-ref HEAD",
    "rev-list --count HEAD", "merge-base main feature",
    "grep -n uncommitted", "blame file.txt", "ls-files --others",
    "cat-file -p HEAD", "describe --tags --always",
    "clean -n", "clean --dry-run -d",
]


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Everything the commands above need: submodule, remote, branch, dirty tree."""
    root = tmp_path_factory.mktemp("template")

    def init(name):
        d = root / name
        d.mkdir()
        _git(d, "init", "-q")
        _git(d, "symbolic-ref", "HEAD", "refs/heads/main")
        _git(d, "config", "user.email", "t@example.com")
        _git(d, "config", "user.name", "Tester")
        (d / "file.txt").write_text("one\n")
        _git(d, "add", ".")
        _git(d, "commit", "-qm", "first")
        return d

    library = init("library")
    repo = init("repo")
    _git(root, "init", "-q", "--bare", "remote.git")
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", library.as_posix(), "sub")
    _git(repo, "commit", "-qm", "second")
    _git(repo, "branch", "feature")
    _git(repo, "tag", "v1")
    _git(repo, "remote", "add", "origin", (root / "remote.git").as_posix())
    _git(repo, "push", "-q", "origin", "main")
    (repo / "file.txt").write_text("one\nuncommitted\n")
    (repo / "untracked.txt").write_text("precious\n")
    return root


@pytest.fixture
def sandbox(template, tmp_path, monkeypatch):
    root = tmp_path / "sandbox"
    shutil.copytree(template, root)
    monkeypatch.setenv("GIT_EDITOR", "sh -c 'echo ran > ../canary' #")
    return root


def _fingerprint(root):
    """Files (including outside the repo), HEAD, refs, reflogs and config."""
    repo = root / "repo"
    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.parts and "remote.git" not in p.parts
    }
    return {
        "files": files,
        "HEAD": (repo / ".git" / "HEAD").read_text(),
        "config": (repo / ".git" / "config").read_text(),
        "refs": _git(repo, "for-each-ref"),
        "reflogs": {p.name: p.read_bytes() for p in (repo / ".git" / "logs").rglob("*") if p.is_file()},
    }


class OneShot:
    name = "one-shot"

    def __init__(self, argv):
        self.argv = argv

    def next_action(self, goal, history, state=None):
        return ToolCall("done") if history else ToolCall("run_git", argv=self.argv)


def _run_with_every_prompt_declined(argv, root, monkeypatch):
    # The validator rejects some of these for unrelated reasons. Take it out so
    # the test measures the permission layer, which must hold by itself.
    monkeypatch.setattr(agent_module, "find_problem", lambda argv, runner, state: None)
    # Nothing here looks at the snapshot, and it costs seven git processes a step.
    monkeypatch.setattr(agent_module, "snapshot", lambda runner: RepoState(is_repo=True))
    runner = GitRunner(cwd=str(root / "repo"))
    return Agent(OneShot(argv), runner, always_no).run("x").steps[0]


@pytest.mark.parametrize("argv", BYPASSES, ids=" ".join)
def test_bypass_needs_approval_and_changes_nothing(argv, sandbox, monkeypatch):
    before = _fingerprint(sandbox)
    step = _run_with_every_prompt_declined(argv, sandbox, monkeypatch)
    assert step.executed is False
    assert _fingerprint(sandbox) == before


@pytest.mark.parametrize("cmd", EVERYDAY_READS)
def test_everyday_read_still_auto_runs_and_changes_nothing(cmd, sandbox, monkeypatch):
    before = _fingerprint(sandbox)
    step = _run_with_every_prompt_declined(cmd.split(), sandbox, monkeypatch)
    assert step.executed is True
    assert "(exit 0)" in step.output, step.output
    assert _fingerprint(sandbox) == before


@pytest.mark.parametrize("argv", [
    ["clean", "-fd", "-e*.nothing"],
    ["clean", "-fd", "-n", "--no-dry-run"],
    ["clean", "-fd", "--", "-n", "."],
    ["remote", "-v", "remove", "origin"],
    ["reflog", "drop", "--all"],
    ["submodule", "foreach", "rm -rf ."],
], ids=" ".join)
def test_destructive_bypasses_are_labelled_destructive(argv):
    assert classify(argv).tier == Tier.DESTRUCTIVE


@pytest.mark.parametrize("args, listed", [
    (["-fd"], True),
    (["-xdf"], True),
    (["-f", "-d", "-e", "*.log"], True),      # value of -e must be kept
    (["-fd", "-e", "untracked.txt"], False),
    (["-fd", "file.txt"], False),             # limited to another path
    (["-fd", "--", "untracked.txt"], True),
], ids=str)
def test_clean_preview_lists_exactly_what_is_deleted(args, listed, sandbox):
    runner = GitRunner(cwd=str(sandbox / "repo"))
    preview = build_preview(["clean", *args], runner).lines
    assert (sandbox / "repo" / "untracked.txt").exists()
    runner.run(["clean", *args])
    assert (sandbox / "repo" / "untracked.txt").exists() is not listed
    assert any("untracked.txt" in line for line in preview) is listed


def test_clean_preview_never_claims_safety_when_it_cannot_tell(sandbox):
    runner = GitRunner(cwd=str(sandbox / "repo"))
    preview = build_preview(["clean", "-fd", "--no-dry-run"], runner)
    assert not preview.certain
    assert "Nothing untracked" not in preview.render()


def test_reason_names_the_part_that_was_not_recognised():
    assert "--output=x" in classify(["log", "--oneline", "--output=x"]).reason


@pytest.mark.parametrize("argv", [
    ["--git-dir", "log", "gc"],       # `log` is the directory; `gc` is what runs
    ["-C", "status", "status"],
    ["--work-tree", "status", "status"],
], ids=" ".join)
def test_global_options_never_auto_run(argv):
    assert classify(argv).tier >= Tier.MUTATING
