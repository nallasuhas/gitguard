"""The validator may reject a command only if git would certainly refuse it.

A wrong rejection is worse than none: the planner is told that a correct command
is impossible. So the rejected commands here are also run for real, to check that
git agrees.
"""

import subprocess

import pytest

from gitguard import cli
from gitguard.agent import Agent, Decision, always_yes
from gitguard.gitcmd import GitRunner
from gitguard.planner.base import ToolCall
from gitguard.repostate import snapshot
from gitguard.validator import find_problem


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """On main, with branches feature, 5 and (only on the remote) theirs. Nothing here changes it."""
    root = tmp_path_factory.mktemp("validator")
    d = root / "repo"
    _git(root, "init", "-q", "--bare", "remote.git")
    _git(root, "init", "-q", "repo")
    _git(d, "symbolic-ref", "HEAD", "refs/heads/main")
    for key, value in (("user.email", "t@example.com"), ("user.name", "T"), ("alias.lg", "log --oneline")):
        _git(d, "config", key, value)
    (d / "file.txt").write_text("one\n")
    _git(d, "add", ".")
    _git(d, "commit", "-qm", "first")
    _git(d, "commit", "-q", "--allow-empty", "-m", "second")
    _git(d, "branch", "feature", "HEAD~1")
    _git(d, "branch", "theirs")
    _git(d, "tag", "v1")
    _git(d, "remote", "add", "origin", "../remote.git")
    _git(d, "push", "-q", "origin", "main", "theirs")
    _git(d, "branch", "-D", "theirs")
    return d


def problem(argv, repo):
    runner = GitRunner(cwd=str(repo))
    return find_problem(argv if isinstance(argv, list) else argv.split(), runner, snapshot(runner))


@pytest.mark.parametrize("argv", [
    "status --short", "log --oneline -n 5", "log --oneline --graph --decorate -n 15", "log -5",
    "log --author T", "log main..feature", "log -- file.txt", "diff file.txt", "diff HEAD -- file.txt",
    "diff main feature", "show HEAD:file.txt", "blame file.txt", "rev-parse --abbrev-ref HEAD",
    "branch --contains HEAD", "branch --list feat*", "branch new", "branch -m feature renamed",
    "branch -d feature", "branch -D feature", "branch -d -r origin/theirs",
    "tag v2.0", "tag -a v2.0 -m release", "tag -d v1",
    "switch feature", "switch theirs", "switch -", "switch -c new", "switch -c new main",
    "switch --detach HEAD~1", "switch -d v1",
    "checkout feature", "checkout theirs", "checkout -b new", "checkout -- file.txt", "checkout file.txt",
    "reset HEAD file.txt", "reset --hard HEAD~1", "restore file.txt", "add file.txt", ["commit", "-m", "two words"],
    "push origin main", "push -u origin main", "push origin main:release", "push origin :theirs",
    "pull origin main", "fetch origin main", "stash push -m wip",
    "merge feature", ["merge", "feature", "-m", "a message"], "merge origin/main", "merge --continue", "merge --abort",
    "rebase feature", "rebase --onto feature HEAD~1", "rebase --abort", "rebase -i HEAD~1",
    "cherry-pick feature", "cherry-pick feature..main", "cherry-pick --abort", "revert HEAD", "revert --no-edit HEAD~1",
    "lg", "stage file.txt",        # an alias, and a command that `git help -a` leaves out
], ids=str)
def test_valid_commands_pass(argv, repo):
    assert problem(argv, repo) is None


@pytest.mark.parametrize("cmd, names", [
    ("switch ghost", "ghost"), ("switch v1", "v1"),          # `switch` wants a branch, not a tag
    ("switch --detach ghost", "ghost"),
    ("merge ghost", "ghost"), ("merge --no-ff ghost", "ghost"),
    ("rebase ghost", "ghost"), ("rebase --onto ghost HEAD~1", "ghost"),
    ("cherry-pick ghost", "ghost"), ("revert ghost", "ghost"),
    ("branch -d ghost", "ghost"), ("branch -D feature ghost", "ghost"), ("branch -d theirs", "theirs"),
    ("frobnicate now", "frobnicate"), ("filter-repo-typo x", "filter-repo-typo"),
])
def test_rejects_what_git_would_refuse(cmd, names, repo, tmp_path):
    assert names in problem(cmd, repo)
    copy = tmp_path / "copy"
    _git(tmp_path, "clone", "-q", "--no-local", repo.as_posix(), "copy")  # only `repo`'s local branches
    _git(copy, "branch", "feature", "origin/feature")
    assert not GitRunner(cwd=str(copy)).run(cmd.split()).ok


def test_unknown_branch_message_offers_the_real_ones(repo):
    text = problem("switch faeture", repo)
    assert "feature" in text and "main" in text


def test_switching_to_the_current_branch_is_pointless(repo):
    assert "already on" in problem("switch main", repo).lower()
    assert "already on" in problem("checkout main", repo).lower()


def test_options_before_the_subcommand_get_a_useful_hint(repo):
    assert "subcommand" in problem("--no-pager log", repo)


class Recorder:
    """Proposes a misspelt branch, then corrects itself if told what went wrong."""
    name = "recorder"

    def __init__(self):
        self.told = []

    def next_action(self, goal, history, state=None):
        if not history:
            return ToolCall("run_git", argv=["switch", "faeture"])
        self.told.append(history[-1].denied_reason)
        if len(history) == 1:
            return ToolCall("run_git", argv=["switch", "feature"])
        return ToolCall("done", summary="ok")


def test_planner_is_told_why_and_user_is_not_asked(repo):
    asked, planner, events = [], Recorder(), []

    def confirm(call, cls, preview, state):
        asked.append(call.argv)
        return Decision(False, "declined by user")

    result = Agent(planner, GitRunner(cwd=str(repo)), confirm,
                   on_event=lambda kind, data: events.append(kind)).run("go to feature")
    assert "faeture" in planner.told[0] and "feature" in planner.told[0]
    assert asked == [["switch", "feature"]]
    assert [s.executed for s in result.steps] == [False, False]
    assert "rejected" in events


# --- the README's own commands ------------------------------------------------

@pytest.mark.parametrize("goal, expected", [
    ("show me the recent history", "second"),
    ("what changed in my working tree?", "diff --stat"),
    ("list branches", "feature"),
])
def test_readme_goals_work_from_the_command_line(goal, expected, repo, tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    code = cli.main(["--offline", "--repo", str(repo), "--transcript", str(log), goal])
    out = capsys.readouterr().out
    assert code == 0 and expected in out and "[done]" in out, out


def test_rejected_command_is_explained_logged_and_replayable(repo, tmp_path, capsys):
    log = str(tmp_path / "log.jsonl")
    cli.main(["--offline", "--repo", str(repo), "--transcript", log, "switch to branch ghost"])
    out = capsys.readouterr().out
    assert "git switch ghost" in out and "no branch" in out.lower(), out
    assert cli.main(["--transcript", log, "replay"]) == 0
    assert "git switch ghost" in capsys.readouterr().out


def test_a_halted_run_does_not_exit_zero(repo, tmp_path):
    code = cli.main(["--offline", "--repo", str(repo), "--transcript", str(tmp_path / "log"),
                     "--max-steps", "1", "what changed in my working tree?"])
    assert code == 1


class Script:
    name = "script"

    def __init__(self, *commands):
        self.commands = commands

    def next_action(self, goal, history, state=None):
        if len(history) < len(self.commands):
            return ToolCall("run_git", argv=self.commands[len(history)].split())
        return ToolCall("done", summary="ok")


def test_a_rejected_command_may_work_later(runner):
    result = Agent(Script("switch new", "branch new", "switch new"), runner, always_yes).run("x")
    assert [s.executed for s in result.steps] == [False, True, True]


def test_repeating_an_impossible_command_halts(runner):
    result = Agent(Script(*["switch ghost"] * 10), runner, always_yes).run("x")
    assert "stuck" in result.halted_reason and len(result.steps) == 3
