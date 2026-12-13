"""The log must not end up in a commit, nor hold credentials."""

import os
import subprocess

import pytest

from gitguard import cli
from gitguard.transcript import redact


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _all_files(root):
    return [os.path.join(folder, name) for folder, _, names in os.walk(root) for name in names]


def test_log_is_never_staged_and_can_be_replayed(repo, tmp_path, monkeypatch, capsys):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (repo / "sub").mkdir()
    for folder, where in ((repo, "."), (elsewhere, str(repo)), (repo / "sub", ".")):
        monkeypatch.chdir(folder)
        assert cli.main(["--offline", "--yes", "--repo", where, "stage everything"]) == 0
    assert "log" not in _git(repo, "status", "--porcelain", "--ignored", "-uall")
    assert not os.listdir(elsewhere)

    capsys.readouterr()
    monkeypatch.chdir(elsewhere)
    assert cli.main(["--repo", str(repo), "replay"]) == 0
    assert capsys.readouterr().out.count("> stage everything") == 3


def test_worktrees_share_the_log_of_their_repository(repo, tmp_path, capsys):
    _git(repo, "worktree", "add", "-q", "../second")
    cli.main(["--offline", "--repo", str(tmp_path / "second"), "list branches"])
    assert not _git(tmp_path / "second", "status", "--porcelain", "--ignored", "-uall")
    capsys.readouterr()
    cli.main(["--repo", str(repo), "replay"])
    assert "> list branches" in capsys.readouterr().out


def test_credentials_are_not_written_to_the_log(repo):
    _git(repo, "config", "branch.main.remote", "https://me:s3cret@example.com/x.git")
    # Long enough for the 500-character cut to fall inside the second token.
    for i in range(6):
        _git(repo, "remote", "add", f"r{i}", f"https://s3cret{'s3cret' * i}@example.com/x.git")
    from gitguard.agent import Agent, always_no
    from gitguard.gitcmd import GitRunner
    from gitguard.planner.base import ToolCall
    from gitguard.transcript import Transcript

    class Planner:
        name = "p"

        def next_action(self, goal, history, state=None):
            if not history:
                return ToolCall("run_git", argv=["remote", "-v"], rationale="uses https://s3cret@example.com")
            if len(history) == 1:
                return ToolCall("run_git", argv=["push", "https://me:s3cret@example.com/x.git"])
            return ToolCall("done", summary="see https://me:s3cret@example.com")

    result = Agent(Planner(), GitRunner(cwd=str(repo)), always_no).run("x")
    path = repo / ".git" / "log"
    Transcript(str(path)).write(cli._record("push to https://me:s3cret@example.com", "p", "", result))
    text = path.read_text()
    assert "example.com" in text and "s3cret" not in text


@pytest.mark.parametrize("text, expected", [
    ("https://user:pass@host/x", "https://***@host/x"),
    ("https://ghp_abc@host/x and http://a@b:c@host", "https://***@host/x and http://***@host"),
    ("http.extraheader=AUTHORIZATION: basic eDp5", "http.extraheader=AUTHORIZATION: ***"),
    # nothing secret in these
    ("git@github.com:me/x.git", None), ("ssh://git@github.com/me/x.git", None),
    ("https://host/a@b", None), ("me@example.com fixed https://host", None),
])
def test_redact(text, expected):
    assert redact(text) == (expected or text)
