"""Git speaks UTF-8; a Windows console or a redirected stdout may not."""

import os
import subprocess
import sys

from gitguard.gitcmd import GitRunner

MESSAGE = "fix “café” 🎉"


def _commit(repo):
    (repo / "message").write_text(MESSAGE, encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-F", "message"], cwd=repo, check=True)


def test_git_output_is_read_as_utf8(repo):
    _commit(repo)
    assert MESSAGE in GitRunner(cwd=str(repo)).run(["log", "-1", "--format=%s"]).stdout


def test_output_that_is_not_utf8_is_still_readable(repo):
    (repo / "latin.txt").write_bytes(b"caf\xe9\n")
    subprocess.run(["git", "add", "latin.txt"], cwd=repo, check=True)
    assert "caf" in GitRunner(cwd=str(repo)).run(["diff", "--cached"]).stdout


def test_cli_survives_a_stdout_that_cannot_show_every_character(repo, tmp_path):
    _commit(repo)
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    res = subprocess.run(
        [sys.executable, "-m", "gitguard", "--offline", "--repo", str(repo),
         "--transcript", str(tmp_path / "log"), "undo the last commit and discard the changes"],
        env=env, stdin=subprocess.DEVNULL, capture_output=True)
    out = res.stdout.decode("cp1252")
    assert res.returncode == 0, res.stderr.decode(errors="replace")
    assert "reset --hard" in out and "café" in out
