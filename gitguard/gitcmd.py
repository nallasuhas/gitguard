"""Thin, safe wrapper around invoking the real `git` binary.

We never build a shell string -- commands are always an argv list passed to
``subprocess.run`` with ``shell=False``, so there is no shell-injection surface
even though the arguments originate from a language model. A wall-clock timeout
bounds every call so a pager or a prompt can't hang the agent.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GitResult:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def summary(self, max_chars: int = 4000) -> str:
        """Compact stdout+stderr for feeding back to the model."""
        body = self.stdout
        if self.stderr.strip():
            body = f"{body}\n[stderr]\n{self.stderr}" if body.strip() else self.stderr
        body = body.strip()
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n… ({len(body) - max_chars} more chars truncated)"
        head = f"$ git {' '.join(self.argv)}\n(exit {self.returncode}"
        head += ", timed out)" if self.timed_out else ")"
        return f"{head}\n{body}" if body else head


# Settings under which git starts a program. Subsections are case-sensitive and
# the repository picks them (`filter.<anything>.clean`), hence patterns.
_LOCAL_PROGRAM = re.compile(
    r"(filter)\..+\.(clean|smudge|process)|(diff)\..+\.(command|textconv)|(merge)\..+\.driver"
    r"|diff\.external|core\.(fsmonitor|hookspath|editor|pager)|sequence\.editor|gpg\.(.+\.)?program", re.S)
#: The ones used to reach a remote.
_TRANSPORT_PROGRAM = re.compile(
    r"(remote)\..+\.(uploadpack|receivepack|vcs)|(credential)\.(.+\.)?helper|(protocol)\.(.+\.)?allow"
    r"|core\.(sshcommand|gitproxy|askpass|alternaterefscommand)|(http)\.(.+\.)?cookiefile", re.S)

# For commands nobody approved. Options placed right after the subcommand:
_QUIET_OPTIONS = {
    "diff": ["--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty"],
    "log": ["--no-ext-diff", "--no-textconv"],
    "show": ["--no-ext-diff", "--no-textconv"],
    "blame": ["--no-textconv"],
    # A dirty submodule is examined by a git running under the submodule's config.
    "status": ["--ignore-submodules=dirty"],
}
# ... and settings that replace the repository's.
_QUIET_CONFIG = {
    "core.fsmonitor": "",
    "core.hooksPath": "/dev/null",     # git for Windows understands this too
    "diff.submodule": "short",
    "status.submoduleSummary": "false",
    "log.showSignature": "false",
}
_DEFAULT_GPG = {"gpg.x509.program": "gpgsm", "gpg.ssh.program": "ssh-keygen"}


def describe_setting(key: str) -> str:
    """``key`` without the part the repository chose, which is untrusted text."""
    first, _, rest = key.partition(".")
    middle, dot, last = rest.rpartition(".")
    return f"{first}.*.{last}" if dot else key


def _find_git() -> str:
    """Full path of git, from PATH only.

    Given a bare "git", Windows looks in the *current folder* first, and a
    ``git.exe`` there arrives with an ordinary clone. ``shutil.which`` does the same.
    """
    name = "git.exe" if os.name == "nt" else "git"
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        path = os.path.join(folder, name)
        if os.path.isabs(folder) and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(name)


class GitRunner:
    """Runs git in a fixed working directory.

    Set ``cwd`` to a scratch clone for demos/CI so nothing touches real work.

    A repository's config and hooks can name programs that git starts even for
    ``git status``. Those must not run until the user has approved something, so
    by default they are switched off. ``approved=True`` runs git as usual.
    """

    def __init__(self, cwd: str | None = None, timeout: float = 30.0):
        self.cwd = cwd or os.getcwd()
        self.timeout = timeout
        self._own_programs: list[str] | None = None

    def own_programs(self) -> list[str]:
        """Settings in the repository's own config that name a program."""
        if self._own_programs is None:
            # -z, because values may contain newlines. Follows include.path.
            res = self._run(["config", "--list", "--show-scope", "-z"], {}, {})
            fields = res.stdout.split("\0")[:-1]
            scopes, entries = fields[::2], fields[1::2]
            if not res.ok:  # git before 2.26 can't tell whose setting it is
                entries = self._run(["config", "--list", "-z"], {}, {}).stdout.split("\0")[:-1]
                scopes = ["local"] * len(entries)
            self._own_programs = []
            for scope, entry in zip(scopes, entries):
                key, _, value = entry.partition("\n")
                program = _LOCAL_PROGRAM.fullmatch(key) or _TRANSPORT_PROGRAM.fullmatch(key)
                if scope in ("local", "worktree") and program and value not in ("", "true", "false"):
                    self._own_programs.append(key)
        return self._own_programs

    def own_transport(self) -> list[str]:
        return [key for key in self.own_programs() if _TRANSPORT_PROGRAM.fullmatch(key)]

    def run(self, argv: list[str], approved: bool = False) -> GitResult:
        # Strip a leading "git" if the caller included it; we add our own.
        args = list(argv)
        if args and args[0] == "git":
            args = args[1:]
        if approved:
            self._own_programs = None  # the command may change the config
            return self._run(args, {}, {})

        config, env = dict(_QUIET_CONFIG), {"GIT_OPTIONAL_LOCKS": "0"}
        for key in self.own_programs():
            if "=" in key or "\ufffd" in key:
                return GitResult(args, 126, "", "GitGuard can't safely switch off a program named in .git/config")
            if key.startswith("filter."):
                config[key] = ""
                config[key.rpartition(".")[0] + ".required"] = "false"
            elif key.startswith("gpg."):
                config[key] = _DEFAULT_GPG.get(key, "gpg")
        if self.own_transport():
            env["GIT_NO_LAZY_FETCH"] = "1"  # a partial clone would contact the remote
        options = _QUIET_OPTIONS.get(args[0], []) if args else []
        return self._run(args[:1] + options + args[1:], config, env, shown_as=args)

    def _run(self, args: list[str], config: dict[str, str], extra_env: dict[str, str],
             shown_as: list[str] | None = None) -> GitResult:
        shown_as = args if shown_as is None else shown_as
        # `-c core.pager=cat` and friends keep git from paging or prompting,
        # which would otherwise block a non-interactive subprocess.
        full = ["-c", "core.pager=cat", "-c", "color.ui=never"]
        for key, value in config.items():
            full += ["-c", f"{key}={value}"]
        env = {**os.environ, **extra_env}
        env["GIT_PAGER"] = "cat"
        env["GIT_TERMINAL_PROMPT"] = "0"  # never block on a credential prompt
        try:
            proc = subprocess.run(
                [_find_git(), *full, *args],
                cwd=self.cwd,
                env=env,
                capture_output=True,
                # Not the locale's encoding, which on Windows can't decode git's output.
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return GitResult(
                argv=shown_as,
                returncode=124,
                stdout=exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                stderr=exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                timed_out=True,
            )
        except FileNotFoundError:
            return GitResult(shown_as, 127, "", "git executable not found on PATH")
        return GitResult(shown_as, proc.returncode, proc.stdout, proc.stderr)

    def is_commit(self, name: str) -> bool:
        """Whether ``name`` is an existing branch, tag or commit.

        Names containing ``:`` are refused: ``:/`` is both a valid revision (a
        message search) and the path of the whole repository.
        """
        if not re.fullmatch(r"[\w@][\w./@{}^~+=,#-]*", name):
            return False
        return self.run(["rev-parse", "--verify", "--quiet", f"{name}^{{commit}}"]).ok

    def is_repo(self) -> bool:
        return self.run(["rev-parse", "--is-inside-work-tree"]).stdout.strip() == "true"
