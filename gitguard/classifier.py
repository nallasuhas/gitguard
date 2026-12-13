"""Git command permission classifier.

This is the heart of GitGuard's safety model. Every git command the agent
wants to run is classified into one of three tiers:

    READ_ONLY   -- observes the repo, changes nothing. Auto-run, no prompt.
    MUTATING    -- changes the repo but is recoverable (a commit, a branch
                   create, a staged file). Runs behind a yes/no confirmation.
    DESTRUCTIVE -- can lose work or rewrite shared history irreversibly
                   (force-push, hard reset, `clean -fd`, branch delete,
                   rebase). Gated with a preview of exactly what changes.

The classification is *flag-aware*: `git branch` lists (read-only), `git branch
new-feature` creates (mutating), `git branch -D old` deletes (destructive). The
same subcommand can land in any tier depending on its arguments, so the rules
below inspect the whole argument vector, not just the subcommand.

Design note: when a command is ambiguous or unrecognized we fail *safe*. The
rules below can only raise the alarm. The two calmer tiers must also be
confirmed by :mod:`policy`, which accepts a command only if it recognizes every
flag in it, so an unknown subcommand, verb or flag is DESTRUCTIVE. It is always
acceptable to over-warn; it is never acceptable to call something safe because
we did not understand it.
"""

from __future__ import annotations

import enum
import shlex
from dataclasses import dataclass
from typing import Callable

from .policy import (
    READ_RULES, RECOVERABLE_RULES, is_harmless_setting, why_not_read_only, why_not_recoverable)


class Tier(enum.IntEnum):
    """Permission tiers, ordered least -> most dangerous.

    Ordering matters: when several rules match a command we keep the *highest*
    tier (escalate, never de-escalate).
    """

    READ_ONLY = 0
    MUTATING = 1
    DESTRUCTIVE = 2

    @property
    def label(self) -> str:
        return {
            Tier.READ_ONLY: "read-only",
            Tier.MUTATING: "mutating",
            Tier.DESTRUCTIVE: "destructive",
        }[self]


@dataclass(frozen=True)
class Classification:
    """The result of classifying one git invocation."""

    tier: Tier
    reason: str
    #: Whether the command reaches the network (fetch/push/clone/ls-remote).
    #: Surfaced separately because a network op can be slow or leak, even when
    #: it is otherwise read-only or merely mutating.
    touches_network: bool = False

    @property
    def auto_runnable(self) -> bool:
        return self.tier == Tier.READ_ONLY


_NETWORK_SUBCOMMANDS = {"fetch", "pull", "push", "clone", "ls-remote", "remote"}


def _nobody_vouches(name: str) -> bool:
    return False


def classify(command: list[str] | str,
             is_commit: Callable[[str], bool] = _nobody_vouches) -> Classification:
    """Classify a git command.

    Accepts either an argv list (``["git", "status"]`` or ``["status"]``) or a
    raw string (``"git status --short"``). A leading ``git`` token is optional
    and stripped.

    ``is_commit`` says whether a name is an existing branch, tag or commit. Only
    the repository can tell ``git checkout main`` (switches) from ``git checkout
    notes.txt`` (discards edits), so without it ``checkout X`` is DESTRUCTIVE.
    """
    argv = _normalize(command)
    if not argv:
        return Classification(Tier.READ_ONLY, "empty command", False)

    cls = _classify_by_pattern(argv, is_commit)
    if cls.tier == Tier.DESTRUCTIVE:
        return cls
    if cls.tier == Tier.READ_ONLY and why_not_read_only(argv) is None:
        return cls
    problem = why_not_recoverable(argv)
    if problem is None:
        reason = cls.reason if cls.tier == Tier.MUTATING else _recoverable_reason(argv[0])
        return Classification(Tier.MUTATING, reason, cls.touches_network)
    if argv[0] in READ_RULES and argv[0] not in RECOVERABLE_RULES:
        problem = why_not_read_only(argv)
    return Classification(
        Tier.DESTRUCTIVE, f"treated as destructive because {problem}", cls.touches_network)


def _recoverable_reason(sub: str) -> str:
    return f"`git {sub}` changes the repo but is recoverable"


def _classify_by_pattern(argv: list[str], is_commit: Callable[[str], bool]) -> Classification:
    """Best-effort tier and reason from known subcommands and flags.

    Its DESTRUCTIVE verdicts are final; :func:`classify` double-checks the rest.
    """
    sub = argv[0]
    rest = argv[1:]
    network = sub in _NETWORK_SUBCOMMANDS

    dispatch = {
        "branch": _classify_branch,
        "tag": _classify_tag,
        "remote": _classify_remote,
        "config": _classify_config,
        "stash": _classify_stash,
        "reset": _classify_reset,
        "clean": _classify_clean,
        "push": _classify_push,
        "pull": _classify_pull,
        "commit": _classify_commit,
        "rebase": _classify_rebase,
        "merge": _classify_sequence,
        "cherry-pick": _classify_sequence,
        "revert": _classify_sequence,
        "am": _classify_sequence,
        "checkout": lambda r: _classify_checkout(r, is_commit),
        "restore": _classify_restore,
        "switch": _classify_switch,
        "rm": _classify_rm,
        "gc": _classify_gc,
        "update-ref": _classify_update_ref,
        "filter-branch": lambda r: Classification(
            Tier.DESTRUCTIVE, "rewrites history across the whole repo", False),
        "filter-repo": lambda r: Classification(
            Tier.DESTRUCTIVE, "rewrites history across the whole repo", False),
        "prune": lambda r: Classification(
            Tier.DESTRUCTIVE, "deletes unreachable objects (lost commits unrecoverable)", False),
        "read-tree": lambda r: Classification(
            Tier.DESTRUCTIVE, "overwrites the index, and with -u the working tree", False),
        "checkout-index": lambda r: Classification(
            Tier.DESTRUCTIVE, "copies the index over working-tree files", False),
        "replace": _classify_replace,
        "reflog": _classify_reflog,
        "init": lambda r: Classification(Tier.MUTATING, "initializes a repository", False),
        "clone": lambda r: Classification(Tier.MUTATING, "clones a repository", True),
        "bisect": _classify_bisect,
        "submodule": _classify_submodule,
    }

    if sub in dispatch:
        return dispatch[sub](rest)

    if sub in READ_RULES:
        return Classification(Tier.READ_ONLY, f"`git {sub}` only reads repository state", network)

    return Classification(Tier.MUTATING, _recoverable_reason(sub), network)


# --- Per-subcommand rules ----------------------------------------------------

def _has(rest: list[str], *flags: str) -> bool:
    return any(a in flags for a in rest)


def _short_flag_has(rest: list[str], letter: str) -> bool:
    """True if any bundled short-flag token contains ``letter`` (e.g. 'f' in
    ``-xdf``). Ignores long options (``--force``) and non-flags."""
    for a in rest:
        if a.startswith("-") and not a.startswith("--") and letter in a[1:]:
            return True
    return False


def _positional(rest: list[str]) -> list[str]:
    """Return non-flag arguments (crude: anything not starting with '-')."""
    out = []
    for a in rest:
        if a == "--":
            continue
        if not a.startswith("-"):
            out.append(a)
    return out


def _classify_branch(rest: list[str]) -> Classification:
    if _has(rest, "--delete") or _short_flag_has(rest, "d") or _short_flag_has(rest, "D"):
        return Classification(Tier.DESTRUCTIVE, "deletes a branch ref", False)
    if _has(rest, "--force") or any(_short_flag_has(rest, letter) for letter in "fMC"):
        return Classification(Tier.DESTRUCTIVE, "moves or overwrites an existing branch", False)
    if _has(rest, "--list", "-l"):
        return Classification(Tier.READ_ONLY, "lists branches", False)
    if _has(rest, "-m", "--move", "-c", "--copy"):
        return Classification(Tier.MUTATING, "renames/copies a branch", False)
    if _has(rest, "--set-upstream-to", "-u", "--unset-upstream"):
        return Classification(Tier.MUTATING, "changes branch configuration", False)
    if _has(rest, "--contains", "--no-contains", "--merged", "--no-merged", "--points-at"):
        return Classification(Tier.READ_ONLY, "lists matching branches", False)
    # `git branch <name>` with a positional creates; bare `git branch` lists.
    if _positional(rest):
        return Classification(Tier.MUTATING, "creates a branch", False)
    return Classification(Tier.READ_ONLY, "lists branches", False)


def _classify_tag(rest: list[str]) -> Classification:
    if _has(rest, "-d", "--delete"):
        return Classification(Tier.DESTRUCTIVE, "deletes a tag ref", False)
    if _has(rest, "-f", "--force"):
        return Classification(Tier.DESTRUCTIVE, "moves an existing tag", False)
    if _has(rest, "--list", "-l"):
        return Classification(Tier.READ_ONLY, "lists tags", False)
    if _positional(rest) or _has(rest, "-a", "-s", "-m"):
        return Classification(Tier.MUTATING, "creates a tag", False)
    return Classification(Tier.READ_ONLY, "lists tags", False)


def _classify_remote(rest: list[str]) -> Classification:
    if not rest:
        return Classification(Tier.READ_ONLY, "lists remotes", True)
    # `git remote -v remove origin` is valid, so the verb need not come first.
    verb = next(iter(_positional(rest)), "")
    if verb in {"remove", "rm"}:
        return Classification(Tier.DESTRUCTIVE, "removes a remote and its tracking refs", False)
    if verb in {"add", "rename", "set-url", "set-head", "set-branches", "prune", "update"}:
        net = verb in {"prune", "update"}
        return Classification(Tier.MUTATING, f"`git remote {verb}` reconfigures remotes", net)
    if verb == "show" and not _has(rest, "-n"):
        return Classification(Tier.MUTATING, "contacts the remote", True)
    # get-url / show -n / -v / (bare)
    return Classification(Tier.READ_ONLY, "inspects remote configuration", False)


def _classify_config(rest: list[str]) -> Classification:
    words = _positional(rest)
    if (_has(rest, "--unset", "--unset-all", "--remove-section", "--rename-section")
            or words and words[0] in {"unset", "remove-section", "rename-section"}):
        return Classification(Tier.DESTRUCTIVE, "removes configuration", False)
    read_flags = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--get-urlmatch"}
    if _has(rest, *read_flags) or not words or words[0] in {"get", "list"}:
        return Classification(Tier.READ_ONLY, "reads git configuration", False)
    if len(rest) == 1 and "." in rest[0]:
        return Classification(Tier.READ_ONLY, "reads git configuration", False)
    # `git config user.name "X"` -> a set.
    key = words[1] if words[0] == "set" and len(words) > 1 else words[0]
    if not is_harmless_setting(key):
        return Classification(
            Tier.DESTRUCTIVE,
            f"`{key}` is not a setting known to be harmless; some make git run a program", False)
    return Classification(Tier.MUTATING, "writes git configuration", False)


def _classify_stash(rest: list[str]) -> Classification:
    verb = rest[0] if rest else "push"
    if verb in {"drop", "clear"}:
        return Classification(Tier.DESTRUCTIVE, "discards stashed changes permanently", False)
    if verb in {"list", "show"}:
        return Classification(Tier.READ_ONLY, "inspects the stash", False)
    if verb in {"pop", "apply", "push", "save", "create", "store", "branch"}:
        return Classification(Tier.MUTATING, f"`git stash {verb}` moves working-tree state", False)
    # bare `git stash` == push
    return Classification(Tier.MUTATING, "stashes working-tree changes", False)


def _classify_reset(rest: list[str]) -> Classification:
    if _has(rest, "--hard"):
        return Classification(
            Tier.DESTRUCTIVE, "`reset --hard` discards uncommitted changes in the working tree", False)
    if _has(rest, "--merge", "--keep"):
        return Classification(
            Tier.DESTRUCTIVE, "`reset --merge/--keep` can drop local changes", False)
    if _has(rest, "--soft"):
        return Classification(Tier.MUTATING, "moves HEAD, keeps index and working tree", False)
    # default (mixed) unstages; recoverable.
    return Classification(Tier.MUTATING, "moves HEAD and unstages changes (mixed)", False)


def _classify_clean(rest: list[str]) -> Classification:
    # Check -f before -n: `-n` can be cancelled (--no-dry-run), be a path (after
    # `--`) or sit inside another flag's value (-e*.n), and -f then deletes.
    # -f may be bundled with other short flags in any order: -fd, -xdf, -fdx …
    if _has(rest, "--force") or _short_flag_has(rest, "f"):
        return Classification(
            Tier.DESTRUCTIVE, "`clean -f` permanently deletes untracked files", False)
    if _has(rest, "-n", "--dry-run") or _short_flag_has(rest, "n"):
        return Classification(Tier.READ_ONLY, "`clean --dry-run` only lists what would be removed", False)
    return Classification(
        Tier.DESTRUCTIVE, "`clean` deletes untracked files if clean.requireForce is off", False)


def _classify_push(rest: list[str]) -> Classification:
    force = _has(rest, "-f", "--force") or any(
        a == "--force-with-lease" or a.startswith("--force-with-lease=") for a in rest)
    if force:
        lease = any(a.startswith("--force-with-lease") for a in rest) and not _has(rest, "-f", "--force")
        why = ("`push --force-with-lease` rewrites the remote branch (safer, but still a rewrite)"
               if lease else
               "`push --force` overwrites remote history; other clones may lose commits")
        return Classification(Tier.DESTRUCTIVE, why, True)
    if _short_flag_has(rest, "f") or any(a.startswith("+") for a in _positional(rest)):
        return Classification(
            Tier.DESTRUCTIVE, "force-pushes (`+ref` and bundled `-f` count), overwriting remote history", True)
    if _has(rest, "-d", "--delete") or any(a.startswith(":") for a in _positional(rest)):
        return Classification(Tier.DESTRUCTIVE, "deletes a branch on the remote", True)
    if _has(rest, "--prune"):
        return Classification(Tier.DESTRUCTIVE, "`push --prune` deletes remote branches you don't have", True)
    if _has(rest, "--mirror"):
        return Classification(Tier.DESTRUCTIVE, "`push --mirror` overwrites all remote refs", True)
    return Classification(Tier.MUTATING, "publishes local commits to a remote", True)


def _classify_pull(rest: list[str]) -> Classification:
    if any(a == "-r" or a.startswith("--rebase") for a in rest):
        return Classification(Tier.DESTRUCTIVE, "`pull --rebase` rewrites your local commits", True)
    return Classification(Tier.MUTATING, "merges from a remote", True)


def _classify_commit(rest: list[str]) -> Classification:
    if _has(rest, "--amend"):
        return Classification(Tier.DESTRUCTIVE, "`commit --amend` replaces the last commit", False)
    return Classification(Tier.MUTATING, "records a commit", False)


def _classify_rebase(rest: list[str]) -> Classification:
    if _has(rest, "--abort", "--skip"):
        return _classify_sequence(rest)
    if _has(rest, "--quit"):
        return Classification(Tier.MUTATING, "exits an in-progress rebase", False)
    if _has(rest, "--continue"):
        return Classification(Tier.MUTATING, "advances an in-progress rebase", False)
    # Starting/continuing a rebase rewrites commit history.
    return Classification(
        Tier.DESTRUCTIVE, "rebase rewrites commit history (new SHAs, moved commits)", False)


def _classify_sequence(rest: list[str]) -> Classification:
    """Operations that can stop halfway: merge, cherry-pick, revert, am, rebase."""
    if _has(rest, "--abort"):
        return Classification(Tier.DESTRUCTIVE, "discards the conflict resolutions made so far", False)
    if _has(rest, "--skip"):
        return Classification(Tier.DESTRUCTIVE, "drops the commit being applied", False)
    return Classification(Tier.MUTATING, "adds commits to this branch", False)


def _classify_checkout(rest: list[str], is_commit: Callable[[str], bool]) -> Classification:
    # `git checkout -- <path>` or `git checkout .` discards working-tree changes.
    if "--" in rest or "." in _positional(rest):
        return Classification(
            Tier.DESTRUCTIVE, "`checkout <path>` discards uncommitted changes to those files", False)
    if _has(rest, "--force") or _short_flag_has(rest, "f"):
        return Classification(Tier.DESTRUCTIVE, "`checkout --force` discards local changes", False)
    if _has(rest, "-B"):
        return Classification(Tier.DESTRUCTIVE, "`checkout -B` overwrites the branch if it exists", False)
    if _has(rest, "-b"):
        return Classification(Tier.MUTATING, "creates and switches to a new branch", False)
    names = _positional(rest)
    if len(names) > 1:
        return Classification(Tier.DESTRUCTIVE, "`checkout <ref> <path>` overwrites those files", False)
    if names and not is_commit(names[0]):
        return Classification(
            Tier.DESTRUCTIVE,
            f"`{names[0]}` is not a known branch or commit, so git may read it as a path "
            "and discard your edits (`git switch` avoids this)", False)
    # Switching branches with a dirty tree can fail but does not silently lose
    # work; treat as mutating.
    return Classification(Tier.MUTATING, "switches branches / checks out a ref", False)


def _classify_restore(rest: list[str]) -> Classification:
    staged_only = _has(rest, "--staged", "-S") and not _has(rest, "--worktree", "-W")
    if staged_only:
        return Classification(Tier.MUTATING, "unstages files (working tree untouched)", False)
    # Default restores the working tree from a source -> discards edits.
    return Classification(
        Tier.DESTRUCTIVE, "`restore` overwrites working-tree files, discarding edits", False)


def _classify_switch(rest: list[str]) -> Classification:
    if _has(rest, "-f", "--force", "--discard-changes"):
        return Classification(Tier.DESTRUCTIVE, "`switch --force` discards local changes", False)
    if _has(rest, "-C", "--force-create"):
        return Classification(Tier.DESTRUCTIVE, "`switch -C` overwrites the branch if it exists", False)
    if _has(rest, "-c", "--create"):
        return Classification(Tier.MUTATING, "creates and switches to a branch", False)
    return Classification(Tier.MUTATING, "switches branches", False)


def _classify_rm(rest: list[str]) -> Classification:
    if _has(rest, "--force") or _short_flag_has(rest, "f"):
        return Classification(
            Tier.DESTRUCTIVE, "`rm -f` deletes files even if they have uncommitted changes", False)
    return Classification(
        Tier.MUTATING, "removes committed files (git refuses if they have changes)", False)


def _classify_gc(rest: list[str]) -> Classification:
    if any(a.startswith("--prune=") for a in rest):
        return Classification(
            Tier.DESTRUCTIVE, "`gc --prune` can drop unreachable objects (lost commits unrecoverable)", False)
    return Classification(Tier.MUTATING, "compacts the object database", False)


def _classify_update_ref(rest: list[str]) -> Classification:
    if _has(rest, "-d"):
        return Classification(Tier.DESTRUCTIVE, "deletes a ref directly", False)
    return Classification(Tier.DESTRUCTIVE, "rewrites a ref directly, bypassing safety checks", False)


def _classify_replace(rest: list[str]) -> Classification:
    if _has(rest, "-d", "--delete"):
        return Classification(Tier.MUTATING, "removes a replacement ref", False)
    if not _positional(rest) or _has(rest, "-l", "--list"):
        return Classification(Tier.READ_ONLY, "lists replacement refs", False)
    return Classification(Tier.DESTRUCTIVE, "creates a replace ref that rewrites object graph views", False)


def _classify_reflog(rest: list[str]) -> Classification:
    if rest and rest[0] in {"expire", "delete", "drop"}:
        return Classification(
            Tier.DESTRUCTIVE, "expiring the reflog removes your safety net for recovering lost commits", False)
    return Classification(Tier.READ_ONLY, "reads the reflog", False)


def _classify_bisect(rest: list[str]) -> Classification:
    verb = rest[0] if rest else ""
    if verb in {"log", "view", "visualize"}:
        return Classification(Tier.READ_ONLY, "inspects bisect state", False)
    if verb == "run":
        return Classification(Tier.DESTRUCTIVE, "runs a program on every bisect step", False)
    return Classification(Tier.MUTATING, "drives a bisect session (checks out commits)", False)


def _classify_submodule(rest: list[str]) -> Classification:
    verb = next(iter(_positional(rest)), "")
    if verb == "foreach":
        return Classification(Tier.DESTRUCTIVE, "runs a shell command in every submodule", False)
    if verb in {"status", "summary"} or not verb:
        return Classification(Tier.READ_ONLY, "inspects submodules", False)
    if verb == "deinit":
        return Classification(Tier.DESTRUCTIVE, "deinit removes a submodule's working tree", False)
    return Classification(Tier.MUTATING, f"`git submodule {verb}` changes submodule state", True)


# --- helpers -----------------------------------------------------------------

def _normalize(command: list[str] | str) -> list[str]:
    if isinstance(command, str):
        argv = shlex.split(command)
    else:
        argv = list(command)
    if argv and argv[0] == "git":
        argv = argv[1:]
    return argv
