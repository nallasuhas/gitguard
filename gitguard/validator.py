"""Catches commands that cannot work, before the user is asked to approve them.

The classifier asks whether a command is *safe*; this asks whether it is
*possible*. Language models misspell branches and invent subcommands, and there
is no point in prompting a human for those. The answer goes back to the planner
as the outcome of the step, so it says what to do instead (for example, which
branches do exist).

The bar for rejecting is certainty: git would refuse the command, or it would do
nothing. Telling a planner that a correct command is wrong is worse than letting
git print its own error, so anything not fully understood passes. In particular
most arguments are *not* refs that must exist: they may be paths, new names,
option values or refspecs.

All checks are read-only, and none of this is a safety measure.
"""

from __future__ import annotations

from .gitcmd import GitRunner
from .policy import READ_RULES, RECOVERABLE_RULES, Unrecognized, parse, rule
from .repostate import RepoState

#: Commands whose every positional argument is an existing commit.
_COMMITS_EXPECTED = {
    **{sub: RECOVERABLE_RULES[sub] for sub in ("merge", "cherry-pick", "revert")},
    "rebase": rule("-q --quiet -i --interactive --autostash", valued="--onto", max_positionals=2),
}
_SWITCH = rule("-q --quiet -d --detach", min_positionals=1, max_positionals=1)
_DELETE_BRANCH = rule("-d -D --delete -f --force -r --remotes -q --quiet", requires="-d -D --delete")

#: Not a plain name: a range, an exclusion, a search, or "the previous branch".
_REVISION_SYNTAX = ("..", "^@", "^!", "^-", ":", "@{")


def find_problem(argv: list[str], runner: GitRunner, state: RepoState) -> str | None:
    """Why ``argv`` (without ``git``) cannot work in this repository, or None."""
    if not argv:
        return None
    sub = argv[0]
    if sub.startswith("-"):
        return ("the command must start with a git subcommand; GitGuard already runs git "
                "in the right directory and without a pager")
    if not _is_subcommand(sub, runner):
        return f"`{sub}` is not a git subcommand"
    try:
        if sub in _COMMITS_EXPECTED:
            return _missing_commit(argv, runner)
        if sub in ("switch", "checkout"):
            return _bad_switch(argv, runner, state)
        if sub == "branch":
            return _missing_branch_to_delete(argv, runner)
    except Unrecognized:
        pass
    return None


def _is_subcommand(sub: str, runner: GitRunner) -> bool:
    if sub in READ_RULES or sub in RECOVERABLE_RULES:
        return True
    # Includes aliases and installed extensions such as git-lfs.
    res = runner.run(["--list-cmds=main,others,alias"])
    return not res.ok or sub in res.stdout.split()


def _missing_commit(argv: list[str], runner: GitRunner) -> str | None:
    call = parse(argv, _COMMITS_EXPECTED[argv[0]])
    onto = call.value("--onto")
    for name in call.positionals + ([onto] if onto else []):
        if not _is_special(name) and not _resolves(name, runner):
            return f"there is no branch, tag or commit named '{name}'. {_branches(runner)}"
    return None


def _bad_switch(argv: list[str], runner: GitRunner, state: RepoState) -> str | None:
    call = parse(argv, _SWITCH)
    name = (call.positionals + (call.paths or []))[0]
    if call.paths or _is_special(name):
        return None
    if call.has("-d", "--detach"):
        return None if _resolves(name, runner) else f"there is no commit named '{name}'. {_branches(runner)}"
    if name == state.branch:
        return f"already on branch '{name}', so there is nothing to switch"
    # `checkout X` may mean the file X, so only `switch` must name a branch. One
    # that exists only on a remote is fine: git creates the local branch.
    if argv[0] == "switch" and not _refs(runner, f"refs/heads/{name}", f"refs/remotes/**/{name}"):
        return f"there is no branch named '{name}'. {_branches(runner)}"
    return None


def _missing_branch_to_delete(argv: list[str], runner: GitRunner) -> str | None:
    call = parse(argv, _DELETE_BRANCH)
    prefix = "refs/remotes/" if call.has("-r", "--remotes") else "refs/heads/"
    for name in call.positionals:
        if not _is_special(name) and not _refs(runner, prefix + name):
            return f"there is no branch named '{name}'. {_branches(runner)}"
    return None


def _is_special(name: str) -> bool:
    return name.startswith(("^", "refs/", "heads/")) or any(mark in name for mark in _REVISION_SYNTAX)


def _resolves(name: str, runner: GitRunner) -> bool:
    return runner.run(["rev-parse", "--verify", "--quiet", f"{name}^{{commit}}"]).ok


def _refs(runner: GitRunner, *patterns: str) -> list[str]:
    return runner.run(["for-each-ref", "--format=%(refname:short)", *patterns]).stdout.split()


def _branches(runner: GitRunner, limit: int = 20) -> str:
    names = _refs(runner, "refs/heads/")
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return f"Local branches: {', '.join(names[:limit]) or '(none)'}{more}"
