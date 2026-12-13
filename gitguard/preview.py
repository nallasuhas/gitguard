"""Plan-then-apply: show what a destructive command will actually do *before* it
runs.

For the dangerous commands the classifier flags, a yes/no prompt isn't enough --
the user needs to see the blast radius. A wrong preview is worse than none,
because it tells the user that nothing is at stake, so three rules apply here:

  * Every preview starts by parsing the command with :mod:`policy`. If any part
    is not understood, no preview is attempted.
  * Every git command used to build one must itself be read-only according to the
    policy (``_read``) and must succeed.
  * If either fails, the result is marked ``certain=False`` and says so. The CLI
    then asks for a full "yes" instead of "y".

"Lost" is meant literally. Uncommitted edits cannot be recovered. Commits are
listed when no other branch, tag or remote-tracking ref leads to them; the reflog
usually keeps those for a few weeks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .gitcmd import GitRunner, describe_setting
from .policy import Parsed, Unrecognized, parse, rule, why_not_read_only


@dataclass
class Preview:
    title: str
    lines: list[str]
    #: False if we could not work out the consequences.
    certain: bool = True

    def render(self) -> str:
        lines = list(self.lines)
        if not self.certain:
            lines.insert(0, "⚠ GitGuard can't tell what this will change or delete.")
        body = "\n".join(f"  {ln}" for ln in lines) if lines else "  (nothing to preview)"
        return f"{self.title}\n{body}"


class _CannotTell(Exception):
    """The consequences could not be determined; the message says why."""


def build_preview(argv: list[str], runner: GitRunner) -> Preview:
    argv = argv[1:] if argv and argv[0] == "git" else argv
    if not argv:
        return Preview("No command", [])
    title = f"git {' '.join(argv)}"
    known = _BUILDERS.get(argv[0])
    if known is None:
        return Preview(title, ["No preview exists for this command."], certain=False)
    for rules, build in known:
        try:
            call = parse(argv, rules)
        except Unrecognized:
            continue
        try:
            return Preview(title, build(call, runner))
        except _CannotTell as exc:
            return Preview(title, [str(exc)], certain=False)
    try:
        parse(argv, [r for r, _ in known])
    except Unrecognized as exc:
        return Preview(title, [f"{exc}."], certain=False)
    raise AssertionError("unreachable: some rule matched above")


# --- asking git ---------------------------------------------------------------

def _read(runner: GitRunner, *argv: str) -> list[str]:
    """Non-empty output lines of a read-only command that must succeed."""
    problem = why_not_read_only(list(argv))
    if problem:
        raise _CannotTell(f"Refused to run `git {argv[0]}` for the preview: {problem}.")
    res = runner.run(list(argv))
    if not res.ok:
        detail = (res.stderr.strip().splitlines() or ["no details"])[0]
        raise _CannotTell(f"git says: {detail}")
    return [line for line in res.stdout.splitlines() if line.strip()]


def _commit(runner: GitRunner, name: str) -> str:
    if not runner.is_commit(name):
        raise _CannotTell(f"`{name}` is not an existing branch, tag or commit.")
    return name


def _short_letters(call: Parsed) -> str:
    """Every one-letter flag, unbundled: ``-df --force`` -> ``df``."""
    return "".join(flag[1:] for flag in call.flags if not flag.startswith("--"))


def _names(call: Parsed) -> list[str]:
    return call.positionals + (call.paths or [])


def _target(call: Parsed, runner: GitRunner) -> str:
    if call.paths:
        raise _CannotTell("Paths are not expected here.")
    return _commit(runner, (call.positionals or ["HEAD"])[0])


def _listing(items: list[str], limit: int = 20) -> list[str]:
    out = [f"  - {item}" for item in items[:limit]]
    if len(items) > limit:
        out.append(f"  … and {len(items) - limit} more")
    return out


def _uncommitted(runner: GitRunner, *, base: str | None = None, paths: list[str] | None = None,
                 skip_added: bool = False) -> list[str]:
    """Files with edits that exist only in the working tree (or also the index).

    ``base=None`` compares with the index: edits not yet staged. Deletions are
    left out because bringing a file back loses nothing.
    """
    # `-v` marks these files with a lowercase letter or S; `git diff` skips them.
    hidden = [line[2:] for line in _read(runner, "ls-files", "-v", "--full-name", "--", *(paths or [":/"]))
              if line[0].islower() or line[0] == "S"]
    if hidden:
        raise _CannotTell(f"git was told to ignore edits to {len(hidden)} file(s), such as `{hidden[0]}`.")
    # GitRunner doesn't look inside submodules; this setting makes git change them.
    recurse = runner.run(["config", "--type=bool", "--get", "submodule.recurse"]).stdout.strip() == "true"
    if recurse and any(line.startswith("160000 ") for line in _read(runner, "ls-files", "-s", "--", ":/")):
        raise _CannotTell("`submodule.recurse` is on, so edits inside submodules may be lost as well.")
    files: dict[str, str] = {}
    # With a base, a version that is only staged is replaced as well.
    for against in ([base], ["--cached", base]) if base else ([],):
        for line in _read(runner, "diff", "--numstat", "--no-renames",
                          f"--diff-filter={'ad' if skip_added else 'd'}", *against, "--", *(paths or [])):
            added, removed, name = line.split("\t", 2)
            files.setdefault(name, "binary" if added == "-" else f"+{added} -{removed}")
    return [f"{name} ({size})" for name, size in files.items()]


def _overwritten_untracked(runner: GitRunner, target: str, paths: list[str] | None = None) -> list[str]:
    """Untracked files that stand where ``target`` has a file or directory."""
    untracked = _read(runner, "ls-files", "-o", "--full-name", "--", *(paths or [":/"]))
    if not untracked:
        return []
    files = set(_read(runner, "ls-tree", "-r", "--name-only", "--full-tree", target))
    directories = {parent for name in files for parent in _parents(name)}
    return [f"{name} (untracked)" for name in untracked
            if name in files or name in directories or files.intersection(_parents(name))]


def _parents(name: str) -> list[str]:
    parts = name.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def _file_losses(items: list[str]) -> list[str]:
    if not items:
        return ["No uncommitted edits are lost."]
    return [f"Uncommitted edits to {len(items)} file(s) are lost for good:", *_listing(items)]


def _orphaned(runner: GitRunner, refs: list[str], keep: str | None = None) -> list[str]:
    """Commits that only ``refs`` (full names) lead to, so moving them loses."""
    others = [f"--exclude={ref}" for ref in refs] + ["--glob=refs/*"]
    head = runner.run(["symbolic-ref", "--quiet", "HEAD"]).stdout.strip()
    if head not in refs:  # also right when HEAD is detached
        others.append("HEAD")
    if keep:
        others.append(keep)
    return _read(runner, "rev-list", "--oneline", *refs, "--not", *others)


def _commit_losses(commits: list[str]) -> list[str]:
    if not commits:
        return ["Every commit stays reachable from another branch or tag."]
    return [f"{len(commits)} commit(s) are then on no branch or tag:", *_listing(commits),
            "(recoverable via `git reflog` until garbage-collected)"]


def _full_ref(runner: GitRunner, prefix: str, name: str) -> str:
    ref = f"{prefix}{name}"
    if not runner.is_commit(ref):
        raise _CannotTell(f"`{name}` does not exist.")
    return ref


# --- moving HEAD and discarding edits -----------------------------------------

def _reset(call: Parsed, runner: GitRunner) -> list[str]:
    target = _target(call, runner)
    commits = _read(runner, "rev-list", "--oneline", f"{target}..HEAD")
    if commits:
        lines = [f"{len(commits)} commit(s) leave this branch:", *_listing(commits),
                 "(recoverable via `git reflog` until garbage-collected)"]
    else:
        lines = ["No commit leaves this branch."]
    if call.has("--hard"):
        return lines + _file_losses(
            _uncommitted(runner, base="HEAD") + _overwritten_untracked(runner, target))
    if call.has("--merge"):
        return lines + ["Staged edits are discarded:", *_listing(_read(
            runner, "diff", "--name-only", "--cached"))]
    return lines + ["Uncommitted edits are kept (git refuses if they conflict)."]


def _discard_all(call: Parsed, runner: GitRunner) -> list[str]:
    """`checkout -f [X]` and `switch --discard-changes [X]`."""
    created = call.value("-B", "-C", "--force-create")
    target = _target(call, runner)
    lines = _file_losses(_uncommitted(runner, base="HEAD") + _overwritten_untracked(runner, target))
    return _overwrite_branch(created, target, runner) + lines if created else lines


def _force_create(call: Parsed, runner: GitRunner) -> list[str]:
    target = _target(call, runner)
    name = call.value("-B", "-C", "--force-create")
    return _overwrite_branch(name, target, runner) + ["Uncommitted edits are kept (git refuses if they conflict)."]


def _checkout(call: Parsed, runner: GitRunner) -> list[str]:
    if call.value("-B"):
        return _force_create(call, runner)
    tree, paths = None, call.paths
    if paths is None:  # git decides by whether the first name is a commit
        paths = list(call.positionals)
        if paths and runner.is_commit(paths[0]):
            tree = paths.pop(0)
    elif call.positionals:
        tree = _commit(runner, call.positionals[0])
    if not paths or (call.paths is not None and len(call.positionals) > 1):
        raise _CannotTell("This form of `git checkout` is not understood.")
    if tree is None:
        _read(runner, "ls-files", "--error-unmatch", "--", *paths)
        return _file_losses(_uncommitted(runner, paths=paths))
    # Files missing from the tree are left alone, hence skip_added.
    return _file_losses(_uncommitted(runner, base="HEAD", paths=paths, skip_added=True)
                        + _overwritten_untracked(runner, tree, paths))


def _restore(call: Parsed, runner: GitRunner) -> list[str]:
    paths = _names(call)
    source = call.value("--source", "-s")
    if source is None and call.has("--staged", "-S"):
        source = "HEAD"
    if source is None:
        _read(runner, "ls-files", "--error-unmatch", "--", *paths)
        return _file_losses(_uncommitted(runner, paths=paths))
    _commit(runner, source)
    return _file_losses(_uncommitted(runner, base="HEAD", paths=paths)
                        + _overwritten_untracked(runner, source, paths))


def _rm(call: Parsed, runner: GitRunner) -> list[str]:
    paths = _names(call)
    files = _read(runner, "ls-files", "--error-unmatch", "--", *paths)
    if call.has("--cached"):
        return [f"{len(files)} file(s) stop being tracked but stay on disk."]
    return [f"{len(files)} tracked file(s) are deleted from disk."] + _file_losses(
        _uncommitted(runner, base="HEAD", paths=paths))


def _clean(call: Parsed, runner: GitRunner) -> list[str]:
    # Reuse git's own dry-run. Rebuilt from the parsed call rather than by
    # forwarding flags: `--no-dry-run` would cancel our -n and delete right here.
    letters = _short_letters(call)
    if letters.count("f") + call.flags.count("--force") > 1:
        raise _CannotTell("Forcing twice also deletes git repositories nested in this one.")
    dry = ["clean", "-n", *(f"-{letter}" for letter in "dxX" if letter in letters)]
    dry += [f"--exclude={pattern}" for _, pattern in call.values]
    dry += ["--", *_names(call)]
    would = "Would remove "
    items = [line[len(would):] for line in _read(runner, *dry) if line.startswith(would)]
    if not items:
        return ["Nothing untracked to clean."]
    return [f"{len(items)} untracked path(s) will be permanently deleted:", *_listing(items)]


def _stash(call: Parsed, runner: GitRunner) -> list[str]:
    entries = _read(runner, "stash", "list")
    if call.verb == "clear":
        return [f"All {len(entries)} stash entries are deleted:", *_listing(entries)]
    name = (_names(call) or ["0"])[0]
    name = f"stash@{{{name}}}" if name.isdigit() else name
    entry = [e for e in entries if e.startswith(f"{name}:")]
    if not entry:
        raise _CannotTell(f"There is no `{name}`.")
    files = [line.split("\t", 2)[2] for line in _read(runner, "stash", "show", "--numstat", name)]
    return ["This stash entry is deleted:", *_listing(entry), "It holds edits to:", *_listing(files)]


# --- branches, tags and other refs --------------------------------------------

def _overwrite_branch(name: str, target: str, runner: GitRunner) -> list[str]:
    ref = f"refs/heads/{name}"
    if not runner.is_commit(ref):
        return [f"Branch '{name}' is new; nothing is overwritten."]
    tip = _read(runner, "log", "-1", "--oneline", ref)[0]
    return [f"Branch '{name}' moves away from {tip.split()[0]}.",
            *_commit_losses(_orphaned(runner, [ref], keep=target))]


def _delete_branch(call: Parsed, runner: GitRunner) -> list[str]:
    remote = "r" in _short_letters(call) or call.has("--remotes")
    prefix = "refs/remotes/" if remote else "refs/heads/"
    names = _names(call)
    refs = [_full_ref(runner, prefix, name) for name in names]
    lost = _orphaned(runner, refs)
    forced = call.has("--force") or set(_short_letters(call)) & {"D", "f"}
    lines = [f"Deletes {len(names)} branch(es): {', '.join(names)}", *_commit_losses(lost)]
    if lost and not forced:
        lines.append("(git refuses to delete a branch that is not merged unless forced)")
    return lines


def _move_branch(call: Parsed, runner: GitRunner) -> list[str]:
    name, target = (_names(call) + ["HEAD"])[:2]
    _commit(runner, target)
    return _overwrite_branch(name, target, runner)


def _rename_branch(call: Parsed, runner: GitRunner) -> list[str]:
    """`branch -M [old] new` and `branch -C [old] new`."""
    names = _names(call)
    source = _full_ref(runner, "refs/heads/", names[0]) if len(names) > 1 else "HEAD"
    return _overwrite_branch(names[-1], source, runner)


def _tag(call: Parsed, runner: GitRunner) -> list[str]:
    names = _names(call)
    if call.has("-d", "--delete"):
        refs = [_full_ref(runner, "refs/tags/", name) for name in names]
        return [f"Deletes {len(names)} tag(s): {', '.join(names)}", *_commit_losses(_orphaned(runner, refs))]
    name, target = names[0], _commit(runner, names[1] if len(names) > 1 else "HEAD")
    ref = f"refs/tags/{name}"
    if not runner.is_commit(ref):
        return [f"Tag '{name}' is new; nothing is overwritten."]
    tip = _read(runner, "log", "-1", "--oneline", ref)[0]
    return [f"Tag '{name}' moves away from: {tip}", *_commit_losses(_orphaned(runner, [ref], keep=target))]


def _update_ref(call: Parsed, runner: GitRunner) -> list[str]:
    names = _names(call)
    ref = names[0]
    if not ref.startswith("refs/") or not runner.is_commit(ref):
        raise _CannotTell(f"`{ref}` is not the full name of an existing ref.")
    if call.has("-d"):
        return [f"Deletes {ref}.", *_commit_losses(_orphaned(runner, [ref]))]
    if len(names) < 2:
        raise _CannotTell("No new value was given.")
    target = _commit(runner, names[1])
    return [f"Moves {ref}.", *_commit_losses(_orphaned(runner, [ref], keep=target))]


def _remove_remote(call: Parsed, runner: GitRunner) -> list[str]:
    name = _names(call)[0]
    url = _read(runner, "remote", "get-url", name)
    refs = _read(runner, "for-each-ref", "--format=%(refname)", f"refs/remotes/{name}/")
    lines = [f"Forgets '{name}' ({url[0]}); the remote repository itself is not touched."]
    if not refs:
        return lines
    short = [ref[len("refs/remotes/"):] for ref in refs]
    return lines + [f"{len(refs)} tracking ref(s) are deleted:", *_listing(short),
                    *_commit_losses(_orphaned(runner, refs))]


# --- rewriting commits --------------------------------------------------------

def _rebase(call: Parsed, runner: GitRunner) -> list[str]:
    base, branch = (_names(call) + ["HEAD"])[:2]
    onto = call.value("--onto") or base
    for name in (base, branch, onto):
        _commit(runner, name)
    commits = _read(runner, "rev-list", "--oneline", f"{base}..{branch}")
    if not commits:
        return [f"No commit needs replaying; the branch moves to {onto}."]
    return [f"Up to {len(commits)} commit(s) will be replayed onto {onto} with new SHAs:", *_listing(commits),
            "Conflicts can't be predicted. Anyone who based work on the old SHAs must re-sync."]


def _abort(call: Parsed, runner: GitRunner) -> list[str]:
    return ["Returns to where the operation started, dropping any commits it has made since."] + _file_losses(_uncommitted(runner, base="HEAD"))


def _skip_rebase(call: Parsed, runner: GitRunner) -> list[str]:
    return ["This commit is left out of the rebased branch:",
            *_listing(_read(runner, "log", "-1", "--oneline", "REBASE_HEAD")),
            *_file_losses(_uncommitted(runner, base="HEAD"))]


def _amend(call: Parsed, runner: GitRunner) -> list[str]:
    lines = ["The last commit is replaced by a new one:", *_listing(_read(runner, "log", "-1", "--oneline", "HEAD")),
             "(the old one is recoverable via `git reflog` until garbage-collected)"]
    pushed = _read(runner, "branch", "-r", "--contains", "HEAD")
    if pushed:
        lines.append(f"⚠ Already pushed to {pushed[0].strip()}; you would need to force-push afterwards.")
    return lines


# --- the remote ---------------------------------------------------------------

def _push(call: Parsed, runner: GitRunner) -> list[str]:
    programs = runner.own_transport()
    if programs:
        raise _CannotTell(f"Asking the remote would run a program named in this repository's config "
                          f"({describe_setting(programs[0])}).")
    # Local tracking refs may be out of date, so ask the remote. Every flag was
    # recognized by the rule; --no-verify keeps the pre-push hook from running.
    argv = ["push", "--dry-run", "--porcelain", "--no-verify"]
    argv += [{"-uf": "-f", "-fu": "-f"}.get(flag, flag) for flag in call.flags
             if flag not in ("-q", "--quiet", "-u", "--set-upstream")]
    argv += [f"{name}={value}" for name, value in call.values]
    argv += ["--", *_names(call)]
    res = runner.run(argv)
    lines = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        flag, refs, summary = parts
        target = refs.split(":", 1)[1]
        short = target.replace("refs/heads/", "", 1)
        if flag == "+":
            lines += _overwritten_remote(short, summary, runner)
        elif flag == "-":
            lines.append(f"⚠ DELETE '{short}' on the remote.")
        elif flag == "*":
            lines.append(f"Create '{short}' on the remote.")
        elif flag == "!":
            lines.append(f"'{short}' will be rejected: {summary}")
        elif flag == "=":
            lines.append(f"'{short}' is already up to date.")
        else:
            lines.append(f"Add commits to '{short}' ({summary}); nothing is overwritten.")
    if not lines:
        detail = (res.stderr.strip().splitlines() or ["no answer"])[0]
        raise _CannotTell(f"The remote could not be asked: {detail}")
    return lines


def _overwritten_remote(name: str, summary: str, runner: GitRunner) -> list[str]:
    match = re.match(r"([0-9a-f]+)\.\.\.([0-9a-f]+)", summary)
    if not match:
        raise _CannotTell(f"Unexpected answer about '{name}': {summary}")
    old, new = match.groups()
    if not runner.is_commit(old):
        return [f"⚠ OVERWRITE '{name}': it is now at {old}, which you have never fetched.",
                "  Someone else's commits would be lost. Run `git fetch` to see them."]
    commits = _read(runner, "rev-list", "--oneline", f"{new}..{old}")
    return [f"⚠ OVERWRITE '{name}' (now at {old}): {len(commits)} commit(s) leave the remote branch:",
            *_listing(commits)]


# --- configuration ------------------------------------------------------------

def _unset_config(call: Parsed, runner: GitRunner) -> list[str]:
    scope = [flag for flag in call.flags if flag in ("--global", "--local")]
    key = _names(call)[0]
    return [f"Removes {key}, currently:", *_listing(_read(runner, "config", *scope, "--get-all", key))]


def _set_config(call: Parsed, runner: GitRunner) -> list[str]:
    key, value = _names(call)
    old = runner.run(["config", "--get", key]).stdout.strip()
    return [f"Sets {key}", f"  from: {old or '(not set)'}", f"  to:   {value}",
            "⚠ Many settings name a program that later git commands run. Check the value."]


_FORCE_CREATE = "-B -C --force-create"
_DELETE = "-d -D --delete -f --force -r --remotes -q --quiet -df -fd -Df -fD -dr -rd -Dr -rD"
_PUSH = ("-f --force --force-with-lease --force-if-includes -u --set-upstream -uf -fu -d --delete --mirror "
         "--prune --tags --follow-tags --all -q --quiet -v --verbose")
_ABORT = [(rule("--abort", requires="--abort", max_positionals=0), _abort)]

# subcommand -> [(form we understand, what it loses)], first match wins.
_BUILDERS = {
    "reset": [(rule("--hard --merge --keep -q --quiet", requires="--hard --merge --keep", max_positionals=1),
               _reset)],
    "checkout": [
        (rule("-f --force -q --quiet", valued=_FORCE_CREATE, requires="-f --force", max_positionals=1), _discard_all),
        (rule("-q --quiet", valued="-B"), _checkout),
    ],
    "switch": [
        (rule("-f --force --discard-changes -q --quiet", valued="-C --force-create",
              requires="-f --force --discard-changes", max_positionals=1), _discard_all),
        (rule("-q --quiet", valued="-C --force-create", max_positionals=1), _force_create),
    ],
    "restore": [(rule("--staged -S --worktree -W -q --quiet", valued="--source -s", prefixes="--source",
                      min_positionals=1), _restore)],
    "rm": [(rule("-f --force -r -rf -fr -q --quiet --cached", min_positionals=1), _rm)],
    "clean": [(rule("-f --force -d -x -X -q --quiet -fd -df -fx -xf -fX -fdx -fxd -xdf -xfd -dfx -dxf -ffd -ffdx",
                    valued="-e --exclude", prefixes="--exclude"), _clean)],
    "stash": [(rule("-q --quiet", verbs="drop clear", bare_ok=False, max_positionals=1), _stash)],
    "branch": [
        (rule(_DELETE, requires="-d -D --delete -df -fd -Df -fD -dr -rd -Dr -rD", min_positionals=1), _delete_branch),
        (rule("-f --force -q --quiet", requires="-f --force", min_positionals=1, max_positionals=2), _move_branch),
        (rule("-M -C -q --quiet", requires="-M -C", min_positionals=1, max_positionals=2), _rename_branch),
    ],
    "tag": [(rule("-d --delete", requires="-d --delete", min_positionals=1), _tag),
            (rule("-f --force -a", valued="-m", requires="-f --force", min_positionals=1, max_positionals=2), _tag)],
    "update-ref": [(rule("-d", min_positionals=1, max_positionals=3), _update_ref)],
    "remote": [(rule("-v --verbose", verbs="remove rm", bare_ok=False, min_positionals=1, max_positionals=1),
                _remove_remote)],
    "rebase": [*_ABORT,
               (rule("--skip", requires="--skip", max_positionals=0), _skip_rebase),
               (rule("-q --quiet", valued="--onto", min_positionals=1, max_positionals=2), _rebase)],
    "merge": _ABORT, "cherry-pick": _ABORT, "revert": _ABORT, "am": _ABORT,
    "commit": [(rule("--amend --no-edit -a --all -q --quiet --allow-empty", valued="-m --message -am",
                     prefixes="--message", requires="--amend"), _amend)],
    "push": [(rule(_PUSH, prefixes="--force-with-lease"), _push)],
    "config": [(rule("--unset --unset-all --global --local", requires="--unset --unset-all",
                     min_positionals=1, max_positionals=1, options_first=True), _unset_config),
               (rule("--global --local", min_positionals=2, max_positionals=2, options_first=True), _set_config)],
}
