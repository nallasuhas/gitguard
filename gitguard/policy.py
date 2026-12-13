"""What git commands are known to do, as data.

Two tables. A command in ``READ_RULES`` changes nothing and may run without
asking. One in ``RECOVERABLE_RULES`` changes the repository but loses no work:
whatever it replaces can still be reached. Everything else is destructive as far
as GitGuard is concerned, including anything it does not understand.

A command matches only if *every* token in it is recognized. Looking for
known-bad flags cannot work: git accepts bundles (``-xdf``), unique
abbreviations (``--har``), negation (``--no-dry-run``) and attached values
(``-e*.n``), so a pattern list and git's own parser always disagree somewhere,
and each disagreement is a command that is waved through. Here the burden is
reversed: a flag nobody listed -- including one added by a future git release --
costs the user a stronger prompt, never their work.

When adding a flag, check in git's documentation that it

* fits the table: for ``READ_RULES`` it cannot write a file, start a program, or
  change refs or config; for ``RECOVERABLE_RULES`` it cannot overwrite or delete
  uncommitted files, or make commits unreachable, and
* is in the right column: ``flags`` take no separate value, ``valued`` flags
  consume the next token, ``prefixes`` are spelled ``--name=value``.

Known exceptions, accepted because git behaves this way in everyday use:
``switch``, ``merge`` and ``pull`` overwrite *ignored* files that the other side
tracks, and ``fetch --prune`` forgets branches that were deleted on the remote.

Programs named in git *config* (``core.fsmonitor``, ``diff.external``, filters) and
hooks are handled elsewhere: ``gitcmd.GitRunner`` switches them off for every
command the user has not approved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


class Unrecognized(Exception):
    """A token the rule does not account for; the message says which."""


@dataclass(frozen=True)
class Rule:
    """One understood way of calling a subcommand."""

    flags: frozenset = frozenset()
    valued: frozenset = frozenset()
    prefixes: frozenset = frozenset()
    min_positionals: int = 0
    #: None means any number.
    max_positionals: int | None = None
    #: Every positional must match this in full, if set.
    pattern: str | None = None
    #: If set, the first argument must be one of these (``stash list``).
    verbs: frozenset = frozenset()
    #: Whether leaving the verb out is also covered (``git remote``).
    bare_ok: bool = True
    #: At least one of these must be present (``clean --dry-run``).
    requires: frozenset = frozenset()
    #: Git stops reading options at the first positional, so a later "option" is
    #: really data: ``git config a.b --get`` *sets* a.b to the text "--get".
    options_first: bool = False
    #: Accept ``-5`` as "limit to 5".
    count: bool = False


@dataclass
class Parsed:
    """A call that matched a :class:`Rule`."""

    #: In order and with repeats: `clean -f -f` does more than `clean -f`.
    flags: list = field(default_factory=list)
    #: (option, value) pairs, likewise.
    values: list = field(default_factory=list)
    verb: str = ""
    positionals: list = field(default_factory=list)
    #: What followed ``--``; None if there was no ``--``.
    paths: list | None = None

    def has(self, *flags: str) -> bool:
        return any(f in self.flags for f in flags)

    def value(self, *flags: str) -> str | None:
        """The last value given for any of these spellings; git uses that one."""
        return next((v for f, v in reversed(self.values) if f in flags), None)


def rule(flags: str = "", valued: str = "", prefixes: str = "", verbs: str = "",
         requires: str = "", **kw) -> Rule:
    return Rule(
        flags=frozenset(flags.split()), valued=frozenset(valued.split()),
        prefixes=frozenset(prefixes.split()), verbs=frozenset(verbs.split()),
        requires=frozenset(requires.split()), **kw)


# --- changes nothing ----------------------------------------------------------

_DIFF = ("-p -u --patch --no-patch -s --stat --shortstat --numstat --summary --name-only "
         "--name-status --raw --minimal --patience --histogram -w -b --ignore-all-space "
         "--ignore-space-change --color --no-color --word-diff --full-index --abbrev "
         "--no-renames -M --no-ext-diff --no-textconv --exit-code --quiet --check")
_DIFF_PREFIXES = "--stat --unified --diff-filter --color --word-diff --abbrev --diff-algorithm"

_LOG = (_DIFF + " --oneline --graph --decorate --no-decorate --all --branches --tags --remotes "
        "--merges --no-merges --first-parent --reverse --follow --abbrev-commit --no-abbrev-commit "
        "--left-right --cherry-pick --cherry-mark --topo-order --date-order -i --no-notes")
_LOG_VALUED = "-n --max-count --skip --since --until --after --before --author --committer --grep -S -G"
_LOG_PREFIXES = (_DIFF_PREFIXES + " --max-count --skip --since --until --after --before --author "
                 "--committer --grep --format --pretty --date --decorate")

# Values are a rule, or a list of alternatives.
READ_RULES = {
    "status": rule("--short -s --branch -b -sb --long --porcelain -v --show-stash --ignored -uall -uno",
                   prefixes="--porcelain --untracked-files --ignored"),
    "log": rule(_LOG, _LOG_VALUED, _LOG_PREFIXES, count=True),
    "show": rule(_LOG, _LOG_VALUED, _LOG_PREFIXES, count=True),
    "diff": rule(_DIFF + " --cached --staged --merge-base", prefixes=_DIFF_PREFIXES),
    "shortlog": rule("-s -n -e -sn -ns -sne --summary --numbered --email --all --no-merges",
                     prefixes="--since --until"),
    "blame": rule("-w -s -e -l -t --show-email --porcelain", valued="-L"),
    "grep": rule("-n -i -l -c -w -h -H -E -F -P -v -q -ni -in -nw -il --line-number --ignore-case "
                 "--files-with-matches --name-only --count --word-regexp --cached --heading --break "
                 "--show-function -p", valued="-e -A -B -C"),

    "branch": [rule("--list -l -a -r -v -vv -av -avv -rv --all --remotes --verbose --show-current",
                    valued="--contains --no-contains --merged --no-merged --points-at",
                    prefixes="--contains --merged --no-merged --sort --format", max_positionals=0),
               rule("--list -l -a -r", requires="--list -l")],
    "tag": [rule("--list -l -n", valued="--contains --points-at", prefixes="--sort --format",
                 max_positionals=0),
            rule("--list -l", requires="--list -l")],
    # `remote show X` contacts the remote unless -n is given.
    "remote": [rule("-v --verbose --push --all", verbs="get-url", max_positionals=1),
               rule("-n", verbs="show", bare_ok=False, requires="-n", max_positionals=1)],
    "config": [rule("--get --get-all --get-regexp --list -l --global --local --system "
                    "--show-origin --show-scope --name-only --null -z", max_positionals=2, options_first=True,
                    requires="--get --get-all --get-regexp --list -l"),
               # One dotted name on its own prints the value; `config edit` has no dot.
               rule(min_positionals=1, max_positionals=1, pattern=r"[\w-]+\..+"),
               rule(verbs="get list", bare_ok=False, max_positionals=1)],
    "worktree": rule("--porcelain -v", verbs="list", bare_ok=False, max_positionals=0),
    "stash": rule("-p --patch --stat --numstat --name-only --oneline", verbs="list show", bare_ok=False,
                  max_positionals=1),
    "reflog": rule("--oneline --all", valued="-n", prefixes="--date", verbs="show", count=True),
    "submodule": rule("--recursive --cached", verbs="status"),
    "bisect": rule(verbs="log", bare_ok=False, max_positionals=0),
    # One argument reads the ref; two arguments write it.
    "symbolic-ref": rule("--short -q --quiet", max_positionals=1),
    # Never with -f in any form, so git cannot delete whatever else is said.
    "clean": rule("-n --dry-run -d -x -X -q --quiet -nd -dn -ndx -nx", valued="-e --exclude",
                  prefixes="--exclude", requires="-n --dry-run -nd -dn -ndx -nx"),
    "replace": rule("-l --list", max_positionals=0),

    "rev-parse": rule("--verify --short --abbrev-ref --symbolic --symbolic-full-name --show-toplevel "
                      "--git-dir --git-common-dir --is-inside-work-tree --is-bare-repository "
                      "--show-prefix -q --quiet", prefixes="--short --abbrev-ref"),
    "rev-list": rule("--count --left-right --oneline --all --merges --no-merges --first-parent --reverse --not",
                     valued="-n --max-count --since --until --author",
                     prefixes="--exclude --glob --max-count --since --until --author", count=True),
    "merge-base": rule("--all --is-ancestor --octopus --fork-point"),
    "name-rev": rule("--tags --name-only --always"),
    "describe": rule("--tags --all --always --long --exact-match --contains",
                     valued="--match", prefixes="--abbrev --match"),
    "cherry": rule("-v"),
    "cat-file": rule("-t -s -e -p"),
    "ls-files": rule("-c --cached -m --modified -d --deleted -o --others -s --stage -u --unmerged -t "
                     "-v -i --ignored --exclude-standard --full-name --error-unmatch -z"),
    "ls-tree": rule("-r -t -d -l --long --name-only --name-status --full-name --full-tree -z"),
    "show-ref": rule("--heads --branches --tags --head --hash -s --verify --quiet -q -d --dereference"),
    "for-each-ref": rule(prefixes="--format --sort --count --merged --contains"),
    "count-objects": rule("-v -vH -H"),
    "check-ignore": rule("-v --verbose -n --non-matching"),
    "check-attr": rule("-a --all"),
    "version": rule("--build-options", max_positionals=0),
}

# --- changes something, loses no work -----------------------------------------

# Remotes and refspecs. A leading `+` forces, a leading `:` deletes.
_PLAIN_REFSPEC = r"[^+:].*"
# fetch and pull: `a:b` also writes the local branch b.
_NO_LOCAL_TARGET = r"[^+:][^:]*"

RECOVERABLE_RULES = {
    "add": rule("-A --all -u --update -v --verbose -n --dry-run -N --intent-to-add -f --force"),
    "commit": rule("-a --all -q --quiet -v -s --signoff --allow-empty --no-edit",
                   valued="-m --message -am -qm -qam -F --file --author --date",
                   prefixes="--message --file --author --date"),
    "branch": [rule("-q --quiet -t --track --no-track", min_positionals=1, max_positionals=2),
               rule("-m --move -c --copy", requires="-m --move -c --copy",
                    min_positionals=1, max_positionals=2),
               rule(valued="-u --set-upstream-to", prefixes="--set-upstream-to", max_positionals=1),
               rule("--unset-upstream", requires="--unset-upstream", max_positionals=1)],
    "tag": rule("-a --annotate -s --sign", valued="-m --message -F --file", prefixes="--message --file",
                min_positionals=1, max_positionals=2),
    # `-` is the previous branch. `switch X` never treats X as a path.
    "switch": [rule("- -q --quiet -d --detach --guess", max_positionals=1),
               rule("-q --quiet -t --track --no-track", valued="-c --create", prefixes="--create",
                    max_positionals=1)],
    # `checkout X` is a branch switch only if X is a commit; classify() checks.
    "checkout": [rule("- -q --quiet --detach", max_positionals=1),
                 rule("-q --quiet -t --track --no-track", valued="-b", max_positionals=1)],
    "merge": rule("--no-ff --ff --ff-only --no-edit --no-commit --squash --stat -q --quiet -v --continue",
                  valued="-m"),
    "cherry-pick": rule("-x -n --no-commit --ff --continue", valued="-m --mainline"),
    "revert": rule("-n --no-commit --no-edit --continue", valued="-m --mainline"),
    "rebase": rule("--continue --quit", requires="--continue --quit", max_positionals=0),
    "pull": rule("--ff-only --ff --no-ff --no-rebase --no-edit --prune -p --tags -q --quiet -v",
                 pattern=_NO_LOCAL_TARGET),
    "fetch": rule("--all --prune -p --tags -t --dry-run -q --quiet -v --verbose --unshallow",
                  prefixes="--depth", pattern=_NO_LOCAL_TARGET),
    "push": rule("-u --set-upstream --tags --follow-tags --all -q --quiet -v --verbose "
                 "-n --dry-run --porcelain", pattern=_PLAIN_REFSPEC),
    "ls-remote": rule("--heads --branches --tags --refs -q --quiet --symref"),
    "stash": [rule("-u --include-untracked -k --keep-index -a --all -S --staged -q --quiet",
                   valued="-m --message", prefixes="--message", verbs="push save"),
              rule("--index -q --quiet", verbs="pop apply branch", bare_ok=False, max_positionals=2)],
    "reset": rule("--soft --mixed -q --quiet -N --intent-to-add"),
    "restore": rule("--staged -S -q --quiet", valued="--source -s", prefixes="--source",
                    requires="--staged -S", min_positionals=1),
    # Without -f git refuses to remove anything that is not committed.
    "rm": rule("-r --cached -q --quiet -n --dry-run", min_positionals=1),
    "mv": rule("-v --verbose -k -n --dry-run", min_positionals=2),
    "remote": rule("-v --verbose -f --fetch --tags --push --add -a --auto",
                   verbs="add rename set-url set-head set-branches prune update show", bare_ok=False),
    # classify() also checks the key: many settings name a program to run.
    "config": [rule("--global --local --add", min_positionals=1, max_positionals=2, options_first=True),
               rule(verbs="set", bare_ok=False, min_positionals=2, max_positionals=2)],
    # Not `remove` or `prune`: ignored files and a detached HEAD's commits go too.
    "worktree": rule("-q --quiet --detach", valued="-b", verbs="add move lock unlock repair", bare_ok=False),
    "submodule": rule("--init --recursive -q --quiet", verbs="add init update sync summary", bare_ok=False),
    # Reads, but they look inside submodules, whose own config may name programs.
    "describe": rule("--tags --all --always --long --dirty"),
    "bisect": rule(verbs="start good bad new old reset skip next terms", bare_ok=False),
    "notes": rule(valued="-m", verbs="add append list show", bare_ok=False),
    # The other verbs can delete directories that still hold ignored files.
    "sparse-checkout": rule(verbs="list add disable", bare_ok=False),
    "init": rule("-q --quiet --bare", valued="-b --initial-branch", prefixes="--initial-branch",
                 max_positionals=1),
    "clone": rule("-q --quiet --bare --recursive --recurse-submodules --single-branch --no-tags",
                  valued="-b --branch --depth", prefixes="--branch --depth",
                  min_positionals=1, max_positionals=2),
    "replace": rule("-d --delete", requires="-d --delete"),
    "gc": rule("--auto -q --quiet --no-prune --aggressive", max_positionals=0),
    "repack": rule("-d -q --quiet -l", max_positionals=0),
    "pack-refs": rule("--all --no-prune", max_positionals=0),
    "prune-packed": rule("-n --dry-run -q --quiet", max_positionals=0),
    "maintenance": rule("--quiet", verbs="run", bare_ok=False, max_positionals=0),
    "apply": rule("--check --stat --summary --index --cached -3 --3way -v", min_positionals=1),
    "am": rule("--continue -3 --3way -q --quiet -s --signoff"),
    "format-patch": rule("--stdout", requires="--stdout", count=True),
    "bundle": rule(verbs="verify list-heads", bare_ok=False),
    "hash-object": rule("-w", valued="-t"),
    "write-tree": rule(max_positionals=0),
    "commit-tree": rule(valued="-p -m"),
    # Not --assume-unchanged or --skip-worktree: git then overwrites edits silently.
    "update-index": rule("--refresh --really-refresh -q --add --no-assume-unchanged --no-skip-worktree"),
}

#: Settings that only adjust behaviour. Any other one may name a program
#: (``alias.*``, ``core.fsmonitor``, ``diff.external``, ``core.hooksPath`` ...)
#: that git then runs during a command GitGuard considers read-only.
_HARMLESS_SETTING = re.compile(
    r"user\.(name|email)|init\.defaultbranch|pull\.(rebase|ff)|rebase\.autostash|fetch\.prune"
    r"|push\.(default|autosetupremote|followtags)|merge\.(conflictstyle|ff)|color\..+|advice\..+"
    r"|core\.(autocrlf|eol|filemode|ignorecase|quotepath)|branch\..+\.(remote|merge|rebase)", re.I)


def is_harmless_setting(key: str) -> bool:
    return bool(_HARMLESS_SETTING.fullmatch(key))


# --- matching -----------------------------------------------------------------

def why_not_read_only(argv: list[str]) -> str | None:
    """None if ``argv`` (without ``git``) is known to change nothing, else why not."""
    return _why_no_match(READ_RULES, argv)


def why_not_recoverable(argv: list[str]) -> str | None:
    """None if ``argv`` is known to lose no work, else why not."""
    return _why_no_match(RECOVERABLE_RULES, argv)


def _why_no_match(table: dict, argv: list[str]) -> str | None:
    rules = table.get(argv[0])
    if rules is None:
        return f"`git {argv[0]}` is not a command GitGuard knows"
    try:
        parse(argv, rules)
    except Unrecognized as exc:
        return str(exc)
    return None


def parse(argv: list[str], rules: Rule | list[Rule]) -> Parsed:
    """Match ``argv`` against a rule, or the first that fits of several.

    Raises :class:`Unrecognized`, naming the first token nobody accounted for.
    """
    problem = None
    for candidate in rules if isinstance(rules, list) else [rules]:
        try:
            return _parse_one(argv, candidate)
        except Unrecognized as exc:
            problem = problem or exc
    raise problem or Unrecognized("no rule")


def _parse_one(argv: list[str], rule: Rule) -> Parsed:
    sub, args = argv[0], argv[1:]
    out = Parsed()
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            out.paths = args[i + 1:]
            break
        is_flag = arg in rule.flags or (rule.count and re.fullmatch(r"-[0-9]+", arg))
        is_option = is_flag or arg.startswith("-")
        if is_option and rule.options_first and out.positionals:
            raise Unrecognized(
                f"`{arg}` comes after `{out.positionals[0]}`, where `git {sub}` reads it as a value")
        if is_flag:
            out.flags.append(arg)
        elif not is_option:
            if rule.verbs and not out.verb:
                if arg not in rule.verbs:
                    raise Unrecognized(f"`git {sub} {arg}` is not a form GitGuard knows")
                out.verb = arg
            else:
                out.positionals.append(arg)
        elif arg in rule.valued:
            i += 1
            # A value that looks like an option is ambiguous, so not understood.
            if i >= len(args) or args[i].startswith("-"):
                raise Unrecognized(f"`{arg}` needs a value")
            out.values.append((arg, args[i]))
        elif "=" in arg and arg.split("=", 1)[0] in rule.prefixes:
            name, value = arg.split("=", 1)
            out.values.append((name, value))
        else:
            raise Unrecognized(f"`{arg}` is not an option of `git {sub}` that GitGuard knows")
        i += 1

    everything = out.positionals + (out.paths or [])
    if rule.verbs and not out.verb and (everything or not rule.bare_ok):
        raise Unrecognized(f"`git {sub}` without a known verb is not a form GitGuard knows")
    if rule.max_positionals is not None and len(everything) > rule.max_positionals:
        raise Unrecognized(f"`{everything[rule.max_positionals]}` is one argument more than expected")
    if len(everything) < rule.min_positionals:
        raise Unrecognized(f"`git {sub}` has fewer arguments than expected")
    if rule.pattern:
        for item in everything:
            if not re.fullmatch(rule.pattern, item, re.S):
                raise Unrecognized(f"`{item}` has a form that can do more than a plain `git {sub}`")
    if rule.requires and not rule.requires & set(out.flags):
        raise Unrecognized(f"`git {sub}` needs {' or '.join(sorted(rule.requires))} here")
    return out
