"""Which git commands may run without asking.

A command auto-runs only if *every* token in it is understood. Looking for
known-bad flags cannot work: git accepts bundles (``-xdf``), unique
abbreviations (``--outp=f``), negation (``--no-dry-run``) and attached values
(``-e*.n``), so a pattern list and git's own parser always disagree somewhere,
and each disagreement is a command that runs unprompted. Here the burden is
reversed: a flag nobody listed -- including one added by a future git release --
costs the user a prompt, never their work.

When adding a flag, check in git's documentation that it

* cannot write a file, start a program, or change refs or config, and
* is in the right column: ``flags`` take no separate value, ``valued`` flags
  consume the next token, ``prefixes`` are spelled ``--name=value``.

Out of scope: programs named in git *config* (``core.fsmonitor``,
``diff.external``, textconv drivers). Those run for an ordinary ``git diff`` and
have to be disabled where git is launched, not here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ReadRule:
    """The arguments under which one subcommand is known to be read-only."""

    flags: frozenset = frozenset()
    valued: frozenset = frozenset()
    prefixes: frozenset = frozenset()
    #: Most positional arguments allowed; None means any number.
    max_positionals: int | None = None
    #: If set, the first argument must be one of these (``stash list``).
    verbs: frozenset = frozenset()
    #: Whether leaving the verb out is also read-only (``git remote``).
    bare_ok: bool = True
    #: At least one of these must be present (``clean --dry-run``).
    requires: frozenset = frozenset()
    #: Git stops reading options at the first positional, so a later "option" is
    #: really data: ``git config a.b --get`` *sets* a.b to the text "--get".
    options_first: bool = False
    #: Accept ``-5`` as "limit to 5".
    count: bool = False


def _rule(flags: str = "", valued: str = "", prefixes: str = "", verbs: str = "",
          requires: str = "", **kw) -> ReadRule:
    return ReadRule(
        flags=frozenset(flags.split()), valued=frozenset(valued.split()),
        prefixes=frozenset(prefixes.split()), verbs=frozenset(verbs.split()),
        requires=frozenset(requires.split()), **kw)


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

READ_RULES = {
    "status": _rule("--short -s --branch -b -sb --long --porcelain -v --show-stash --ignored -uall -uno",
                    prefixes="--porcelain --untracked-files --ignored"),
    "log": _rule(_LOG, _LOG_VALUED, _LOG_PREFIXES, count=True),
    "show": _rule(_LOG, _LOG_VALUED, _LOG_PREFIXES, count=True),
    "diff": _rule(_DIFF + " --cached --staged --merge-base", prefixes=_DIFF_PREFIXES),
    "shortlog": _rule("-s -n -e -sn -ns -sne --summary --numbered --email --all --no-merges",
                      prefixes="--since --until"),
    "blame": _rule("-w -s -e -l -t --show-email --porcelain", valued="-L"),
    "grep": _rule("-n -i -l -c -w -h -H -E -F -P -v -q -ni -in -nw -il --line-number --ignore-case "
                  "--files-with-matches --name-only --count --word-regexp --cached --heading --break "
                  "--show-function -p", valued="-e -A -B -C"),

    "branch": _rule("--list -l -a -r -v -vv -av -avv -rv --all --remotes --verbose --show-current",
                    valued="--contains --no-contains --merged --no-merged --points-at",
                    prefixes="--contains --merged --no-merged --sort --format", max_positionals=0),
    "tag": _rule("--list -l -n", valued="--contains --points-at", prefixes="--sort --format",
                 max_positionals=0),
    "remote": _rule("-v --verbose --push --all", verbs="get-url show", max_positionals=1),
    "config": _rule("--get --get-all --get-regexp --list -l --global --local --system "
                    "--show-origin --show-scope --name-only --null -z", max_positionals=2, options_first=True,
                    requires="--get --get-all --get-regexp --list -l"),
    "stash": _rule("-p --patch --stat --name-only --oneline", verbs="list show", bare_ok=False,
                   max_positionals=1),
    "reflog": _rule("--oneline --all", valued="-n", prefixes="--date", verbs="show", count=True),
    "submodule": _rule("--recursive --cached", verbs="status summary"),
    "bisect": _rule(verbs="log", bare_ok=False, max_positionals=0),
    # One argument reads the ref; two arguments write it.
    "symbolic-ref": _rule("--short -q --quiet", max_positionals=1),
    # Never with -f in any form, so git cannot delete whatever else is said.
    "clean": _rule("-n --dry-run -d -x -X -q --quiet -nd -dn -ndx -nx", valued="-e --exclude",
                   prefixes="--exclude", requires="-n --dry-run -nd -dn -ndx -nx"),
    "replace": _rule("-l --list", max_positionals=0),

    "rev-parse": _rule("--verify --short --abbrev-ref --symbolic --symbolic-full-name --show-toplevel "
                       "--git-dir --git-common-dir --is-inside-work-tree --is-bare-repository "
                       "--show-prefix -q --quiet", prefixes="--short --abbrev-ref"),
    "rev-list": _rule("--count --left-right --oneline --all --merges --no-merges --first-parent --reverse",
                      valued="-n --max-count --since --until --author",
                      prefixes="--max-count --since --until --author", count=True),
    "merge-base": _rule("--all --is-ancestor --octopus --fork-point"),
    "name-rev": _rule("--tags --name-only --always"),
    "describe": _rule("--tags --all --always --long --exact-match --contains --dirty",
                      valued="--match", prefixes="--abbrev --match"),
    "cherry": _rule("-v"),
    "cat-file": _rule("-t -s -e -p"),
    "ls-files": _rule("-c --cached -m --modified -d --deleted -o --others -s --stage -u --unmerged -t "
                      "-i --ignored --exclude-standard --full-name -z"),
    "ls-tree": _rule("-r -t -d -l --long --name-only --name-status --full-name --full-tree -z"),
    "show-ref": _rule("--heads --branches --tags --head --hash -s --verify --quiet -q -d --dereference"),
    "for-each-ref": _rule(prefixes="--format --sort --count --merged --contains"),
    "count-objects": _rule("-v -vH -H"),
    "check-ignore": _rule("-v --verbose -n --non-matching"),
    "check-attr": _rule("-a --all"),
    "version": _rule("--build-options", max_positionals=0),
}


def why_not_read_only(argv: list[str]) -> str | None:
    """Return None if ``argv`` (without ``git``) is known to be read-only.

    Otherwise return what stopped us, phrased to finish "asking because ...".
    """
    sub, args = argv[0], argv[1:]
    rule = READ_RULES.get(sub)
    if rule is None:
        return f"`git {sub}` is not on the read-only list"

    seen = set()
    positionals = []
    only_paths = False  # true after `--`: nothing further is an option
    i = 0
    while i < len(args):
        arg = args[i]
        if only_paths or not arg.startswith("-"):
            positionals.append(arg)
        elif arg == "--":
            only_paths = True
        elif rule.options_first and positionals:
            return f"`{arg}` comes after `{positionals[0]}`, where `git {sub}` reads it as a value"
        elif arg in rule.flags or (rule.count and re.fullmatch(r"-[0-9]+", arg)):
            seen.add(arg)
        elif arg in rule.valued:
            i += 1
            # A value that looks like an option is ambiguous, so not understood.
            if i >= len(args) or args[i].startswith("-"):
                return f"`{arg}` needs a value"
        elif "=" in arg and arg.split("=", 1)[0] in rule.prefixes:
            pass
        else:
            return f"`{arg}` is not a known read-only option of `git {sub}`"
        i += 1

    if rule.verbs:
        if positionals:
            verb = positionals.pop(0)
            if verb not in rule.verbs:
                return f"`git {sub} {verb}` is not on the read-only list"
        elif not rule.bare_ok:
            return f"plain `git {sub}` is not read-only"
    if rule.max_positionals is not None and len(positionals) > rule.max_positionals:
        return f"`{positionals[rule.max_positionals]}` makes `git {sub}` do more than read"
    if rule.requires and not rule.requires & seen:
        return f"`git {sub}` is only read-only with {' or '.join(sorted(rule.requires))}"
    return None
