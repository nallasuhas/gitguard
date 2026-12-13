"""Transcript + replay log.

Every run appends a JSON-lines record of the goal and each step (command,
classification, whether it executed, output, and any denial). This gives you a
reviewable history of which commands solved which task, and a `replay` command
that re-prints a past session without touching the repo.

By default the log lives in the git directory, where it cannot be committed.
Credentials in URLs and authorization headers are removed before writing.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field


_URL_LOGIN = re.compile(r"\b([a-z][a-z0-9+.-]*://)([^/\s]*)@", re.I)
_AUTH_HEADER = re.compile(r"(\bauthorization:[ \t]*)(?:(?:basic|bearer|token)[ \t]+)?\S+", re.I)


def redact(text: str) -> str:
    """``text`` without the credentials git is commonly configured with."""
    def hide(match: re.Match) -> str:
        scheme, login = match.groups()
        if scheme.lower().endswith("ssh://") and ":" not in login:
            return match.group()  # just a user name, as in ssh://git@github.com
        return f"{scheme}***@"
    return _AUTH_HEADER.sub(r"\1***", _URL_LOGIN.sub(hide, text))


@dataclass
class TranscriptStep:
    argv: list[str]
    tier: str
    rationale: str
    executed: bool
    exit_code: int | None
    output_preview: str
    denied_reason: str = ""


@dataclass
class TranscriptRecord:
    goal: str
    planner: str
    cwd: str
    started_at: str  # ISO string; passed in by caller (no clock in core)
    steps: list[TranscriptStep] = field(default_factory=list)
    final_summary: str = ""


class Transcript:
    def __init__(self, path: str | None):
        self.path = path

    def write(self, record: TranscriptRecord) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_record_to_dict(record)) + "\n")

    def load(self) -> list[TranscriptRecord]:
        if not self.path or not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                d["steps"] = [TranscriptStep(**s) for s in d.get("steps", [])]
                out.append(TranscriptRecord(**d))
        return out


def _record_to_dict(record: TranscriptRecord) -> dict:
    return _redact_all(asdict(record))


def _redact_all(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_redact_all(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_all(v) for k, v in value.items()}
    return value
