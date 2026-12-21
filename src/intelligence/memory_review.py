"""A disposable index of sentence and evidence offsets in a saved transcript."""

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256

from here.intelligence import assistant_notes as notes
from here.intelligence.memory_changes import Change
from here.intelligence.memory_signals import parse

_KINDS = ("open", "done", "cancel", "reopen", "decision", "budget", "date", "owner", "commitment")
_BREAK = re.compile(r"(?<=[.!?;])\s+|[\r\n]+")
_Record = tuple[str, tuple[Change, ...]]
_SPEAKER = re.compile(r"(?im)^(?:(?:speaker|hablante|persona|voz)[ _-]?)?(?:[A-Z]|\d+):\s+")


@dataclass(frozen=True)
class TargetedChange(Change):
    """Only the final consolidator can propose an exact cross-meeting target."""

    target: str


def spoken(text: str) -> str:
    return _SPEAKER.sub("", text).strip()


def _sentences(text: str) -> Iterator[tuple[int, str]]:
    # Match the live detector's boundaries, preserving Python character offsets.
    start = 0
    for boundary in _BREAK.finditer(text):
        line = text[start : boundary.start()]
        if line.strip():
            yield start + len(line) - len(line.lstrip()), line.strip()
        start = boundary.end()
    line = text[start:]
    if line.strip():
        yield start + len(line) - len(line.lstrip()), line.strip()


def _local(line: str) -> bool:
    raw = notes.normalized(line.strip(" !;."))
    if notes._RECALL.fullmatch(notes._RECALL_START.sub("", raw)):
        return False
    return bool(
        notes._TASK.match(raw)
        or notes._DONE.match(raw)
        or notes._ASSIGNED.fullmatch(raw)
        or notes._DECISION.match(raw)
        or parse(line)
    )


def _span(line: str, phrase: str) -> tuple[int, int] | None:
    if phrase != phrase.strip() or not any(c.isalnum() for c in phrase):
        return None
    match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", line, re.I)
    return match.span() if match else None


def _encode(change: Change) -> list[int | str] | None:
    if change.kind not in _KINDS or len(change.quote) > 400:
        return None
    subject = _span(change.quote, change.subject)
    value = _span(change.quote, change.value) if change.value else (0, 0)
    if not subject or not value or (not change.value and change.kind not in _KINDS[:4]):
        return None
    offsets: list[int | str] = [_KINDS.index(change.kind), *subject, *value]
    if isinstance(change, TargetedChange):
        if (
            change.kind not in ("done", "cancel", "reopen")
            or change.value
            or not change.target.strip()
            or len(change.target) > 250
            or not change.target.isprintable()
        ):
            return None
        offsets.append(change.target)
    return offsets


def _digest(text: str, revision_id: str, rows: list) -> str:
    # Detect stale transcripts and damaged indexes, including missing rows.
    digest = sha256(text.encode("utf-8"))
    digest.update(json.dumps([revision_id, rows], separators=(",", ":")).encode("ascii"))
    return digest.hexdigest()


def review(text: str, revision_id: str, hints: tuple[Change, ...] = ()) -> dict:
    """Keep only exact final sentences, never a draft or a separate copy of the quote."""
    evidence: dict[str, list[list[int | str]]] = defaultdict(list)
    for hint in hints:
        if (offsets := _encode(hint)) and offsets not in evidence[hint.quote]:
            evidence[hint.quote].append(offsets)
    rows = []
    version = 1
    for start, line in _sentences(text):
        if len(line) > 400 or "?" in line or "¿" in line:
            continue
        matches = evidence.get(line, [])
        if matches or _local(line):
            if any(len(item) == 6 for item in matches):
                version = 2
            rows.append([start, start + len(line), matches])
    return {
        "version": version,
        "revision": revision_id,
        "rows": rows,
        "digest": _digest(text, revision_id, rows),
    }


def _decode(line: str, offsets: list, version: int) -> Change:
    if not isinstance(offsets, list) or not all(type(n) is int for n in offsets[:5]):
        raise ValueError
    kind, a, b, c, d = offsets[:5]
    if len(offsets) != 5 and (version != 2 or len(offsets) != 6 or not isinstance(offsets[5], str)):
        raise ValueError
    if not 0 <= kind < len(_KINDS) or not 0 <= a < b <= len(line) or not 0 <= c <= d <= len(line):
        raise ValueError
    change = Change(_KINDS[kind], line[a:b], line[c:d], line)
    if len(offsets) == 6:
        change = TargetedChange(change.kind, change.subject, change.value, line, offsets[5])
    if _encode(change) != offsets:
        raise ValueError
    return change


def recall(text: str, revision_id: str, index: object) -> list[_Record]:
    """Replay in source order. Rebuild locally without hints on any index mismatch."""
    try:
        if (
            not isinstance(index, dict)
            or type(index.get("version")) is not int
            or index["version"] not in (1, 2)
            or index.get("revision") != revision_id
            or not isinstance(rows := index.get("rows"), list)
            or len(rows) > len(text)
            or index.get("digest") != _digest(text, revision_id, rows)
        ):
            raise ValueError
        records = []
        sentences = _sentences(text)
        for start, end, hints in rows:
            if type(start) is not int or type(end) is not int or not isinstance(hints, list):
                raise ValueError
            if not (0 <= start < end <= len(text) and end - start <= 400):
                raise ValueError
            offset, line = next((i, s) for i, s in sentences if i >= start)
            if offset != start or end != start + len(line) or "?" in line or "¿" in line:
                raise ValueError
            records.append((line, tuple(_decode(line, item, index["version"]) for item in hints)))
        return records
    except (TypeError, ValueError, StopIteration, RecursionError):
        return [
            (line, ())
            for _, line in _sentences(text)
            if len(line) <= 400 and "?" not in line and "¿" not in line and _local(line)
        ]
