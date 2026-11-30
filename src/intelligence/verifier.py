"""Verify provider citations against the exact evidence sent."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields

from pydantic import ValidationError

from here.intelligence.models import Claim, EvidenceBlock, Extraction, ExtractionKind
from here.intelligence.providers import ProviderResult
from here.memory.models import Citation, EvidenceSnapshot
from here.memory.models import EvidenceBlock as SourceBlock

_SOURCE_FIELDS = tuple(field.name for field in fields(SourceBlock))
_QUOTE_TRANSLATION = str.maketrans("‘’“”", "''\"\"")
_SOURCE_PART = re.compile(r"\s+|\S")
_CLAUSE_BOUNDARY = re.compile(r"(?<=[.!?…])(?=\s|$)|[;\r\n]+")


@dataclass(frozen=True, slots=True)
class Verified:
    claims: tuple[Claim, ...]
    extractions: tuple[Extraction, ...]


@dataclass(frozen=True, slots=True)
class Rejected:
    reasons: tuple[str, ...]


def matches_snapshot(
    sent_blocks: tuple[EvidenceBlock, ...], snapshot: EvidenceSnapshot
) -> bool:
    """Require a one-to-one correspondence including all source metadata."""
    return (
        len(sent_blocks) == len(snapshot.blocks)
        and all(block.id for block in sent_blocks)
        and len({block.id for block in sent_blocks}) == len(sent_blocks)
        and len({(b.meeting_id, b.revision_id, b.segment_id) for b in sent_blocks})
        == len(sent_blocks)
        and all(
            all(getattr(block, name) == getattr(source, name) for name in _SOURCE_FIELDS)
            for block, source in zip(sent_blocks, snapshot.blocks, strict=True)
        )
    )


def _normalize(text: str) -> str:
    return " ".join(text.translate(_QUOTE_TRANSLATION).casefold().split())


@dataclass(frozen=True, slots=True)
class _SourceText:
    normalized: str
    starts: dict[int, int]
    ends: dict[int, int]

    @classmethod
    def from_text(cls, text: str) -> _SourceText:
        parts: list[str] = []
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        position = 0
        for match in _SOURCE_PART.finditer(text):
            original = match.group()
            if original.isspace():
                if not parts:
                    continue
                normalized = " "
            else:
                normalized = original.translate(_QUOTE_TRANSLATION).casefold()
            parts.append(normalized)
            starts[position] = match.start()
            position += len(normalized)
            ends[position] = match.end()
        return cls("".join(parts).rstrip(), starts, ends)

    def find(self, quote: str) -> tuple[int, int] | None:
        normalized_quote = _normalize(quote)
        if not normalized_quote:
            return None
        start = self.normalized.find(normalized_quote)
        while start >= 0:
            end = start + len(normalized_quote)
            # An expansion such as ß → ss must be matched as a whole code point.
            if start in self.starts and end in self.ends:
                return self.starts[start], self.ends[end]
            start = self.normalized.find(normalized_quote, start + 1)
        return None


def _citation(block: EvidenceBlock, span: tuple[int, int] | None = None) -> Citation:
    if span is None:
        return Citation(block.meeting_id, block.revision_id, block.segment_id)
    start, end = span
    return Citation(
        block.meeting_id, block.revision_id, block.segment_id, block.text[start:end], start, end
    )


def _has_literal(text: str, value: str) -> bool:
    # Preserve verbatim values and avoid accepting only part of a name or date.
    if not value or value != value.strip():
        return False
    start = r"(?<!\w)" if re.match(r"\w", value[0]) else ""
    end = r"(?!\w)" if re.match(r"\w", value[-1]) else ""
    return re.search(start + re.escape(value) + end, text) is not None


def _action_clauses(action: str, blocks: tuple[EvidenceBlock, ...]) -> tuple[str, ...]:
    # Keep the original text and trailing sentence punctuation for literal matching.
    return tuple(
        clause
        for block in blocks
        for clause in _CLAUSE_BOUNDARY.split(block.text)
        if _has_literal(clause, action)
    )


def _supported_field(value: str | None, clauses: tuple[str, ...]) -> str | None:
    if value is not None and any(_has_literal(clause, value) for clause in clauses):
        return value
    return None


def _resolve(
    ids: list[str], sent_by_id: dict[str, EvidenceBlock]
) -> tuple[EvidenceBlock, ...] | None:
    if not ids or len(set(ids)) != len(ids) or any(id_ not in sent_by_id for id_ in ids):
        return None
    return tuple(sent_by_id[id_] for id_ in ids)


def verify(
    result: ProviderResult,
    sent_blocks: tuple[EvidenceBlock, ...],
    snapshot: EvidenceSnapshot,
    *,
    kinds: tuple[ExtractionKind, ...] | None = None,
) -> Verified | Rejected:
    """Verify each item mechanically. A single invalid item rejects the result."""
    if not matches_snapshot(sent_blocks, snapshot):
        return Rejected(("snapshot_mismatch",))

    if not isinstance(result, ProviderResult):
        return Rejected(("invalid_result",))
    try:
        # Recheck the schema at the boundary, including results from injected providers.
        result = ProviderResult.model_validate(result.model_dump(warnings=False))
    except ValidationError:
        return Rejected(("invalid_result",))

    sent_by_id = {block.id: block for block in sent_blocks}
    source_text: dict[str, _SourceText] = {}
    claims: list[Claim] = []
    extractions: list[Extraction] = []
    reasons: list[str] = []
    for claim in result.claims:
        blocks = _resolve(claim.evidence_ids, sent_by_id)
        if blocks is None or len(blocks) != len(claim.quotes):
            reasons.append("claim_sources")
            continue
        citations: list[Citation] = []
        for block, quote in zip(blocks, claim.quotes, strict=True):
            if block.id not in source_text:
                source_text[block.id] = _SourceText.from_text(block.text)
            span = source_text[block.id].find(quote)
            if span is None:
                reasons.append("claim_quote")
                break
            citations.append(_citation(block, span))
        else:
            claims.append(Claim(claim.kind, claim.text, tuple(citations), claim.uncertainty))

    for extraction in result.extractions:
        if kinds is not None and extraction.kind not in kinds:
            reasons.append("extraction_kind")
            continue
        blocks = _resolve(extraction.evidence_ids, sent_by_id)
        if blocks is None:
            reasons.append("extraction_sources")
            continue
        if any(
            value is not None and not any(_has_literal(block.text, value) for block in blocks)
            for value in (extraction.text, extraction.owner_text, extraction.due_text)
        ):
            reasons.append("extraction_fields")
            continue
        clauses = _action_clauses(extraction.text, blocks)
        extractions.append(
            Extraction(
                extraction.kind,
                extraction.text,
                tuple(_citation(block) for block in blocks),
                _supported_field(extraction.owner_text, clauses),
                _supported_field(extraction.due_text, clauses),
            )
        )

    if reasons:
        return Rejected(tuple(reasons))
    return Verified(tuple(claims), tuple(extractions))
