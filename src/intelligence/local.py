"""Verbatim evidence and conservative local extraction."""

from __future__ import annotations

import re
from collections.abc import Iterable

from here.intelligence.models import Answer, Claim, EvidenceBlock, Extraction, ExtractionKind
from here.intelligence.retrieval import RetrievalResult
from here.memory.models import Citation

LOCAL_EVIDENCE_LABEL = "Evidencia local"
LOCAL_CANDIDATE_LABEL = "Candidato detectado"
ABSTENTION = "No encontré evidencia suficiente en las reuniones seleccionadas"

_SENTENCE = re.compile(r"[^.!?\r\n]+[.!?]?")
_CLAUSE = re.compile(r"[^;]+")
_UNCERTAIN_SENTENCE = re.compile(
    r"\b(?:si|if|unless|whether|quizás?|tal vez|maybe|perhaps|"
    r"podr[ií]a\w*|debería\w*|would|could|might|"
    r"supongamos|imaginemos|suppose)\b|[¿?«»“”\"]|(?<!\w)['‘]",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:no|nunca|jamás|not|never|without)\b|n['’]t\b", re.IGNORECASE)
_PATTERNS: dict[ExtractionKind, re.Pattern[str]] = {
    "decision": re.compile(
        r"^(?:acordamos|decidimos|se aprobó|we agreed|we decided|it was approved)\s+\w",
        re.IGNORECASE,
    ),
    "task": re.compile(
        r"\b(?:hay que|tiene que|debe|must|will do)\s+(?P<action>\w)", re.IGNORECASE
    ),
    "blocker": re.compile(
        r"\b(?:está(?:n)? bloquead[oa]s?\b|(?:is|are) blocked\b|"
        r"blocker\s*:\s*\w|waiting on\s+\w)",
        re.IGNORECASE,
    ),
}
_OWNER = re.compile(
    r"^(?P<name>[^\W\d_]+(?:[ \t]+[^\W\d_]+){0,3})"
    r"[ \t]+(?i:debe|tiene que|must|will do)\s+(?!(?i:be|ser)\b)\w",
)
_NON_NAME = frozenset(
    "alguien el ella ellos ellas la las lo los se yo nos nosotros nosotras "
    "algunas algunos nadie you he she they we i it the someone somebody everyone nobody".split()
)
_DUE = re.compile(
    r"\b(?:el (?:lunes|martes|miércoles|jueves|viernes|sábado|domingo)|"
    r"(?:by|on) (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|"
    r"mañana|tomorrow)\b(?=[.!?]?\s*$)",
    re.IGNORECASE,
)
_SCHEDULE_MODIFIER = re.compile(
    r"\b(?:scheduled|planned|programad[oa]s?|previst[oa]s?)\s*$",
    re.IGNORECASE,
)

_RELATIVE_CLAUSE = re.compile(r"\w+\s+\S.*?\s+(?:que|that|which|who)\s+\w", re.IGNORECASE)


def _cite(block: EvidenceBlock, start: int, end: int) -> Citation:
    return Citation(
        meeting_id=block.meeting_id,
        revision_id=block.revision_id,
        segment_id=block.segment_id,
        quote=block.text[start:end],
        start_char=start,
        end_char=end,
    )


def evidence_answer(retrieval: RetrievalResult) -> Answer:
    """Show evidence verbatim so readers can judge it against the original."""
    claims = tuple(
        Claim("evidence", block.text, (_cite(block, 0, len(block.text)),))
        for block in retrieval.blocks
        if block.text.strip()
    )
    if not claims:
        return Answer(
            coverage=retrieval.coverage, message=ABSTENTION, status="insufficient_evidence"
        )
    return Answer(coverage=retrieval.coverage, claims=claims)


def _owner_text(text: str) -> str | None:
    owner = _OWNER.match(text)
    if owner is None:
        return None
    name = owner["name"]
    if any(not part[0].isupper() or part.lower() in _NON_NAME for part in name.split()):
        return None
    return name


def _due_text(text: str) -> str | None:
    match = _DUE.search(text)
    if match is None or _SCHEDULE_MODIFIER.search(text, 0, match.start()):
        return None
    task = _PATTERNS["task"].search(text, 0, match.start())
    # Start at the action to exclude the que in hay que and tiene que.
    if task and _RELATIVE_CLAUSE.match(text, task.start("action"), match.start()):
        return None
    return match.group()


def detect_candidates(
    blocks: Iterable[EvidenceBlock], kinds: Iterable[ExtractionKind]
) -> list[Extraction]:
    """Find explicitly signaled candidates and deduplicate their literal citations."""
    patterns = tuple((kind, _PATTERNS[kind]) for kind in dict.fromkeys(kinds))
    sources: dict[tuple[ExtractionKind, str], dict[Citation, None]] = {}
    for block in blocks:
        for sentence in _SENTENCE.finditer(block.text):
            if _UNCERTAIN_SENTENCE.search(sentence.group()):
                continue
            for clause in _CLAUSE.finditer(block.text, sentence.start(), sentence.end()):
                raw = clause.group()
                excerpt = raw.strip()
                if not excerpt or _NEGATION.search(excerpt):
                    continue
                start = clause.start() + len(raw) - len(raw.lstrip())
                for kind, pattern in patterns:
                    if pattern.search(excerpt):
                        citation = _cite(block, start, start + len(excerpt))
                        sources.setdefault((kind, excerpt), {})[citation] = None

    return [
        Extraction(
            kind,
            text,
            tuple(citations),
            owner_text=_owner_text(text) if kind == "task" else None,
            due_text=_due_text(text) if kind == "task" else None,
        )
        for (kind, text), citations in sources.items()
    ]
