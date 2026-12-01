"""Persist and reuse checked answers in the composed memory catalog."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import Event, Lock
from typing import Any, cast
from uuid import uuid4

from here.intelligence.models import (
    Answer,
    Budget,
    Claim,
    Coverage,
    Extraction,
    ExtractionRequest,
    QuestionRequest,
    VerificationFailed,
)
from here.intelligence.providers import IntelligenceProvider, _Usage
from here.intelligence.retrieval import Retriever
from here.intelligence.service import (
    _STALE_EVIDENCE,
    IntelligenceService,
    _cancelled,
    _Execution,
    _insufficient,
    _Preparation,
    _Progress,
    _Request,
)
from here.intelligence.verifier import matches_snapshot
from here.memory.database import IntegrityFailure, LibraryError, open_library
from here.memory.models import Citation, CitationTarget, MeetingStatus, SuppressionSnapshot
from here.memory.repository import _PORTABLE_ANSWER_SCOPE_KEY, MemoryRepository
from here.memory.search import SearchService
from here.memory.service import InvalidInput, MemoryService, NotFound, catalog_read_view

_Inventory = tuple[tuple[str, str, str], ...]
_EXTRACTIONS = frozenset(("decision", "task", "blocker"))


@dataclass(frozen=True, slots=True)
class ProductResult:
    answer: Answer
    cached: bool = False
    answer_id: str | None = None
    historical: bool = False
    source_meeting_ids: tuple[str, ...] = ()
    request: QuestionRequest | ExtractionRequest | None = None
    original_question: str | None = None


@dataclass(frozen=True, slots=True)
class ProductPresentation:
    result: ProductResult
    targets: dict[Citation, CitationTarget]


class ProductCancellation(Event):
    """One request's cancellation and durable commit decision."""

    def __init__(self) -> None:
        super().__init__()
        self._decision = Lock()
        self._commit_claimed = False

    def request_cancel(self) -> bool:
        with self._decision:
            if self._commit_claimed:
                return False
            super().set()
            return True

    def set(self) -> None:
        self.request_cancel()

    def _claim_commit(self) -> bool:
        with self._decision:
            if self.is_set():
                return False
            self._commit_claimed = True
            return True


class _PublicationCancelled(Exception):
    """Roll back when cancellation wins before returning the transaction body."""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _cache_key(prepared: _Preparation) -> str:
    identity = (
        "here-answers-1",
        asdict(prepared.request),
        prepared.provider_identity,
        prepared.model,
        prepared.prompt_version,
        prepared.schema_version,
        [
            (block.meeting_id, block.revision_id, block.segment_id, block.content_hash)
            for block in prepared.retrieval.blocks
        ],
        asdict(prepared.retrieval.coverage),
    )
    return hashlib.sha256(_json(identity).encode("utf-8")).hexdigest()


def _source_ids(inventory: _Inventory) -> tuple[str, ...]:
    return tuple(sorted({meeting for meeting, _, _ in inventory}))


def _stored_request(row: sqlite3.Row, data: dict[str, Any]) -> _Request:
    for key in ("meeting_ids", "kinds"):
        if key in data:
            data[key] = tuple(data[key])
    data["statuses"] = tuple(MeetingStatus(status) for status in data["statuses"])
    data["budget"] = Budget(**data["budget"])
    if "meeting_id" in data:
        return ExtractionRequest(**data)
    return QuestionRequest(question=row["question"], **data)


def _inventory(row: sqlite3.Row) -> _Inventory:
    parsed = json.loads(row["source_inventory_json"])
    if (
        not isinstance(parsed, list)
        or not parsed
        or any(
            not isinstance(item, list)
            or len(item) != 3
            or any(not isinstance(value, str) for value in item)
            for item in parsed
        )
    ):
        raise IntegrityFailure("Invalid stored answer source inventory")
    inventory = tuple((meeting, revision, digest) for meeting, revision, digest in parsed)
    if inventory != tuple(sorted(set(inventory))):
        raise IntegrityFailure("Invalid stored answer source inventory")
    return inventory


class AnswerStore:
    def __init__(self, memory: MemoryService) -> None:
        self._memory = memory

    @contextmanager
    def _read(self) -> Iterator[tuple[MemoryRepository, SuppressionSnapshot]]:
        with closing(open_library(self._memory.data_dir)) as library:
            with catalog_read_view(library) as suppression:
                yield MemoryRepository(library), suppression

    @staticmethod
    def _has_answers(repo: MemoryRepository) -> bool:
        # A catalog opened for reading before its first M4 write may predate this table.
        return (
            repo.library.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='answers'"
            ).fetchone()
            is not None
        )

    def find_cached(self, key: str, prepared: _Preparation) -> ProductResult | None:
        with self._read() as (repo, suppression):
            if not self._has_answers(repo):
                return None
            rows = repo.library.execute(
                "SELECT * FROM answers WHERE cache_key=? AND status='completed' "
                "ORDER BY rowid DESC",
                (key,),
            )
            for row in rows:
                result = self._load(repo, suppression, row, cached=True)
                if result is not None:
                    if self._memory._revalidate_answer_evidence(
                        repo, prepared.retrieval.snapshot, suppression
                    ):
                        return result
                    return None
            return None

    def get_answer(self, answer_id: str) -> ProductResult | None:
        with self._read() as (repo, suppression):
            return self._get_in_view(repo, suppression, answer_id)

    def _get_in_view(
        self,
        repo: MemoryRepository,
        suppression: SuppressionSnapshot,
        answer_id: str,
        *,
        cached: bool = False,
    ) -> ProductResult | None:
        if not self._has_answers(repo):
            return None
        row = repo.library.execute(
            "SELECT * FROM answers WHERE id=? AND status IN ('completed','historical')",
            (answer_id,),
        ).fetchone()
        if row is None:
            return None
        return self._load(repo, suppression, row, cached=cached and row["status"] == "completed")

    def present(self, result: ProductResult) -> ProductPresentation | None:
        if result.answer.status != "ok":
            return ProductPresentation(result, {}) if result.answer_id is None else None
        if result.answer_id is None:
            return None
        with self._read() as (repo, suppression):
            current = self._get_in_view(repo, suppression, result.answer_id, cached=result.cached)
            if current is None:
                return None
            targets: dict[Citation, CitationTarget] = {}
            items: tuple[Claim | Extraction, ...] = (
                *current.answer.claims,
                *current.answer.extractions,
            )
            for item in items:
                for citation in item.citations:
                    if citation in targets:
                        continue
                    try:
                        self._memory._validate_citation(citation)
                        targets[citation] = self._memory._resolve_citation_in_view(
                            citation, repo, suppression
                        )
                    except (NotFound, InvalidInput):
                        return None
            return ProductPresentation(current, targets)

    def history(self) -> tuple[ProductResult, ...]:
        with self._read() as (repo, suppression):
            if not self._has_answers(repo):
                return ()
            rows = repo.library.execute(
                "SELECT * FROM answers WHERE status='historical' ORDER BY created_at DESC,id"
            )
            return tuple(
                result for row in rows if (result := self._load(repo, suppression, row)) is not None
            )

    @staticmethod
    def _load(
        repo: MemoryRepository,
        suppression: SuppressionSnapshot,
        row: sqlite3.Row,
        *,
        cached: bool = False,
    ) -> ProductResult | None:
        inventory = _inventory(row)
        suppressed = set(suppression.suppressed_meeting_ids)
        for meeting, revision, digest in inventory:
            if (
                meeting in suppressed
                or repo.library.execute(
                    """
                SELECT 1 FROM meetings m JOIN transcript_revisions r ON r.meeting_id=m.id
                WHERE m.id=? AND r.id=? AND r.content_hash=? AND m.status!='deleting'
                """,
                    (meeting, revision, digest),
                ).fetchone()
                is None
            ):
                return None

        claims = []
        extractions = []
        sources = {(meeting, revision) for meeting, revision, _ in inventory}
        for claim in repo.library.execute(
            "SELECT * FROM claims WHERE answer_id=? ORDER BY ordinal", (row["id"],)
        ):
            citations = []
            for citation in repo.library.execute(
                """
                SELECT c.meeting_id,c.revision_id,c.segment_id,c.quote,c.start_char,c.end_char,
                       s.id AS resolved
                FROM claim_citations c
                LEFT JOIN segments s ON s.id=c.segment_id AND s.revision_id=c.revision_id
                WHERE c.claim_id=? ORDER BY c.ordinal
                """,
                (claim["id"],),
            ):
                fields = dict(citation)
                if (
                    fields.pop("resolved") is None
                    or (fields["meeting_id"], fields["revision_id"]) not in sources
                ):
                    return None
                citations.append(Citation(**fields))
            if not citations:
                return None
            if claim["kind"] in _EXTRACTIONS:
                extractions.append(
                    Extraction(
                        claim["kind"],
                        claim["text"],
                        tuple(citations),
                        claim["owner_text"],
                        claim["due_text"],
                    )
                )
            else:
                claims.append(
                    Claim(
                        claim["kind"], claim["text"], tuple(citations), bool(claim["uncertainty"])
                    )
                )
        if not claims and not extractions:
            return None
        answer = Answer(
            mode=row["mode"],
            model=row["model"],
            coverage=Coverage(**json.loads(row["coverage_json"])),
            claims=tuple(claims),
            extractions=tuple(extractions),
            message=row["message"],
        )
        scope = json.loads(row["scope_json"])
        has_portable_question = scope.get(_PORTABLE_ANSWER_SCOPE_KEY)
        portable = type(has_portable_question) is bool
        return ProductResult(
            answer,
            cached and not portable,
            row["id"],
            row["status"] == "historical",
            _source_ids(inventory),
            request=None if portable else _stored_request(row, scope),
            original_question=row["question"] if has_portable_question is True else None,
        )

    def save(self, execution: _Execution, key: str, cancellation: Event) -> ProductResult:
        prepared = execution.preparation
        request = prepared.request
        answer = execution.answer
        if cancellation.is_set():
            return ProductResult(_cancelled(request))
        if not matches_snapshot(prepared.retrieval.blocks, prepared.retrieval.snapshot):
            return _stale(request)
        inventory = tuple(
            sorted(
                {
                    (block.meeting_id, block.revision_id, block.content_hash)
                    for block in prepared.retrieval.snapshot.blocks
                }
            )
        )
        answer_id = str(uuid4())

        def claim_commit() -> None:
            accepted = (
                cancellation._claim_commit()
                if isinstance(cancellation, ProductCancellation)
                else not cancellation.is_set()
            )
            if not accepted:
                raise _PublicationCancelled

        try:
            with self._memory._operation() as repo, repo.transaction():
                try:
                    current = self._memory._revalidate_answer_evidence(
                        repo, prepared.retrieval.snapshot
                    )
                except LibraryError:
                    current = False
                if cancellation.is_set():
                    raise _PublicationCancelled
                if not current:
                    return _stale(request)
                self._insert(repo, execution, answer_id, key, inventory)
                repo._guard_commit(claim_commit)
        except _PublicationCancelled:
            return ProductResult(_cancelled(request))
        except LibraryError:
            if cancellation.is_set():
                return ProductResult(_cancelled(request))
            raise
        return ProductResult(
            answer, answer_id=answer_id, source_meeting_ids=_source_ids(inventory), request=request
        )

    @staticmethod
    def _insert(
        repo: MemoryRepository,
        execution: _Execution,
        answer_id: str,
        key: str,
        inventory: _Inventory,
    ) -> None:
        prepared = execution.preparation
        answer = execution.answer
        request_data = asdict(prepared.request)
        question = request_data.pop("question", "")
        usage = execution.usage or _Usage()
        repo.library.execute(
            """
            INSERT INTO answers (
                id,question,mode,provider,model,prompt_version,schema_version,scope_json,
                coverage_json,source_inventory_json,status,message,created_at,cache_key,
                input_tokens,output_tokens,total_tokens,cached_input_tokens,cost
            ) VALUES (?,?,?,?,?,?,?,?,?,?,'completed',?,?,?,?,?,?,?,?)
            """,
            (
                answer_id,
                question,
                answer.mode,
                prepared.provider_identity,
                prepared.model,
                prepared.prompt_version,
                prepared.schema_version,
                _json(request_data),
                _json(asdict(answer.coverage)),
                _json(inventory),
                answer.message,
                datetime.now(timezone.utc).isoformat(),
                key,
                usage.input_tokens,
                usage.output_tokens,
                usage.total_tokens,
                usage.cached_input_tokens,
                usage.cost,
            ),
        )
        blocks = {
            (block.meeting_id, block.revision_id, block.segment_id)
            for block in prepared.retrieval.snapshot.blocks
        }
        items: tuple[Claim | Extraction, ...] = (*answer.claims, *answer.extractions)
        for ordinal, claim in enumerate(items):
            claim_id = str(uuid4())
            is_claim = isinstance(claim, Claim)
            repo.library.execute(
                "INSERT INTO claims ("
                "id,answer_id,kind,text,owner_text,due_text,uncertainty,ordinal) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    claim_id,
                    answer_id,
                    claim.kind,
                    claim.text,
                    None if is_claim else cast(Extraction, claim).owner_text,
                    None if is_claim else cast(Extraction, claim).due_text,
                    int(cast(Claim, claim).uncertainty) if is_claim else 0,
                    ordinal,
                ),
            )
            for position, citation in enumerate(claim.citations):
                source = (citation.meeting_id, citation.revision_id, citation.segment_id)
                if source not in blocks:
                    raise IntegrityFailure("Answer citation does not belong to prepared evidence")
                repo.library.execute(
                    """
                    INSERT INTO claim_citations (
                        claim_id,meeting_id,revision_id,segment_id,quote,start_char,end_char,ordinal
                    ) VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        claim_id,
                        *source,
                        citation.quote,
                        citation.start_char,
                        citation.end_char,
                        position,
                    ),
                )


def _stale(request: _Request) -> ProductResult:
    if request.mode == "provider":
        raise VerificationFailed(_STALE_EVIDENCE)
    return ProductResult(_insufficient(request))


class ProductIntelligence:
    """The shared B entry point for explicit ask, extract, and answer history."""

    def __init__(self, memory: MemoryService, *, provider: IntelligenceProvider | None = None):
        search = SearchService(lambda: open_library(memory.data_dir))
        self._service = IntelligenceService(Retriever(search), provider=provider)
        self._store = AnswerStore(memory)

    def ask(
        self, request: QuestionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> ProductResult:
        return self._run(request, cancellation, progress)

    def extract(
        self, request: ExtractionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> ProductResult:
        return self._run(request, cancellation, progress)

    def get_answer(self, answer_id: str) -> ProductResult | None:
        return self._store.get_answer(answer_id)

    def history(self) -> tuple[ProductResult, ...]:
        return self._store.history()

    def present(self, result: ProductResult) -> ProductPresentation | None:
        return self._store.present(result)

    def _run(
        self, request: _Request, cancellation: Event, progress: _Progress | None
    ) -> ProductResult:
        prepared = self._service._prepare(request, cancellation, progress)
        if isinstance(prepared, Answer):
            return ProductResult(prepared)

        def use_prepared() -> ProductResult:
            bound = self._service._bind_provider(prepared, for_publication=True)
            key = _cache_key(bound)
            if cancellation.is_set():
                return ProductResult(_cancelled(request))
            if bound.retrieval.blocks:
                try:
                    cached = self._store.find_cached(key, bound)
                except LibraryError:
                    if cancellation.is_set():
                        return ProductResult(_cancelled(request))
                    return _stale(request)
                if cancellation.is_set():
                    return ProductResult(_cancelled(request))
                if cached is not None:
                    if cancellation.is_set():
                        return ProductResult(_cancelled(request))
                    return cached
            execution = self._service._execute(bound, cancellation)
            if execution.answer.status != "ok":
                return ProductResult(execution.answer)
            return self._store.save(execution, key, cancellation)

        result = self._service._with_provider_settings(request, cancellation, use_prepared)
        return ProductResult(result) if isinstance(result, Answer) else result
