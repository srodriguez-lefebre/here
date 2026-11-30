"""Dispatch grounded requests and publish only revalidated evidence."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from threading import Event

from here.intelligence.local import ABSTENTION, detect_candidates, evidence_answer
from here.intelligence.models import (
    Answer,
    Coverage,
    ExtractionRequest,
    ProviderUnavailable,
    QuestionRequest,
)
from here.intelligence.retrieval import RetrievalResult, Retriever
from here.memory.database import LibraryError
from here.memory.service import InvalidInput

_Request = QuestionRequest | ExtractionRequest
_Progress = Callable[[Coverage], None]
_SUMMARY_BATCH_SIZE = 6


class IntelligenceService:
    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever

    def ask(
        self, request: QuestionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> Answer:
        return self._run(request, cancellation, progress)

    def extract(
        self, request: ExtractionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> Answer:
        return self._run(request, cancellation, progress)

    def _run(
        self, request: _Request, cancellation: Event, progress: _Progress | None
    ) -> Answer:
        cancelled = Answer(mode=request.mode, status="cancelled")
        if cancellation.is_set():
            return cancelled
        if request.mode == "provider":
            raise ProviderUnavailable("Provider mode is unavailable")

        insufficient = Answer(message=ABSTENTION, status="insufficient_evidence")
        try:
            retrieval = self._collect(request, cancellation, progress)
        except InvalidInput as error:
            if error.reason != "corpus_changed":
                raise
            return cancelled if cancellation.is_set() else insufficient

        if retrieval is None or cancellation.is_set():
            return cancelled

        if isinstance(request, ExtractionRequest):
            candidates = tuple(detect_candidates(retrieval.blocks, request.kinds))
            answer = (
                Answer(coverage=retrieval.coverage, extractions=candidates)
                if candidates
                else replace(insufficient, coverage=retrieval.coverage)
            )
        else:
            answer = evidence_answer(retrieval)

        if cancellation.is_set():
            return cancelled
        try:
            current = not retrieval.blocks or self._retriever.revalidate(retrieval.snapshot)
        except LibraryError:
            current = False
        if cancellation.is_set():
            return cancelled
        return answer if current else insufficient

    def _collect(
        self, request: _Request, cancellation: Event, progress: _Progress | None
    ) -> RetrievalResult | None:
        if isinstance(request, QuestionRequest) and request.purpose == "match":
            retrieval = self._retriever.retrieve(request)
            if progress is not None and not cancellation.is_set():
                progress(retrieval.coverage)
            return retrieval

        blocks = []
        source_blocks = []
        meetings: set[str] = set()
        truncated = False
        degraded = False
        first = None
        coverage = Coverage()
        for batch, omitted in self._summary_batches(request, cancellation):
            if first is None:
                first = batch.snapshot
            blocks.extend(
                replace(block, id=f"E{index}")
                for index, block in enumerate(batch.blocks, start=len(blocks) + 1)
            )
            source_blocks.extend(batch.snapshot.blocks)
            meetings.update(block.meeting_id for block in batch.blocks)
            truncated |= omitted
            degraded |= batch.coverage.degraded
            coverage = Coverage(
                len(blocks), len(meetings), truncated or batch.coverage.truncated, degraded
            )
            if progress is not None and not cancellation.is_set():
                progress(coverage)

        # A cancelled request never publishes or revalidates this partial collection.
        if first is None:
            return None
        snapshot = replace(
            first,
            query=replace(
                first.query,
                per_meeting=request.budget.per_meeting,
                total=request.budget.total,
                evidence_chars=request.budget.evidence_chars,
            ),
            blocks=tuple(source_blocks),
            truncated=coverage.truncated,
            degraded=coverage.degraded,
            next_ordinal=None,
        )
        return RetrievalResult(tuple(blocks), coverage, snapshot)

    def _summary_batches(
        self, request: _Request, cancellation: Event
    ) -> Iterator[tuple[RetrievalResult, bool]]:
        remaining = min(request.budget.total, request.budget.per_meeting)
        remaining_chars = request.budget.evidence_chars
        after_ordinal = None
        revision_id = None
        while remaining and remaining_chars and not cancellation.is_set():
            limit = min(_SUMMARY_BATCH_SIZE, remaining)
            budget = replace(
                request.budget, per_meeting=limit, total=limit, evidence_chars=remaining_chars
            )
            batch = self._retriever.retrieve(
                replace(request, budget=budget), after_ordinal=after_ordinal, revision_id=revision_id
            )
            after_ordinal = batch.snapshot.next_ordinal
            revision_id = batch.snapshot.revision_id
            # The cursor advances past considered rows, including oversized rows.
            # Only admitted evidence consumes slots, even if an entire batch is skipped.
            omitted = batch.coverage.truncated and (
                after_ordinal is None or len(batch.blocks) < limit
            )
            remaining -= len(batch.blocks)
            remaining_chars -= sum(len(block.text) for block in batch.blocks)
            yield batch, omitted
            if after_ordinal is None:
                return
