"""Dispatch grounded requests and publish only revalidated evidence."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

from here.config.settings import settings_operation
from here.intelligence.local import ABSTENTION, detect_candidates, evidence_answer
from here.intelligence.models import (
    Answer,
    Coverage,
    ExtractionRequest,
    ProviderUnavailable,
    QuestionRequest,
    VerificationFailed,
)
from here.intelligence.providers import GroundedRequest, IntelligenceProvider, OpenAIProvider
from here.intelligence.retrieval import RetrievalResult, Retriever
from here.intelligence.verifier import Rejected, Verified, matches_snapshot, verify
from here.memory.database import LibraryError
from here.memory.service import InvalidInput
from pydantic import ValidationError

_Request = QuestionRequest | ExtractionRequest
_Progress = Callable[[Coverage], None]
_SUMMARY_BATCH_SIZE = 6
_STALE_EVIDENCE = "Source evidence changed. Try again or use local mode."


class IntelligenceService:
    def __init__(
        self, retriever: Retriever, *, provider: IntelligenceProvider | None = None
    ) -> None:
        self._retriever = retriever
        self._provider = provider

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

        insufficient = Answer(
            mode=request.mode, message=ABSTENTION, status="insufficient_evidence"
        )
        try:
            retrieval = self._collect(request, cancellation, progress)
        except InvalidInput as error:
            if error.reason != "corpus_changed":
                raise
            if cancellation.is_set():
                return cancelled
            if request.mode == "provider":
                raise VerificationFailed(_STALE_EVIDENCE) from None
            return insufficient

        if retrieval is None or cancellation.is_set():
            return cancelled
        if request.mode == "provider":
            return self._run_provider(request, retrieval, cancellation, cancelled, insufficient)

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

    def _run_provider(
        self,
        request: _Request,
        retrieval: RetrievalResult,
        cancellation: Event,
        cancelled: Answer,
        insufficient: Answer,
    ) -> Answer:
        if not retrieval.blocks or (isinstance(request, ExtractionRequest) and not request.kinds):
            return replace(insufficient, coverage=retrieval.coverage)
        if not matches_snapshot(retrieval.blocks, retrieval.snapshot):
            raise VerificationFailed(_STALE_EVIDENCE)

        provider = self._provider if self._provider is not None else OpenAIProvider()
        run = self._verify_provider
        if isinstance(provider, OpenAIProvider):
            run = settings_operation(run)
        try:
            return run(provider, request, retrieval, cancellation, cancelled, insufficient)
        except (ProviderUnavailable, ValidationError):
            if cancellation.is_set():
                return cancelled
            raise ProviderUnavailable("Provider unavailable. Use local mode.") from None

    def _verify_provider(
        self,
        provider: IntelligenceProvider,
        request: _Request,
        retrieval: RetrievalResult,
        cancellation: Event,
        cancelled: Answer,
        insufficient: Answer,
    ) -> Answer:
        if cancellation.is_set():
            return cancelled
        model = provider.model
        if isinstance(request, ExtractionRequest):
            question = "Extract the requested items from this meeting."
            kinds = request.kinds
        else:
            question = request.question
            kinds = None
        grounded = GroundedRequest(
            question=question,
            blocks=retrieval.blocks,
            output_tokens=request.budget.output_tokens,
            kinds=kinds or (),
        )

        checked: Verified | Rejected
        for attempt in range(2):
            if not self._revalidate_provider_evidence(retrieval, cancellation):
                return cancelled
            try:
                result = provider.generate(grounded, cancellation)
            except CancelledError:
                return cancelled
            except VerificationFailed:
                checked = Rejected(("invalid_result",))
            else:
                if cancellation.is_set():
                    return cancelled
                checked = verify(result, grounded.blocks, retrieval.snapshot, kinds=kinds)
                if isinstance(checked, Verified) and (
                    (kinds is None and checked.extractions)
                    or (kinds is not None and checked.claims)
                ):
                    checked = Rejected(("invalid_result",))

            if cancellation.is_set():
                return cancelled
            if isinstance(checked, Verified):
                break
            if attempt == 0:
                grounded = replace(grounded, repair_reasons=tuple(dict.fromkeys(checked.reasons)))
        else:
            raise VerificationFailed("Provider evidence could not be verified. Use local mode.")

        if not self._revalidate_provider_evidence(retrieval, cancellation):
            return cancelled
        if not checked.claims and not checked.extractions:
            return replace(insufficient, coverage=retrieval.coverage, model=model)
        return Answer(
            mode="provider",
            model=model,
            coverage=retrieval.coverage,
            claims=checked.claims,
            extractions=checked.extractions,
        )

    def _revalidate_provider_evidence(
        self, retrieval: RetrievalResult, cancellation: Event
    ) -> bool:
        if cancellation.is_set():
            return False
        try:
            current = self._retriever.revalidate(retrieval.snapshot)
        except LibraryError:
            current = False
        if cancellation.is_set():
            return False
        if not current:
            raise VerificationFailed(_STALE_EVIDENCE)
        return True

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
