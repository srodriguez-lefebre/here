"""Dispatch grounded requests and publish only revalidated evidence."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from threading import Event
from typing import TypeVar

from here.config.settings import ProviderConfigurationError, settings_operation
from here.intelligence import providers
from here.intelligence.local import ABSTENTION, detect_candidates, evidence_answer
from here.intelligence.models import (
    Answer,
    Coverage,
    ExtractionRequest,
    ProviderUnavailable,
    QuestionRequest,
    VerificationFailed,
)
from here.intelligence.providers import (
    GroundedRequest,
    IntelligenceProvider,
    OpenAIProvider,
    _Usage,
)
from here.intelligence.retrieval import RetrievalResult, Retriever
from here.intelligence.verifier import Rejected, Verified, matches_snapshot, verify
from here.memory.database import LibraryError
from here.memory.service import InvalidInput
from pydantic import ValidationError

_Request = QuestionRequest | ExtractionRequest
_Progress = Callable[[Coverage], None]
_SUMMARY_BATCH_SIZE = 6
_STALE_EVIDENCE = "Source evidence changed. Try again or use local mode."


_T = TypeVar("_T")
_LOCAL_PROMPT_VERSION = "local-evidence-1"
_LOCAL_SCHEMA_VERSION = "local-answer-1"
_EXTRACTION_PROMPT = "Extract the requested items from this meeting."
_NATIVE_GENERATE = OpenAIProvider.generate


@dataclass(frozen=True, slots=True)
class _Preparation:
    request: _Request
    retrieval: RetrievalResult
    grounded: GroundedRequest | None = None
    provider: IntelligenceProvider | None = None
    provider_identity: str | None = None
    model: str | None = None
    prompt_version: str = _LOCAL_PROMPT_VERSION
    schema_version: str = _LOCAL_SCHEMA_VERSION
    capture_usage: bool = False


@dataclass(frozen=True, slots=True)
class _Execution:
    answer: Answer
    preparation: _Preparation
    usage: _Usage | None = None


def _cancelled(request: _Request) -> Answer:
    return Answer(mode=request.mode, status="cancelled")


def _insufficient(request: _Request) -> Answer:
    return Answer(mode=request.mode, message=ABSTENTION, status="insufficient_evidence")


class IntelligenceService:
    def __init__(
        self, retriever: Retriever, *, provider: IntelligenceProvider | None = None
    ) -> None:
        self._retriever = retriever
        self._provider = provider if provider is not None else OpenAIProvider()

    def ask(
        self, request: QuestionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> Answer:
        return self._run(request, cancellation, progress)

    def extract(
        self, request: ExtractionRequest, cancellation: Event, *, progress: _Progress | None = None
    ) -> Answer:
        return self._run(request, cancellation, progress)

    def _run(self, request: _Request, cancellation: Event, progress: _Progress | None) -> Answer:
        prepared = self._prepare(request, cancellation, progress)
        if isinstance(prepared, Answer):
            return prepared

        def execute() -> Answer:
            bound = self._bind_provider(prepared)
            return self._execute(bound, cancellation).answer

        return self._with_provider_settings(request, cancellation, execute)

    def _with_provider_settings(
        self, request: _Request, cancellation: Event, operation: Callable[[], _T]
    ) -> _T | Answer:
        if request.mode == "local":
            return operation()
        try:
            if cancellation.is_set():
                return _cancelled(request)
            if isinstance(self._provider, OpenAIProvider):
                return settings_operation(operation)()
            return operation()
        except (ProviderUnavailable, ProviderConfigurationError, ValidationError):
            if cancellation.is_set():
                return _cancelled(request)
            raise ProviderUnavailable("Provider unavailable. Use local mode.") from None

    def _prepare(
        self, request: _Request, cancellation: Event, progress: _Progress | None
    ) -> _Preparation | Answer:
        if cancellation.is_set():
            return _cancelled(request)
        try:
            retrieval = self._collect(request, cancellation, progress)
        except InvalidInput as error:
            if error.reason != "corpus_changed":
                raise
            if cancellation.is_set():
                return _cancelled(request)
            if request.mode == "provider":
                raise VerificationFailed(_STALE_EVIDENCE) from None
            return _insufficient(request)

        if retrieval is None or cancellation.is_set():
            return _cancelled(request)
        if request.mode == "local":
            return _Preparation(
                request,
                retrieval,
                prompt_version=_LOCAL_PROMPT_VERSION,
                schema_version=_LOCAL_SCHEMA_VERSION,
            )
        if not retrieval.blocks or (isinstance(request, ExtractionRequest) and not request.kinds):
            return replace(_insufficient(request), coverage=retrieval.coverage)
        if not matches_snapshot(retrieval.blocks, retrieval.snapshot):
            raise VerificationFailed(_STALE_EVIDENCE)
        return _Preparation(request, retrieval)

    def _bind_provider(
        self, prepared: _Preparation, *, for_publication: bool = False
    ) -> _Preparation:
        request = prepared.request
        if request.mode == "local":
            return prepared
        provider = self._provider
        native = isinstance(provider, OpenAIProvider)
        if native and for_publication:
            providers.require_provider_key()
        model = provider.model
        if native and for_publication and not model:
            raise ProviderUnavailable("Provider model unavailable. Use local mode.")
        if isinstance(request, ExtractionRequest):
            question = _EXTRACTION_PROMPT
            kinds = request.kinds
        else:
            question = request.question
            kinds = ()
        adapter = type(provider)
        return replace(
            prepared,
            grounded=GroundedRequest(
                question=question,
                blocks=prepared.retrieval.blocks,
                output_tokens=request.budget.output_tokens,
                kinds=kinds,
            ),
            provider=provider,
            provider_identity=(
                "openai"
                if adapter is OpenAIProvider
                else f"{adapter.__module__}.{adapter.__qualname__}"
            ),
            model=model,
            prompt_version=providers._PROMPT_VERSION,
            schema_version=providers._SCHEMA_VERSION,
            capture_usage=for_publication,
        )

    def _execute(self, prepared: _Preparation, cancellation: Event) -> _Execution:
        request = prepared.request
        if cancellation.is_set():
            return _Execution(_cancelled(request), prepared)
        if prepared.provider is not None:
            return self._verify_provider(prepared, cancellation)

        retrieval = prepared.retrieval
        insufficient = _insufficient(request)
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
            return _Execution(_cancelled(request), prepared)
        try:
            current = not retrieval.blocks or self._retriever.revalidate(retrieval.snapshot)
        except LibraryError:
            current = False
        if cancellation.is_set():
            return _Execution(_cancelled(request), prepared)
        return _Execution(answer if current else insufficient, prepared)

    def _verify_provider(self, prepared: _Preparation, cancellation: Event) -> _Execution:
        request = prepared.request
        retrieval = prepared.retrieval
        cancelled = _Execution(_cancelled(request), prepared)
        provider, grounded = prepared.provider, prepared.grounded
        assert provider is not None and grounded is not None
        generate = provider.generate
        kinds = request.kinds if isinstance(request, ExtractionRequest) else None
        checked: Verified | Rejected
        for attempt in range(2):
            if not self._revalidate_provider_evidence(retrieval, cancellation):
                return cancelled
            usage = None
            try:
                if (
                    prepared.capture_usage
                    and isinstance(provider, OpenAIProvider)
                    and getattr(generate, "__func__", None) is _NATIVE_GENERATE
                ):
                    result, usage = provider._generate_with_usage(
                        grounded, cancellation, model=prepared.model
                    )
                else:
                    result = generate(grounded, cancellation)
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
            return _Execution(
                replace(_insufficient(request), coverage=retrieval.coverage, model=prepared.model),
                prepared,
            )
        return _Execution(
            Answer(
                mode="provider",
                model=prepared.model,
                coverage=retrieval.coverage,
                claims=checked.claims,
                extractions=checked.extractions,
            ),
            prepared,
            usage,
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
                replace(request, budget=budget),
                after_ordinal=after_ordinal,
                revision_id=revision_id,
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
