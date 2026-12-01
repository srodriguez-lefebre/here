"""Imported answers stay consultable without becoming local cache entries."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from here.intelligence.models import QuestionRequest
from here.intelligence.retrieval import RetrievalResult, Retriever
from here.intelligence.store import AnswerStore, ProductIntelligence
from here.memory.database import open_library
from here.memory.portability import PortabilityService
from here.memory.search import SearchService
from here.memory.service import MemoryService
from test_m5_portable_answers_export import _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import _durable_rows
from test_m5_portable_answers_import import destination_memory as destination_memory
from test_m5_portable_answers_import import exported_answer as exported_answer


def _retrieve(memory: MemoryService, request: QuestionRequest) -> RetrievalResult:
    return Retriever(SearchService(lambda: open_library(memory.data_dir))).retrieve(request)


def _ordered_evidence(retrieval: RetrievalResult) -> tuple[tuple[str, str, str, str], ...]:
    return tuple(
        (block.meeting_id, block.revision_id, block.segment_id, block.content_hash)
        for block in retrieval.blocks
    )


def test_imported_answer_is_consultable_but_not_reused_for_equivalent_local_query(
    stored_answer: _StoredAnswer, exported_answer: Path, destination_memory: MemoryService
) -> None:
    original = AnswerStore(stored_answer.memory).get_answer(stored_answer.answer_id)
    assert original is not None
    request = original.request
    assert isinstance(request, QuestionRequest) and request.mode == "local"

    source_hit = ProductIntelligence(stored_answer.memory).ask(request, Event())
    assert source_hit.cached and source_hit.answer_id == stored_answer.answer_id

    PortabilityService(destination_memory).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    product = ProductIntelligence(destination_memory)
    (imported,) = product.history()
    assert imported.answer_id == stored_answer.answer_id
    assert imported.original_question == request.question
    presentation = product.present(imported)
    assert presentation is not None
    assert set(presentation.targets) == set(stored_answer.citations)

    source_evidence = _retrieve(stored_answer.memory, request)
    destination_evidence = _retrieve(destination_memory, request)
    assert source_evidence.coverage == destination_evidence.coverage
    assert _ordered_evidence(source_evidence) == _ordered_evidence(destination_evidence)

    fresh = product.ask(request, Event())
    assert fresh.answer.status == "ok"
    assert fresh.answer_id is not None and fresh.answer_id != imported.answer_id
    assert not fresh.cached
    assert product.get_answer(stored_answer.answer_id) == imported
    assert product.history() == (imported,)

    cached = product.ask(request, Event())
    assert cached.cached and cached.answer_id == fresh.answer_id
    assert cached.answer == fresh.answer


def test_deleting_uncited_import_dependency_purges_the_entire_answer(
    stored_answer: _StoredAnswer, exported_answer: Path, destination_memory: MemoryService
) -> None:
    PortabilityService(destination_memory).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    uncited_meeting = stored_answer.meeting_by_passage["blue_blocker"]
    assert uncited_meeting == stored_answer.meeting_by_passage["blue_budget"]

    store = AnswerStore(destination_memory)
    imported = store.get_answer(stored_answer.answer_id)
    assert imported is not None and store.history() == (imported,)
    assert uncited_meeting in imported.source_meeting_ids
    presentation = store.present(imported)
    assert presentation is not None
    assert set(presentation.targets) == set(stored_answer.citations)
    assert uncited_meeting not in {citation.meeting_id for citation in presentation.targets}
    assert tuple(map(len, _durable_rows(destination_memory))) == (
        1,
        1,
        len(stored_answer.citations),
    )

    deletion = destination_memory.delete_meeting(uncited_meeting)
    assert (deletion.status, deletion.meeting_id) == ("completed", uncited_meeting)
    assert store.get_answer(stored_answer.answer_id) is None
    assert store.history() == ()
    assert _durable_rows(destination_memory) == ((), (), ())
    for citation, target in presentation.targets.items():
        assert destination_memory.resolve_citation(citation) == target
