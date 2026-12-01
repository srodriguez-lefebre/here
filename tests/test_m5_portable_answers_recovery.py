"""R92 recovery of portable answers after rebuilding a disposable catalog."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from threading import Event

from here.intelligence.models import QuestionRequest
from here.intelligence.store import AnswerStore, ProductIntelligence
from here.memory.database import open_library
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService
from test_m5_portable_answers_export import _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import _durable_rows
from test_m5_portable_answers_import import destination_memory as destination_memory
from test_m5_portable_answers_import import exported_answer as exported_answer
from test_memory_delete import _lose_database


def _restore_catalog(memory: MemoryService, tmp_path: Path) -> MemoryService:
    _lose_database(memory.data_dir, tmp_path)
    sessions = tmp_path / "destination-sessions"
    reopened = MemoryService(memory.data_dir, sessions_root=sessions)
    reopened.reconcile()
    return reopened


def _meeting_ids(memory: MemoryService) -> set[str]:
    with closing(open_library(memory.data_dir)) as library:
        return {row["id"] for row in library.execute("SELECT id FROM meetings")}


def test_catalog_rebuild_restores_meetings_and_explicit_import_restores_answer(
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
    tmp_path: Path,
) -> None:
    first = PortabilityService(destination_memory).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    expected_ids = {meeting_id for meeting_id, _, _ in stored_answer.inventory}
    assert {row.meeting_id: row.status for row in first.meetings} == dict.fromkeys(
        expected_ids, "inserted"
    )
    baseline = {identity: destination_memory.get_meeting(identity) for identity in expected_ids}
    store = AnswerStore(destination_memory)
    (imported,) = store.history()
    assert imported.answer_id == stored_answer.answer_id
    before = store.present(imported)
    assert before is not None
    assert set(before.targets) == set(stored_answer.citations)

    reopened = _restore_catalog(destination_memory, tmp_path)
    product = ProductIntelligence(reopened)
    assert _meeting_ids(reopened) == expected_ids
    for identity, detail in baseline.items():
        rebuilt = reopened.get_meeting(identity)
        assert rebuilt.meeting.active_revision_id == detail.meeting.active_revision_id
        assert rebuilt.segments == detail.segments
        assert rebuilt.revision_audio_assets == detail.revision_audio_assets
    assert product.history() == ()
    assert _durable_rows(reopened) == ((), (), ())

    replay = PortabilityService(reopened).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert {row.meeting_id: row.status for row in replay.meetings} == dict.fromkeys(
        expected_ids, "unchanged"
    )
    assert replay.answer_publication is None
    (restored,) = product.history()
    assert restored == imported
    assert set(restored.source_meeting_ids) == expected_ids
    answers, claims, citations = _durable_rows(reopened)
    (row,) = answers
    assert row["id"] == stored_answer.answer_id
    assert json.loads(row["source_inventory_json"]) == [
        list(identity) for identity in stored_answer.inventory
    ]
    assert len(claims) == 1 and len(citations) == len(stored_answer.citations)
    after = product.present(restored)
    assert after is not None and after.targets == before.targets

    source = AnswerStore(stored_answer.memory).get_answer(stored_answer.answer_id)
    assert source is not None
    request = source.request
    assert isinstance(request, QuestionRequest) and request.mode == "local"
    fresh = product.ask(request, Event())
    assert fresh.answer.status == "ok" and not fresh.cached
    assert fresh.answer_id is not None and fresh.answer_id != restored.answer_id


def test_rebuilt_suppression_prevents_reimporting_answer_with_deleted_uncited_source(
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
    tmp_path: Path,
) -> None:
    PortabilityService(destination_memory).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    store = AnswerStore(destination_memory)
    (imported,) = store.history()
    assert imported.answer_id == stored_answer.answer_id
    uncited_id = stored_answer.meeting_by_passage["blue_blocker"]
    before = store.present(imported)
    assert before is not None
    assert set(before.targets) == set(stored_answer.citations)
    assert uncited_id in imported.source_meeting_ids
    assert uncited_id not in {citation.meeting_id for citation in before.targets}
    survivors = set(imported.source_meeting_ids) - {uncited_id}
    deletion = destination_memory.delete_meeting(uncited_id)
    assert (deletion.status, deletion.meeting_id) == ("completed", uncited_id)

    reopened = _restore_catalog(destination_memory, tmp_path)
    assert _meeting_ids(reopened) == survivors
    assert reopened.show(uncited_id) is None
    assert AnswerStore(reopened).history() == ()
    for citation, target in before.targets.items():
        assert reopened.resolve_citation(citation) == target

    replay = PortabilityService(reopened).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    rows = {row.meeting_id: (row.status, row.reason) for row in replay.meetings}
    assert rows == {
        **dict.fromkeys(survivors, ("unchanged", "")),
        uncited_id: ("rejected", "suppressed"),
    }
    assert _meeting_ids(reopened) == survivors
    assert reopened.show(uncited_id) is None
    recovered_store = AnswerStore(reopened)
    assert recovered_store.get_answer(stored_answer.answer_id) is None
    assert recovered_store.history() == ()
    assert _durable_rows(reopened) == ((), (), ())
    for citation, target in before.targets.items():
        assert reopened.resolve_citation(citation) == target
