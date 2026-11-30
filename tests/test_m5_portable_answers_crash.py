"""Answer-transaction recovery after the test-owned importer exits abruptly."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest
import test_portability_import_recovery as crash_harness
from here.intelligence.models import QuestionRequest
from here.intelligence.store import AnswerStore, ProductIntelligence
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService
from test_m5_portable_answers_export import _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import _durable_rows
from test_m5_portable_answers_import import exported_answer as exported_answer
from test_m5_portable_answers_recovery import _meeting_ids

pytestmark = crash_harness.pytestmark

_CUTOVER = """
elif cutover == "before-answer-commit":
    original = MemoryRepository.insert_portable_answer

    def insert_answer(self, answer, created_at):
        original(self, answer, created_at)
        assert self.library.connection.in_transaction
        pause()

    MemoryRepository.insert_portable_answer = insert_answer
"""


def test_importer_exit_before_answer_commit_preserves_meetings_and_allows_replay(
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "crash-target"
    target = crash_harness._memory(destination)
    script = crash_harness._CHILD_IMPORT
    entry = "\nmemory = service.MemoryService(data, sessions_root=sessions)\n"
    assert script.count(entry) == 1, "The shared importer child entry point changed"
    monkeypatch.setattr(crash_harness, "_CHILD_IMPORT", script.replace(entry, _CUTOVER + entry))
    with crash_harness._paused_import(target, exported_answer, "before-answer-commit") as child:
        crash_harness._kill(child)

    reopened = MemoryService(target.data_dir, sessions_root=destination / "sessions")
    expected_ids = {meeting_id for meeting_id, _, _ in stored_answer.inventory}
    assert _meeting_ids(reopened) == expected_ids
    assert _durable_rows(reopened) == ((), (), ())
    reopened.reconcile()

    product = ProductIntelligence(reopened)
    assert product.history() == ()
    assert product.get_answer(stored_answer.answer_id) is None
    assert _durable_rows(reopened) == ((), (), ())
    assert not tuple((reopened.data_dir / ".staging").glob("import-*"))
    assert _meeting_ids(reopened) == expected_ids
    for meeting_id in expected_ids:
        actual = reopened.get_meeting(meeting_id)
        original = stored_answer.memory.get_meeting(meeting_id)
        assert actual.meeting.active_revision_id == original.meeting.active_revision_id
        assert actual.segments == original.segments
    targets = {}
    for citation in stored_answer.citations:
        original_target = stored_answer.memory.resolve_citation(citation)
        target_after_restart = reopened.resolve_citation(citation)
        assert target_after_restart.status == "missing"
        assert target_after_restart.audio_path is None
        assert (
            target_after_restart.meeting_id,
            target_after_restart.revision_id,
            target_after_restart.segment_id,
        ) == (citation.meeting_id, citation.revision_id, citation.segment_id)
        assert target_after_restart.text == original_target.text
        assert target_after_restart.start_ms == original_target.start_ms
        assert target_after_restart.end_ms == original_target.end_ms
        assert target_after_restart.timing_source == original_target.timing_source
        targets[citation] = target_after_restart

    portability = PortabilityService(reopened)
    replay = portability.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    expected_outcomes = dict.fromkeys(expected_ids, "unchanged")
    assert {item.meeting_id: item.status for item in replay.meetings} == expected_outcomes
    assert replay.answer_publication is None
    (restored,) = product.history()
    assert restored.answer_id == stored_answer.answer_id
    assert set(restored.source_meeting_ids) == expected_ids
    presentation = product.present(restored)
    assert presentation is not None and presentation.targets == targets
    rows = _durable_rows(reopened)
    assert tuple(map(len, rows)) == (1, 1, len(stored_answer.citations))

    repeated = portability.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert {item.meeting_id: item.status for item in repeated.meetings} == expected_outcomes
    assert repeated.answer_publication is None
    assert product.history() == (restored,)
    assert _durable_rows(reopened) == rows

    source = AnswerStore(stored_answer.memory).get_answer(stored_answer.answer_id)
    assert source is not None
    request = source.request
    assert isinstance(request, QuestionRequest) and request.mode == "local"
    assert restored.original_question == request.question
    fresh = product.ask(request, Event())
    assert fresh.answer.status == "ok" and not fresh.cached
    assert fresh.answer_id is not None and fresh.answer_id != restored.answer_id
