"""Keep durable meetings reportable when the answer transaction rolls back."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Literal

import pytest
from fixtures.m5_portable_answer_cases import PORTABLE_ANSWER
from here.intelligence.store import AnswerStore
from here.memory.portability import PortabilityService
from here.memory.repository import MemoryRepository, _PortableAnswer
from here.memory.service import MemoryService
from test_m5_portable_answers_export import _ANSWER_TEXT, _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import _durable_rows
from test_m5_portable_answers_import import destination_memory as destination_memory
from test_m5_portable_answers_import import exported_answer as exported_answer

_STORAGE_DETAIL = "synthetic answer storage detail"


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_import_reports_partial_answer_publication_after_meeting_commits(
    status: Literal["failed", "cancelled"],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
) -> None:
    service = PortabilityService(destination_memory)
    manifest = service.inspect(exported_answer).manifest
    cancellation = Event()
    insert_answer = MemoryRepository.insert_portable_answer
    attempted_answers: list[str] = []

    def interrupt_after_insert(
        repo: MemoryRepository, answer: _PortableAnswer, created_at: str
    ) -> None:
        insert_answer(repo, answer, created_at)
        attempted_answers.append(answer.id)
        if status == "failed":
            raise sqlite3.OperationalError(_STORAGE_DETAIL)
        cancellation.set()

    monkeypatch.setattr(MemoryRepository, "insert_portable_answer", interrupt_after_insert)
    report = service.import_archive(
        exported_answer, progress=lambda _: None, cancellation=cancellation.is_set
    )

    assert attempted_answers == [stored_answer.answer_id]
    assert [(row.meeting_id, row.status, row.reason) for row in report.meetings] == [
        (meeting_id, "inserted", "") for meeting_id in manifest.meeting_ids
    ]
    assert report.pending_recovery_ids == ()
    assert not report.cleanup_pending

    reopened = MemoryService(
        destination_memory.data_dir, sessions_root=tmp_path / "destination-sessions"
    )
    for meeting_id in manifest.meeting_ids:
        assert reopened.get_meeting(meeting_id).meeting.id == meeting_id
    for citation in stored_answer.citations:
        target = reopened.resolve_citation(citation)
        assert (target.meeting_id, target.revision_id, target.segment_id) == (
            citation.meeting_id,
            citation.revision_id,
            citation.segment_id,
        )
        assert citation.start_char is not None and citation.end_char is not None
        assert target.text[citation.start_char : citation.end_char] == citation.quote

    store = AnswerStore(reopened)
    assert store.get_answer(stored_answer.answer_id) is None
    assert store.history() == ()
    assert _durable_rows(reopened) == ((), (), ())

    assert getattr(report, "answer_publication", None) == status
    serialized = json.dumps(asdict(report), ensure_ascii=False)
    for detail in (PORTABLE_ANSWER["question"], _ANSWER_TEXT, _STORAGE_DETAIL):
        assert detail not in serialized
