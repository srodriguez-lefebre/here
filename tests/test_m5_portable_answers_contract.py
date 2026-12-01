"""Defensive publication and visibility controls for portable synthetic answers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

import pytest
from fixtures.m5_portable_answer_cases import (
    ALL_SOURCES_SELECTED,
    PORTABLE_ANSWER,
    UNCITED_SOURCE_DESELECTED,
)
from here.intelligence.store import AnswerStore
from here.memory.database import open_library
from here.memory.portability import PortabilityService
from here.memory.repository import MemoryRepository, _PortableAnswer
from here.memory.service import Conflict, MemoryService, NotFound
from memory_fixtures import make_session
from test_m5_portable_answers_export import _ANSWER_TEXT, _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import _durable_rows
from test_m5_portable_answers_import import destination_memory as destination_memory
from test_m5_portable_answers_import import exported_answer as exported_answer


def test_export_excludes_answer_entirely_when_uncited_dependency_is_pending_deletion(
    stored_answer: _StoredAnswer, tmp_path: Path
) -> None:
    selected = stored_answer.selection(UNCITED_SOURCE_DESELECTED["selected_meeting_passages"])
    unavailable = stored_answer.meeting_by_passage["blue_blocker"]
    assert unavailable not in selected
    assert unavailable in {meeting for meeting, _, _ in stored_answer.inventory}
    assert unavailable not in {citation.meeting_id for citation in stored_answer.citations}
    service = PortabilityService(stored_answer.memory)
    before = _durable_rows(stored_answer.memory)
    assert tuple(map(len, before)) == (1, 1, len(stored_answer.citations))

    control = tmp_path / "available-dependency.here.zip"
    control_result = service.export(
        selected, control, False, progress=lambda _: None, cancellation=lambda: False
    )
    assert control_result.omitted_answer_ids == (stored_answer.answer_id,)
    assert service.inspect(control).manifest.omitted == (stored_answer.answer_id,)

    purger_calls: list[str] = []

    def stop_delete(repo: MemoryRepository, identity: str) -> None:
        assert repo.connection.in_transaction and identity == unavailable
        purger_calls.append(identity)
        raise sqlite3.OperationalError("synthetic deletion cleanup failure")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            stored_answer.memory,
            "_derived_row_purgers",
            [*stored_answer.memory._derived_row_purgers, stop_delete],
        )
        deletion = stored_answer.memory.delete_meeting(unavailable)
        assert deletion.status == "pending"
        assert purger_calls == [unavailable]
        assert _durable_rows(stored_answer.memory) == before
        assert AnswerStore(stored_answer.memory).get_answer(stored_answer.answer_id) is None

        published = tmp_path / "unavailable-dependency.here.zip"
        result = service.export(
            selected, published, False, progress=lambda _: None, cancellation=lambda: False
        )

    assert result.included_answer_ids == result.omitted_answer_ids == ()
    with ZipFile(published) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert set(manifest["meeting_ids"]) == set(selected)
        assert manifest["answer_ids"] == manifest["omitted"] == []
        withheld = (
            stored_answer.answer_id,
            stored_answer.claim_id,
            PORTABLE_ANSWER["question"],
            _ANSWER_TEXT,
        )
        for name in archive.namelist():
            assert not name.startswith("answers/")
            document = json.dumps(json.loads(archive.read(name)), ensure_ascii=False)
            assert all(value not in name and value not in document for value in withheld)


def test_import_answer_id_conflict_preserves_the_displayable_local_answer(
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
    tmp_path: Path,
) -> None:
    service = PortabilityService(destination_memory)
    meeting_ids = service.inspect(exported_answer).manifest.meeting_ids
    report = service.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert [(item.meeting_id, item.status) for item in report.meetings] == [
        (identity, "inserted") for identity in meeting_ids
    ]
    store = AnswerStore(destination_memory)
    first = store.get_answer(stored_answer.answer_id)
    assert first is not None and first.original_question == PORTABLE_ANSWER["question"]

    local_question = "¿Qué queda registrado sobre la entrega de Faro?"
    # Establish a distinct, still displayable local record in this fixture catalog.
    with closing(open_library(destination_memory.data_dir)) as library:
        updated = library.execute(
            "UPDATE answers SET question=? WHERE id=?", (local_question, stored_answer.answer_id)
        )
        assert updated.rowcount == 1

    local = store.get_answer(stored_answer.answer_id)
    assert local is not None and local.original_question == local_question
    assert local.answer == first.answer
    presentation = store.present(local)
    assert presentation is not None and set(presentation.targets) == set(stored_answer.citations)
    rows_before = _durable_rows(destination_memory)
    meetings_before = tuple(destination_memory.get_meeting(identity) for identity in meeting_ids)

    extra = make_session(tmp_path / "synthetic-origins" / "new-meeting")
    ingestion = stored_answer.memory.ingest_session(extra.directory)
    assert ingestion.status == "inserted" and ingestion.meeting_id is not None
    extra_id = ingestion.meeting_id
    incoming = tmp_path / "answer-with-new-meeting.here.zip"
    exported = PortabilityService(stored_answer.memory).export(
        (*meeting_ids, extra_id),
        incoming,
        False,
        progress=lambda _: None,
        cancellation=lambda: False,
    )
    assert exported.included_answer_ids == (stored_answer.answer_id,)
    assert extra_id in service.inspect(incoming).manifest.meeting_ids

    with pytest.raises(Conflict):
        service.import_archive(incoming, progress=lambda _: None, cancellation=lambda: False)
    with pytest.raises(NotFound):
        destination_memory.get_meeting(extra_id)

    assert _durable_rows(destination_memory) == rows_before
    assert tuple(destination_memory.get_meeting(identity) for identity in meeting_ids) == (
        meetings_before
    )
    preserved = store.get_answer(stored_answer.answer_id)
    assert preserved == local
    assert store.present(local) == presentation


@pytest.mark.parametrize("meeting_status", ["inserted", "unchanged"])
def test_import_revalidates_uncited_source_after_meeting_outcomes(
    meeting_status: Literal["inserted", "unchanged"],
    monkeypatch: pytest.MonkeyPatch,
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
    tmp_path: Path,
) -> None:
    service = PortabilityService(destination_memory)
    meeting_ids = service.inspect(exported_answer).manifest.meeting_ids
    assert set(meeting_ids) == set(
        stored_answer.selection(ALL_SOURCES_SELECTED["selected_meeting_passages"])
    )
    unavailable = stored_answer.meeting_by_passage["blue_blocker"]
    assert unavailable not in {citation.meeting_id for citation in stored_answer.citations}
    if meeting_status == "unchanged":
        # Seed the same meeting rows through a normal export without an answer.
        with closing(open_library(stored_answer.memory.data_dir)) as library:
            library.execute("DELETE FROM answers WHERE id=?", (stored_answer.answer_id,))
        meeting_only = tmp_path / "meetings-only.here.zip"
        exported = PortabilityService(stored_answer.memory).export(
            meeting_ids, meeting_only, False, progress=lambda _: None, cancellation=lambda: False
        )
        assert exported.included_answer_ids == exported.omitted_answer_ids == ()
        seeded = service.import_archive(
            meeting_only, progress=lambda _: None, cancellation=lambda: False
        )
        assert {(item.meeting_id, item.status) for item in seeded.meetings} == {
            (identity, "inserted") for identity in meeting_ids
        }
    assert _durable_rows(destination_memory) == ((), (), ())

    validate = MemoryRepository.portable_answer_evidence_available
    checked: list[str] = []

    def make_dependency_unavailable(
        repo: MemoryRepository, answer: _PortableAnswer, suppressed: frozenset[str]
    ) -> bool:
        # The only write is in the existing answer transaction on the disposable catalog.
        # Its rollback restores the meeting, and no separate connection or lock is needed.
        assert repo.connection.in_transaction
        assert answer.id == stored_answer.answer_id
        assert answer.source_inventory == stored_answer.inventory
        assert (
            repo.library.execute("SELECT 1 FROM answers WHERE id=?", (answer.id,)).fetchone()
            is None
        )
        assert validate(repo, answer, suppressed)
        updated = repo.library.execute(
            "UPDATE meetings SET status='deleting' WHERE id=?", (unavailable,)
        )
        assert updated.rowcount == 1
        accepted = validate(repo, answer, suppressed)
        assert accepted is False
        checked.append(answer.id)
        return accepted

    with monkeypatch.context() as patch:
        patch.setattr(
            MemoryRepository, "portable_answer_evidence_available", make_dependency_unavailable
        )
        report = service.import_archive(
            exported_answer, progress=lambda _: None, cancellation=lambda: False
        )

    assert checked == [stored_answer.answer_id]
    assert [(item.meeting_id, item.status) for item in report.meetings] == [
        (identity, meeting_status) for identity in meeting_ids
    ]
    assert report.answer_publication == "failed"
    assert _durable_rows(destination_memory) == ((), (), ())
    assert AnswerStore(destination_memory).get_answer(stored_answer.answer_id) is None
    for identity in meeting_ids:
        assert destination_memory.get_meeting(identity).meeting.id == identity

    # The same unmodified archive publishes when the dependency stays available.
    retry = service.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert [(item.meeting_id, item.status) for item in retry.meetings] == [
        (identity, "unchanged") for identity in meeting_ids
    ]
    assert retry.answer_publication is None
    store = AnswerStore(destination_memory)
    restored = store.get_answer(stored_answer.answer_id)
    assert restored is not None and store.present(restored) is not None
