"""Import and replay an exported synthetic answer with its complete evidence."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from fixtures.m5_portable_answer_cases import ALL_SOURCES_SELECTED, PORTABLE_ANSWER
from here.intelligence.store import AnswerStore
from here.memory.database import open_library
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService
from test_m5_portable_answers_export import _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer


@pytest.fixture
def exported_answer(stored_answer: _StoredAnswer, tmp_path: Path) -> Path:
    selected = stored_answer.selection(ALL_SOURCES_SELECTED["selected_meeting_passages"])
    destination = tmp_path / "answer.here.zip"
    result = PortabilityService(stored_answer.memory).export(
        selected, destination, False, progress=lambda _: None, cancellation=lambda: False
    )
    assert result.included_answer_ids == (stored_answer.answer_id,)
    with ZipFile(destination) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["answer_ids"] == [stored_answer.answer_id]
        answer = json.loads(archive.read(f"answers/{stored_answer.answer_id}.json"))
        assert answer["id"] == stored_answer.answer_id
    return destination


@pytest.fixture
def destination_memory(tmp_path: Path) -> MemoryService:
    sessions = tmp_path / "destination-sessions"
    sessions.mkdir()
    return MemoryService(tmp_path / "destination-library", sessions_root=sessions)


def _durable_rows(memory: MemoryService) -> tuple[tuple[dict[str, Any], ...], ...]:
    with closing(open_library(memory.data_dir)) as library:
        answers = library.execute(
            "SELECT id, question, source_inventory_json, created_at FROM answers ORDER BY id"
        ).fetchall()
        claims = library.execute(
            "SELECT id, answer_id, ordinal, text FROM claims ORDER BY answer_id, ordinal"
        ).fetchall()
        citations = library.execute(
            "SELECT claim_id, ordinal, meeting_id, revision_id, segment_id, "
            "quote, start_char, end_char FROM claim_citations ORDER BY claim_id, ordinal"
        ).fetchall()
    return tuple(tuple(dict(row) for row in rows) for rows in (answers, claims, citations))


def test_import_keeps_answer_consultable_with_complete_verified_evidence(
    stored_answer: _StoredAnswer, exported_answer: Path, destination_memory: MemoryService
) -> None:
    report = PortabilityService(destination_memory).import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    expected_ids = set(stored_answer.selection(ALL_SOURCES_SELECTED["selected_meeting_passages"]))
    assert {row.meeting_id: row.status for row in report.meetings} == dict.fromkeys(
        expected_ids, "inserted"
    )

    store = AnswerStore(destination_memory)
    restored = store.get_answer(stored_answer.answer_id)
    assert restored is not None and restored.answer_id == stored_answer.answer_id
    original = AnswerStore(stored_answer.memory).get_answer(stored_answer.answer_id)
    assert original is not None
    assert restored.answer == original.answer
    assert set(restored.source_meeting_ids) == expected_ids
    assert {c.meeting_id for c in stored_answer.citations} < expected_ids

    presentation = store.present(restored)
    assert presentation is not None
    assert presentation.result.answer == restored.answer
    (claim,) = presentation.result.answer.claims
    assert claim.citations == stored_answer.citations
    for citation, recipe in zip(claim.citations, PORTABLE_ANSWER["citations"], strict=True):
        target = presentation.targets[citation]
        assert (target.meeting_id, target.revision_id, target.segment_id) == (
            citation.meeting_id,
            citation.revision_id,
            citation.segment_id,
        )
        assert target.start_ms == recipe["start_ms"]
        assert citation.start_char is not None and citation.end_char is not None
        assert target.text[citation.start_char : citation.end_char] == recipe["quote"]

    answers, claims, citations = _durable_rows(destination_memory)
    (answer_row,) = answers
    assert (answer_row["id"], answer_row["question"]) == (
        stored_answer.answer_id,
        PORTABLE_ANSWER["question"],
    )
    assert json.loads(answer_row["source_inventory_json"]) == [
        list(source) for source in stored_answer.inventory
    ]
    (claim_row,) = claims
    assert (claim_row["id"], claim_row["answer_id"], claim_row["ordinal"]) == (
        stored_answer.claim_id,
        stored_answer.answer_id,
        0,
    )
    assert [row["ordinal"] for row in citations] == list(range(len(claim.citations)))


def test_reimport_of_identical_answer_package_is_idempotent(
    stored_answer: _StoredAnswer, exported_answer: Path, destination_memory: MemoryService
) -> None:
    service = PortabilityService(destination_memory)
    report = service.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    expected_ids = set(stored_answer.selection(ALL_SOURCES_SELECTED["selected_meeting_passages"]))
    assert {row.meeting_id: row.status for row in report.meetings} == dict.fromkeys(
        expected_ids, "inserted"
    )
    before = _durable_rows(destination_memory)
    assert tuple(len(rows) for rows in before) == (1, 1, len(stored_answer.citations))
    original = AnswerStore(destination_memory).get_answer(stored_answer.answer_id)
    assert original is not None

    replay = service.import_archive(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert {row.meeting_id: row.status for row in replay.meetings} == dict.fromkeys(
        expected_ids, "unchanged"
    )
    assert _durable_rows(destination_memory) == before
    store = AnswerStore(destination_memory)
    restored = store.get_answer(stored_answer.answer_id)
    assert restored is not None and restored == original
    assert store.present(restored) is not None
