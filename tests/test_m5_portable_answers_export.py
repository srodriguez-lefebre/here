"""M5 B answer export with locally verified synthetic evidence."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import Any, cast
from zipfile import ZipFile

import pytest
from fixtures.m5_portable_answer_cases import (
    ALL_SOURCES_SELECTED,
    PORTABLE_ANSWER,
    UNCITED_SOURCE_DESELECTED,
)
from grounded_fixtures import make_grounded_corpus
from here.intelligence.models import Answer, QuestionRequest
from here.intelligence.providers import ProviderClaim, ProviderResult
from here.intelligence.retrieval import Retriever
from here.intelligence.service import _Execution, _Preparation
from here.intelligence.store import AnswerStore, _cache_key
from here.intelligence.verifier import Verified, verify
from here.memory.database import open_library
from here.memory.models import Citation
from here.memory.portability import PortabilityService
from here.memory.search import SearchService
from here.memory.service import MemoryService
from memory_fixtures import make_session

_ANSWER_TEXT = "Se acordó entregar Faro el viernes y la compra de otro torno no se aprobó."


@dataclass(frozen=True)
class _StoredAnswer:
    memory: MemoryService
    answer_id: str
    claim_id: str
    citations: tuple[Citation, ...]
    meeting_by_passage: dict[str, str]
    inventory: tuple[tuple[str, str, str], ...]

    def selection(self, passage_keys: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(self.meeting_by_passage[key] for key in passage_keys)


@pytest.fixture
def stored_answer(tmp_path: Path) -> _StoredAnswer:
    sources = tmp_path / "synthetic-origins"
    sources.mkdir()
    memory = MemoryService(tmp_path / "library", sessions_root=sources)
    corpus = cast(tuple[dict[str, Any], ...], make_grounded_corpus()["passages"])
    passages = {passage["key"]: passage for passage in corpus}
    admitted = [passages[key] for key in PORTABLE_ANSWER["sent_passages"]]
    passages_by_meeting: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for passage in admitted:
        passages_by_meeting[passage["meeting_id"]].append(passage)

    for meeting_id, items in passages_by_meeting.items():
        segments = [
            {
                "text": item["text"],
                "start": None if item["start_ms"] is None else item["start_ms"] / 1000,
                "end": None if item["end_ms"] is None else item["end_ms"] / 1000,
            }
            for item in items
        ]
        session = make_session(
            sources / items[0]["key"],
            meeting_id=meeting_id,
            transcript_text="\n".join(item["text"] for item in items),
            segments=segments,
        )
        outcome = memory.ingest_session(session.directory)
        assert (outcome.status, outcome.meeting_id) == ("inserted", meeting_id)

    request = QuestionRequest(PORTABLE_ANSWER["question"], meeting_ids=tuple(passages_by_meeting))
    retrieval = Retriever(SearchService(lambda: open_library(memory.data_dir))).retrieve(request)
    blocks_by_text = {block.text: block for block in retrieval.blocks}
    assert set(blocks_by_text) == {item["text"] for item in admitted}
    recipes = PORTABLE_ANSWER["citations"]
    cited_blocks = [blocks_by_text[passages[recipe["passage_key"]]["text"]] for recipe in recipes]
    # Verify the synthetic reply against a real snapshot, without a provider call.
    reply = ProviderResult(
        claims=[
            ProviderClaim(
                kind="synthesis",
                text=_ANSWER_TEXT,
                evidence_ids=[block.id for block in cited_blocks],
                quotes=[recipe["quote"] for recipe in recipes],
                uncertainty=False,
            )
        ],
        extractions=[],
    )
    verified = verify(reply, retrieval.blocks, retrieval.snapshot)
    assert isinstance(verified, Verified), verified
    prepared = _Preparation(request, retrieval)
    execution = _Execution(Answer(coverage=retrieval.coverage, claims=verified.claims), prepared)
    store = AnswerStore(memory)
    saved = store.save(execution, _cache_key(prepared), Event())
    answer_id = saved.answer_id
    assert answer_id is not None
    visible = store.get_answer(answer_id)
    assert visible is not None and visible.request == request
    (claim,) = visible.answer.claims
    assert claim.citations == verified.claims[0].citations
    assert tuple(citation.quote for citation in claim.citations) == tuple(
        recipe["quote"] for recipe in recipes
    )
    assert {c.meeting_id for c in claim.citations} < set(visible.source_meeting_ids)

    with closing(open_library(memory.data_dir)) as library:
        answer_row = library.execute(
            "SELECT source_inventory_json FROM answers WHERE id=?", (answer_id,)
        ).fetchone()
        claim_row = library.execute(
            "SELECT id FROM claims WHERE answer_id=? AND ordinal=0", (answer_id,)
        ).fetchone()
    inventory = tuple(
        sorted({(b.meeting_id, b.revision_id, b.content_hash) for b in retrieval.blocks})
    )
    assert json.loads(answer_row["source_inventory_json"]) == [list(item) for item in inventory]
    return _StoredAnswer(
        memory,
        answer_id,
        claim_row["id"],
        claim.citations,
        {item["key"]: item["meeting_id"] for item in admitted},
        inventory,
    )


def _carries_source(document: object, source: tuple[str, str, str]) -> bool:
    """Recognize an identity tuple without prescribing its container or field names."""
    if isinstance(document, dict):
        values = tuple(document.values())
    elif isinstance(document, list):
        values = tuple(document)
    else:
        return False
    return all(value in values for value in source) or any(
        _carries_source(value, source) for value in values
    )


def test_export_includes_answer_and_original_question_for_complete_source_selection(
    stored_answer: _StoredAnswer, tmp_path: Path
) -> None:
    ids = stored_answer.selection(ALL_SOURCES_SELECTED["selected_meeting_passages"])
    destination = tmp_path / "complete.here.zip"
    result = PortabilityService(stored_answer.memory).export(
        ids, destination, False, progress=lambda _: None, cancellation=lambda: False
    )

    with ZipFile(destination) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["answer_ids"] == [stored_answer.answer_id]  # Expected RED.
        assert result.included_answer_ids == (stored_answer.answer_id,)
        assert manifest["omitted"] == [] and result.omitted_answer_ids == ()
        assert manifest["format_version"] == 1
        assert set(manifest["meeting_ids"]) == set(ids)
        assert manifest["audio_included"] is False

        answer_path = f"answers/{stored_answer.answer_id}.json"
        payload = archive.read(answer_path)
        (entry,) = (entry for entry in manifest["files"] if entry["path"] == answer_path)
        assert entry["size"] == len(payload)
        assert entry["sha256"] == hashlib.sha256(payload).hexdigest()

        answer = json.loads(payload)
        assert answer["id"] == stored_answer.answer_id
        assert answer["question"] == PORTABLE_ANSWER["question"]
        assert all(_carries_source(answer, source) for source in stored_answer.inventory)
        (claim,) = answer["claims"]
        assert (claim["id"], claim["ordinal"], claim["text"]) == (
            stored_answer.claim_id,
            0,
            _ANSWER_TEXT,
        )
        for ordinal, (citation, expected, recipe) in enumerate(
            zip(
                claim["citations"],
                stored_answer.citations,
                PORTABLE_ANSWER["citations"],
                strict=True,
            )
        ):
            assert citation["ordinal"] == ordinal
            for field, value in asdict(expected).items():
                assert citation[field] == value
            prefix = f"meetings/{expected.meeting_id}/revisions/1/"
            revision = json.loads(archive.read(prefix + "revision.json"))
            assert revision["id"] == expected.revision_id
            segments = json.loads(archive.read(prefix + "segments.json"))
            (segment,) = (item for item in segments if item["id"] == expected.segment_id)
            assert segment["revision_id"] == expected.revision_id
            assert segment["text"][citation["start_char"] : citation["end_char"]] == recipe["quote"]
            assert segment["start_ms"] == recipe["start_ms"]


def test_export_omits_only_answer_id_when_an_uncited_source_is_not_selected(
    stored_answer: _StoredAnswer, tmp_path: Path
) -> None:
    ids = stored_answer.selection(UNCITED_SOURCE_DESELECTED["selected_meeting_passages"])
    assert {c.meeting_id for c in stored_answer.citations} == set(ids)
    destination = tmp_path / "selective.here.zip"
    result = PortabilityService(stored_answer.memory).export(
        ids, destination, False, progress=lambda _: None, cancellation=lambda: False
    )

    with ZipFile(destination) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["omitted"] == [stored_answer.answer_id]  # Expected RED.
        assert result.omitted_answer_ids == (stored_answer.answer_id,)
        assert manifest["answer_ids"] == [] and result.included_answer_ids == ()
        assert manifest["format_version"] == 1
        assert set(manifest["meeting_ids"]) == set(ids)
        assert all(not name.startswith("answers/") for name in archive.namelist())
        answer_id = stored_answer.answer_id
        claim_id = stored_answer.claim_id
        question = PORTABLE_ANSWER["question"]
        # The citation's source text still belongs in the selected transcript.
        # Check answer-only details, including the ID everywhere except omitted.
        documents = [
            {key: value for key, value in manifest.items() if key != "omitted"},
            *(
                json.loads(archive.read(name))
                for name in archive.namelist()
                if name != "manifest.json"
            ),
        ]
        for document in documents:
            text = json.dumps(document, ensure_ascii=False)
            assert all(value not in text for value in (answer_id, claim_id, question, _ANSWER_TEXT))
