"""T4 verified publication, guarded reuse, and catalog durability."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from threading import Event

import httpx
import pytest
from fixtures.answer_dependency_cases import (
    BLUE_RETRY_REPLACEMENT,
    IDENTICAL_CONTENT_DISPLACEMENT,
    MULTI_MEETING,
    UNCITED_CONTEXT,
)
from grounded_fixtures import make_grounded_corpus
from loguru import logger
from memory_fixtures import MEETING_ID, make_session
from openai import OpenAI
from test_intelligence_provider import response_body

from here.intelligence import providers
from here.intelligence.models import (
    Budget,
    Coverage,
    ExtractionRequest,
    ProviderUnavailable,
    QuestionRequest,
    VerificationFailed,
)
from here.intelligence.retrieval import Retriever
from here.memory import search as memory_search
from here.memory.database import LibraryError, UnsupportedSchema, migrate, open_library
from here.memory.repository import MemoryRepository
from here.memory.service import MemoryService

TABLES = {"answers", "claims", "claim_citations"}
EMPTY = {"claims": [], "extractions": []}


def _product(memory, *, provider=None):
    try:
        from here.intelligence.store import ProductIntelligence
    except ModuleNotFoundError as error:
        if error.name != "here.intelligence.store":
            raise
        pytest.fail("T4 has no durable verified-answer product entry point")
    return ProductIntelligence(memory, provider=provider)


@contextmanager
def _database(memory):
    with closing(open_library(memory.data_dir)) as library:
        yield library.connection


def _answers(memory):
    with _database(memory) as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM answers ORDER BY rowid")]


def _counts(connection):
    return {
        table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in TABLES
    }


@pytest.fixture
def memory(tmp_path):
    source_root = tmp_path / "origins"
    source_root.mkdir()
    return MemoryService(tmp_path / "catalog", sessions_root=source_root)


def _ingest(memory, path, meeting_id, texts, *, revision_of=None):
    session = make_session(
        memory.data_dir.parent / "origins" / path,
        meeting_id=meeting_id,
        transcript_text="\n".join(texts),
        segments=[{"text": text} for text in texts],
    )
    result = memory.ingest_session(session.directory, revision_of=revision_of)
    assert result.meeting_id == meeting_id
    assert result.status == ("inserted" if revision_of is None else "revised")


def _corpus(memory, case):
    source = make_grounded_corpus()
    passages = {item["key"]: item for item in source["passages"]}
    by_meeting = {}
    for key in case["sent_passages"]:
        passage = passages[key]
        by_meeting.setdefault(passage["meeting_id"], []).append(passage["text"])
    scope = tuple(passages[key]["meeting_id"] for key in case["scope_passages"])
    for index, meeting in enumerate(scope):
        # A scope-only meeting has real evidence but no match for the request.
        _ingest(
            memory,
            f"origin-{index}",
            meeting,
            by_meeting.get(meeting, ["Scope-only notes about a synthetic telescope."]),
        )
    texts = tuple(passages[key]["text"] for key in case["sent_passages"])
    return scope, texts, passages, by_meeting


def _pin_evidence_order(monkeypatch, texts):
    original = Retriever.retrieve

    def retrieve(self, request, **kwargs):
        result = original(self, request, **kwargs)
        pairs = {
            block.text: (block, source)
            for block, source in zip(result.blocks, result.snapshot.blocks, strict=True)
        }
        assert set(pairs) >= set(texts), (tuple(pairs), texts)
        ordered = [pairs[text] for text in texts]
        return replace(
            result,
            blocks=tuple(replace(block, id=f"E{i}") for i, (block, _) in enumerate(ordered, 1)),
            snapshot=replace(result.snapshot, blocks=tuple(source for _, source in ordered)),
            coverage=Coverage(len(ordered), len({block.meeting_id for block, _ in ordered})),
        )

    monkeypatch.setattr(Retriever, "retrieve", retrieve)


def _claim(evidence, *, chosen=None, text="Verified synthesis"):
    selected = evidence if chosen is None else [b for b in evidence if b["text"] in chosen]
    assert selected
    return {
        "claims": [{
            "kind": "synthesis",
            "text": text,
            "evidence_ids": [block["id"] for block in selected],
            "quotes": [block["text"] for block in selected],
            "uncertainty": True,
        }],
        "extractions": [],
    }


@pytest.fixture
def transport(monkeypatch):
    calls = []
    canaries = make_grounded_corpus()["synthetic_redaction_canaries"]

    def install(reply):
        def send(request):
            assert request.method == "POST"
            assert request.url.path == "/v1/responses"
            body = json.loads(request.content)
            payload = json.loads(body["input"])
            calls.append((body, payload))
            response = reply(body, payload, len(calls))
            if isinstance(response, httpx.Response):
                return response
            return httpx.Response(200, json=response_body(response))

        monkeypatch.setattr(
            providers,
            "build_client",
            lambda: OpenAI(
                api_key=canaries["credential"],
                base_url="https://provider.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(send)),
            ),
        )
        monkeypatch.setattr(providers, "require_provider_key", lambda: canaries["credential"])
        monkeypatch.setenv("OPENAI_API_KEY", canaries["credential"])
        return calls

    return install


def _provider(model="gpt-synthetic-mock"):
    return providers.OpenAIProvider(model=model)


def _revision_inventory(memory, meeting_ids):
    with _database(memory) as connection:
        rows = connection.execute(
            "SELECT r.meeting_id, r.id, r.content_hash FROM transcript_revisions r "
            "JOIN meetings m ON r.id=m.active_revision_id WHERE m.id IN "
            f"({','.join('?' for _ in meeting_ids)})",
            meeting_ids,
        ).fetchall()
    return sorted(tuple(row) for row in rows)


def test_t4_migration_adds_three_tables_foreign_keys_and_cascades(memory):
    with _database(memory) as connection:
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        assert TABLES <= tables
        for table, target in (("claims", "answers"), ("claim_citations", "claims")):
            keys = tuple(connection.execute(f"PRAGMA foreign_key_list({table})"))
            assert any(row[2] == target and row[6] == "CASCADE" for row in keys)
        citation_targets = {
            row[2] for row in connection.execute("PRAGMA foreign_key_list(claim_citations)")
        }
        assert {"meetings", "transcript_revisions", "segments"} <= citation_targets
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    result = _product(memory).ask(QuestionRequest("copper", meeting_ids=(MEETING_ID,)), Event())
    assert result.answer.status == "ok"
    with _database(memory) as connection:
        assert _counts(connection) == dict.fromkeys(TABLES, 1)
        connection.execute("DELETE FROM answers")
        assert _counts(connection) == dict.fromkeys(TABLES, 0)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_t4_future_schema_preserves_existing_catalog(memory):
    with closing(open_library(memory.data_dir)) as library:
        connection = library.connection
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        assert TABLES <= tables
        connection.execute("PRAGMA user_version=999999")
        connection.commit()
        with pytest.raises(UnsupportedSchema):
            migrate(library)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999999
        assert TABLES <= {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}


def test_r83_identical_hash_displacement_misses_while_old_revision_is_active(memory, transport):
    case = IDENTICAL_CONTENT_DISPLACEMENT
    (first_path, first_id), (second_path, second_id) = case["origins"]

    def ingest(path, meeting_id):
        session = make_session(memory.data_dir.parent / "origins" / path, meeting_id=meeting_id)
        assert memory.ingest_session(session.directory).status == "inserted"

    ingest(first_path, first_id)
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    product = _product(memory, provider=_provider())
    request = QuestionRequest(
        case["question"],
        whole_library=case["whole_library"],
        mode="provider",
        budget=Budget(per_meeting=1, total=case["total"]),
    )
    first = product.ask(request, Event())
    assert not first.cached
    assert first.answer.claims[0].citations[0].meeting_id == first_id
    ingest(second_path, second_id)
    active = _revision_inventory(memory, (first_id, second_id))
    assert len(active) == 2
    assert active[0][2] == active[1][2]

    second = product.ask(request, Event())
    assert not second.cached
    assert second.answer.claims[0].citations[0].meeting_id == second_id
    assert len(calls) == 2
    old_block, = calls[0][1]["evidence"]
    new_block, = calls[1][1]["evidence"]
    assert all(old_block[key] != new_block[key] for key in ("meeting_id", "revision_id", "segment_id"))
    hit = product.ask(request, Event())
    assert hit.cached and hit.answer == second.answer
    assert len(calls) == 2


@pytest.mark.parametrize("delta", ["equivalent", "order", "coverage", "model", "filters"])
def test_r83_requires_equivalent_blocks_coverage_and_configuration(memory, transport, monkeypatch, delta):
    scope, texts, _, _ = _corpus(memory, MULTI_MEETING)
    _pin_evidence_order(monkeypatch, texts)
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    product = _product(memory, provider=_provider())
    request = QuestionRequest(MULTI_MEETING["question"], meeting_ids=scope, mode="provider")
    first = product.ask(request, Event())
    assert first.answer.status == "ok" and not first.cached
    assert len(calls) == 1
    original = Retriever.retrieve

    def retrieve(self, request, **kwargs):
        result = original(self, request, **kwargs)
        if delta == "order":
            blocks = tuple(
                replace(block, id=f"E{i}")
                for i, block in enumerate(reversed(result.blocks), 1)
            )
            return replace(
                result, blocks=blocks,
                snapshot=replace(result.snapshot, blocks=tuple(reversed(result.snapshot.blocks))),
            )
        if delta == "coverage":
            return replace(
                result, coverage=replace(result.coverage, truncated=True),
                snapshot=replace(result.snapshot, truncated=True),
            )
        return result

    monkeypatch.setattr(Retriever, "retrieve", retrieve)
    if delta == "model":
        product = _product(memory, provider=_provider("gpt-other-synthetic"))
    if delta == "filters":
        request = replace(request, statuses=("completed",))
    repeat = product.ask(request, Event())
    if delta == "equivalent":
        assert repeat.cached and repeat.answer == first.answer
        assert len(calls) == 1
    else:
        assert repeat.answer.status == "ok" and not repeat.cached
        assert len(calls) == 2


@pytest.mark.parametrize("source", ["local-no-hit", "invalid-local-guard", "provider-empty"])
def test_r82_abstention_does_not_persist_and_repeats_evaluation(
    memory, monkeypatch, transport, source,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    calls = transport(lambda *_: EMPTY)
    retrievals = []
    original = Retriever.retrieve

    def retrieve(self, request, **kwargs):
        retrievals.append(request)
        return original(self, request, **kwargs)

    monkeypatch.setattr(Retriever, "retrieve", retrieve)
    if source == "invalid-local-guard":
        def unavailable(*_):
            raise LibraryError("Synthetic guard failure")

        monkeypatch.setattr(Retriever, "revalidate", unavailable)
    product = _product(memory, provider=_provider())
    request = QuestionRequest(
        "unmatchable-nebula" if source == "local-no-hit" else "copper",
        meeting_ids=(MEETING_ID,),
        mode="provider" if source == "provider-empty" else "local",
    )
    answers = [product.ask(request, Event()) for _ in range(2)]
    assert all(r.answer.status == "insufficient_evidence" and not r.cached for r in answers)
    assert answers[0].answer == answers[1].answer
    assert len(retrievals) == 2
    assert len(calls) == (2 if source == "provider-empty" else 0)
    with _database(memory) as connection:
        assert _counts(connection) == dict.fromkeys(TABLES, 0)
