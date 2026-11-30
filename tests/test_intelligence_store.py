"""T4 verified publication, guarded reuse, and catalog durability."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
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
from here.memory import service as memory_service
from here.memory.database import LibraryError, UnsupportedSchema, migrate, open_library
from here.memory.repository import MemoryRepository
from here.memory.service import MemoryService
from loguru import logger
from memory_fixtures import MEETING_ID, make_session
from openai import OpenAI
from test_intelligence_provider import response_body

TABLES = {"answers", "claims", "claim_citations"}
EMPTY = {"claims": [], "extractions": []}
_RETRIEVE = Retriever.retrieve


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
        table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES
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
    def retrieve(self, request, **kwargs):
        result = _RETRIEVE(self, request, **kwargs)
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
        "claims": [
            {
                "kind": "synthesis",
                "text": text,
                "evidence_ids": [block["id"] for block in selected],
                "quotes": [block["text"] for block in selected],
                "uncertainty": True,
            }
        ],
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
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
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
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert TABLES <= tables
        connection.execute("PRAGMA user_version=999999")
        connection.commit()
        with pytest.raises(UnsupportedSchema):
            migrate(library)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999999
        assert TABLES <= {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }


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
    (old_block,) = calls[0][1]["evidence"]
    (new_block,) = calls[1][1]["evidence"]
    identities = ("meeting_id", "revision_id", "segment_id")
    assert all(old_block[key] != new_block[key] for key in identities)
    hit = product.ask(request, Event())
    assert hit.cached and hit.answer == second.answer
    assert len(calls) == 2


@pytest.mark.parametrize("delta", ["equivalent", "order", "coverage", "model", "filters"])
def test_r83_requires_equivalent_blocks_coverage_and_configuration(
    memory,
    transport,
    monkeypatch,
    delta,
):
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
                replace(block, id=f"E{i}") for i, block in enumerate(reversed(result.blocks), 1)
            )
            return replace(
                result,
                blocks=blocks,
                snapshot=replace(result.snapshot, blocks=tuple(reversed(result.snapshot.blocks))),
            )
        if delta == "coverage":
            return replace(
                result,
                coverage=replace(result.coverage, truncated=True),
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
    memory,
    monkeypatch,
    transport,
    source,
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


def _base_answer(memory, transport, monkeypatch, case=UNCITED_CONTEXT, *, answer_text=None):
    scope, texts, passages, by_meeting = _corpus(memory, case)
    _pin_evidence_order(monkeypatch, texts)
    cited = {passages[key]["text"] for key in case["cited_passages"]}
    calls = transport(
        lambda _, payload, __: _claim(
            payload["evidence"],
            chosen=cited,
            text=answer_text or "Verified synthesis",
        )
    )
    request = QuestionRequest(case["question"], meeting_ids=scope, mode="provider")
    product = _product(memory, provider=_provider())
    first = product.ask(request, Event())
    assert first.answer.status == "ok" and not first.cached
    assert len(calls) == 1
    return product, request, first, calls, by_meeting


def test_r85_uncited_retry_marks_answer_historical_but_scope_only_retry_does_not(
    memory,
    transport,
    monkeypatch,
):
    product, request, first, calls, by_meeting = _base_answer(memory, transport, monkeypatch)
    amber, blue, violet = request.meeting_ids
    assert tuple(c.meeting_id for c in first.answer.claims[0].citations) == (amber,)
    (row,) = _answers(memory)
    inventory = _revision_inventory(memory, (amber, blue))
    assert len(inventory) == 2
    assert row["source_inventory_json"] == json.dumps(inventory, separators=(",", ":"))
    assert row["status"] == "completed"

    _, violet_revision, _ = _revision_inventory(memory, (violet,))[0]
    _ingest(
        memory,
        "violet-new",
        violet,
        ["Other synthetic telescope notes."],
        revision_of=violet_revision,
    )
    unchanged = product.ask(request, Event())
    assert unchanged.cached and unchanged.answer == first.answer
    assert _answers(memory) == [row]

    _, blue_revision, old_hash = _revision_inventory(memory, (blue,))[0]
    blue_texts = by_meeting[blue].copy()
    blue_texts[-1] = BLUE_RETRY_REPLACEMENT["text"]
    _ingest(memory, "blue-new", blue, blue_texts, revision_of=blue_revision)
    _pin_evidence_order(monkeypatch, (by_meeting[amber][0], *blue_texts))
    changed = product.ask(request, Event())
    assert not changed.cached and changed.answer.status == "ok"
    assert len(calls) == 2
    old, new = _answers(memory)
    assert old["status"] == "historical"
    assert old["source_inventory_json"] == row["source_inventory_json"]
    assert new["status"] == "completed"
    assert old["cache_key"] != new["cache_key"]
    assert old_hash != _revision_inventory(memory, (blue,))[0][2]
    assert new["source_inventory_json"] == json.dumps(
        _revision_inventory(memory, (amber, blue)),
        separators=(",", ":"),
    )


def test_r85_claim_write_failure_rolls_back_answer_and_inventory(memory, transport):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    product = _product(memory, provider=_provider())
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    with _database(memory) as connection:
        connection.execute(
            "CREATE TRIGGER fail_claim BEFORE INSERT ON claims BEGIN "
            "SELECT RAISE(ABORT, 'synthetic claim failure'); END"
        )
        connection.commit()

    with pytest.raises(LibraryError):
        product.ask(request, Event())

    with _database(memory) as connection:
        assert _counts(connection) == dict.fromkeys(TABLES, 0)
        connection.execute("DROP TRIGGER fail_claim")
        connection.commit()
    retry = product.ask(request, Event())
    assert retry.answer.status == "ok" and not retry.cached
    assert len(calls) == 2


@pytest.mark.parametrize("repair", [False, True], ids=["initial", "repair"])
def test_r84_usage_and_verified_nulls_from_accepted_batched_attempt(
    memory,
    transport,
    repair,
    monkeypatch,
):
    task = "confirmar el montaje"
    synthetic_segments = [f"Synthetic context number {i}." for i in range(6)]
    synthetic_segments.append(f"Hay que {task}. Lucía envió material el viernes.")
    _ingest(memory, "one", MEETING_ID, synthetic_segments)
    bound_model = "gpt-synthetic-original"
    model_reads = []

    class ChangingModelProvider(providers.OpenAIProvider):
        @property
        def model(self):
            model_reads.append(len(model_reads))
            return bound_model if len(model_reads) <= 1 else "gpt-synthetic-next"

    rejected_usage = {"input_tokens": 900, "output_tokens": 20, "total_tokens": 920}
    accepted_usage = {
        "input_tokens": 43,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 7,
        "output_tokens_details": {"reasoning_tokens": 2},
        "total_tokens": 50,
    }

    def reply(body, payload, attempt):
        assert body["model"] == bound_model
        assert [b["id"] for b in payload["evidence"]] == [f"E{i}" for i in range(1, 8)]
        assert [b["text"] for b in payload["evidence"]] == synthetic_segments
        reject = repair and attempt == 1
        document = response_body(
            {
                "claims": [],
                "extractions": [
                    {
                        "kind": "task",
                        "text": task,
                        "owner_text": "Lucía",
                        "due_text": "el viernes",
                        "evidence_ids": ["E999" if reject else "E7"],
                    }
                ],
            }
        )
        document["usage"] = rejected_usage if reject else accepted_usage
        return httpx.Response(200, json=document)

    calls = transport(reply)
    request = ExtractionRequest(
        MEETING_ID,
        kinds=("task",),
        mode="provider",
        budget=Budget(per_meeting=8, total=8),
    )
    progress = []
    product = _product(memory, provider=ChangingModelProvider())
    first = product.extract(request, Event(), progress=progress.append)
    assert [coverage.segments for coverage in progress] == [6, 7]
    assert first.answer.status == "ok" and not first.cached
    assert first.answer.model == bound_model
    (item,) = first.answer.extractions
    assert (item.owner_text, item.due_text) == (None, None)
    assert len(calls) == (2 if repair else 1)
    assert model_reads == [0]
    if repair:
        assert calls[0][1] == calls[1][1]
        assert calls[0][0]["instructions"] != calls[1][0]["instructions"]
    (row,) = _answers(memory)
    assert [
        row[key]
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_input_tokens",
            "cost",
        )
    ] == [43, 7, 50, 0, None]
    assert json.loads(row["source_inventory_json"]) == [
        list(item) for item in _revision_inventory(memory, (MEETING_ID,))
    ]

    model_reads.clear()
    reopened = MemoryService(memory.data_dir)
    replay = _product(reopened, provider=ChangingModelProvider()).extract(request, Event())
    # The new adapter binds the same fresh configuration for the second invocation.
    assert replay.cached and replay.answer == first.answer
    assert len(calls) == (2 if repair else 1)


def test_r84_absent_usage_remains_null_when_verified_result_replays(
    memory,
    transport,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    product = _product(memory, provider=_provider())
    first = product.ask(request, Event())
    (row,) = _answers(memory)
    assert all(
        row[key] is None
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_input_tokens",
            "cost",
        )
    )
    second = _product(MemoryService(memory.data_dir), provider=_provider()).ask(request, Event())
    assert second.cached and second.answer == first.answer
    assert len(calls) == 1


@pytest.mark.parametrize("outcome", ["success", "error"])
def test_t4_provider_prompt_key_and_raw_error_are_not_persisted_or_logged(
    memory,
    monkeypatch,
    transport,
    outcome,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    canaries = make_grounded_corpus()["synthetic_redaction_canaries"]
    monkeypatch.setattr(
        providers,
        "_INSTRUCTIONS",
        providers._INSTRUCTIONS + " " + canaries["prompt_only"],
    )

    def reply(body, payload, _):
        assert canaries["prompt_only"] in body["instructions"]
        if outcome == "error":
            return httpx.Response(
                400,
                json={"error": {"message": " ".join(canaries.values()), "type": "test"}},
            )
        return _claim(payload["evidence"])

    calls = transport(reply)
    seen = []
    sink = logger.add(seen.append)
    try:
        product = _product(memory, provider=_provider())
        request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
        if outcome == "error":
            with pytest.raises(ProviderUnavailable) as raised:
                product.ask(request, Event())
            assert canaries["provider_error"] not in str(raised.value)
        else:
            assert product.ask(request, Event()).answer.status == "ok"
    finally:
        logger.remove(sink)
    assert len(calls) == 1
    with _database(memory) as connection:
        assert len(connection.execute("SELECT id FROM answers").fetchall()) == int(
            outcome == "success"
        )
    artifacts = [
        path.read_bytes()
        for path in memory.data_dir.rglob("*")
        if path.is_file() and not path.name.endswith(".lock")
    ]
    for key in ("credential", "prompt_only", "provider_error"):
        canary = canaries[key]
        assert all(canary not in entry for entry in seen)
        assert all(canary.encode() not in content for content in artifacts)


def test_r83_cancellation_while_hit_waits_for_r50_never_publishes(
    memory,
    transport,
    monkeypatch,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    product = _product(memory, provider=_provider())
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    assert product.ask(request, Event()).answer.status == "ok"
    before = _answers(memory)
    cancellation = Event()
    lookup_waiting = Event()
    release_lookup = Event()
    prepared = Event()
    original_retrieve = Retriever.retrieve
    original_lock = memory_service._FileLock

    def retrieve(self, request, **kwargs):
        result = original_retrieve(self, request, **kwargs)
        prepared.set()
        return result

    def acquire(path, *args, **kwargs):
        if prepared.is_set() and path.name == ".memory.lock":
            lookup_waiting.set()
            assert release_lookup.wait(timeout=10), "cache guard was not released"
        return original_lock(path, *args, **kwargs)

    monkeypatch.setattr(Retriever, "retrieve", retrieve)
    monkeypatch.setattr(memory_service, "_FileLock", acquire)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(product.ask, request, cancellation)
        try:
            assert lookup_waiting.wait(timeout=10), "no guarded cache lookup after preparation"
            cancellation.set()
        finally:
            release_lookup.set()
        result = pending.result(timeout=10)

    assert result.answer.status == "cancelled" and not result.cached
    assert len(calls) == 1
    assert _answers(memory) == before


@pytest.mark.parametrize("winner", ["cancel", "commit"])
def test_t4_cancellation_arbitrates_at_the_durable_boundary(
    memory,
    transport,
    monkeypatch,
    winner,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    product = _product(memory, provider=_provider())
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    token = Event()
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    original_operation = memory._operation
    original_transaction = MemoryRepository.transaction
    boundary = []

    @contextmanager
    def operation():
        if winner == "cancel" and calls:
            boundary.append("cancel")
            token.set()
        with original_operation() as repo:
            yield repo

    @contextmanager
    def transaction(self):
        with original_transaction(self):
            yield
        if self.connection.execute("SELECT COUNT(*) FROM answers").fetchone()[0]:
            boundary.append("commit")
            token.set()

    monkeypatch.setattr(memory, "_operation", operation)
    if winner == "commit":
        monkeypatch.setattr(MemoryRepository, "transaction", transaction)
    result = product.ask(request, token)

    assert boundary == [winner]
    assert len(calls) == 1
    assert not result.cached
    assert result.answer.status == ("cancelled" if winner == "cancel" else "ok")
    assert len(_answers(memory)) == int(winner == "commit")


def test_r85_rejects_source_replaced_between_grounded_validation_and_writer(
    memory,
    transport,
    monkeypatch,
):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    _, revision, _ = _revision_inventory(memory, (MEETING_ID,))[0]
    product = _product(memory, provider=_provider())
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    original = memory._operation
    revised = []

    @contextmanager
    def operation():
        if calls and not revised:
            revised.append(True)
            _ingest(
                memory,
                "replacement",
                MEETING_ID,
                ["Synthetic copper canary changed."],
                revision_of=revision,
            )
        with original() as repo:
            yield repo

    monkeypatch.setattr(memory, "_operation", operation)
    with pytest.raises(VerificationFailed):
        product.ask(QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider"), Event())

    assert revised == [True]
    assert len(calls) == 1
    assert _answers(memory) == []


def test_r83_provider_adapter_identity_change_misses_with_same_model(memory):
    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    calls = []

    class FirstAdapter:
        model = "gpt-synthetic-mock"

        def generate(self, request, cancellation):
            assert not cancellation.is_set()
            calls.append(request)
            return providers.ProviderResult.model_validate(
                _claim([{"id": block.id, "text": block.text} for block in request.blocks])
            )

    class SecondAdapter(FirstAdapter):
        pass

    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    first_product = _product(memory, provider=FirstAdapter())
    first = first_product.ask(request, Event())
    assert first.answer.status == "ok" and not first.cached
    assert first_product.ask(request, Event()).cached

    second_product = _product(memory, provider=SecondAdapter())
    second = second_product.ask(request, Event())
    assert second.answer == first.answer and not second.cached
    assert second_product.ask(request, Event()).cached
    assert len(calls) == 2 and calls[0] == calls[1]
    assert len({row["cache_key"] for row in _answers(memory)}) == 2


@pytest.mark.parametrize(
    ("mode", "version"),
    [
        pytest.param("provider", "_PROMPT_VERSION", id="provider-prompt"),
        pytest.param("provider", "_SCHEMA_VERSION", id="provider-schema"),
        pytest.param("local", "_LOCAL_PROMPT_VERSION", id="local-prompt"),
        pytest.param("local", "_LOCAL_SCHEMA_VERSION", id="local-schema"),
    ],
)
def test_r83_prompt_or_schema_version_change_misses_without_changing_evidence(
    memory,
    transport,
    monkeypatch,
    mode,
    version,
):
    from here.intelligence import service

    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    provider = _provider()
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode=mode)
    product = _product(memory, provider=provider)
    first = product.ask(request, Event())
    assert first.answer.status == "ok" and not first.cached
    assert product.ask(request, Event()).cached

    owner = providers if mode == "provider" else service
    monkeypatch.setattr(owner, version, "synthetic-next-version")
    reopened = _product(MemoryService(memory.data_dir), provider=provider)
    second = reopened.ask(request, Event())
    assert second.answer == first.answer and not second.cached
    assert reopened.ask(request, Event()).cached

    assert len({row["cache_key"] for row in _answers(memory)}) == 2
    if mode == "provider":
        assert len(calls) == 2 and calls[0][1] == calls[1][1]
    else:
        assert calls == []


@pytest.mark.parametrize("winner", ["cancel-before-claim", "commit-after-claim"])
def test_t4_product_cancellation_arbitrates_after_insert_before_sqlite_commit(
    memory,
    transport,
    monkeypatch,
    winner,
):
    try:
        from here.intelligence.store import ProductCancellation
    except ImportError:
        pytest.fail("T4 has no cancellation token with a durable commit cutover")

    _ingest(memory, "one", MEETING_ID, ["Synthetic copper canary begins."])
    product = _product(memory, provider=_provider())
    calls = transport(lambda _, payload, __: _claim(payload["evidence"]))
    cancellation = ProductCancellation()
    original = MemoryRepository._guard_commit
    decisions = []

    def guard_commit(self, claim_commit):
        def review_cutover():
            assert self.connection.in_transaction
            assert _counts(self.connection) == dict.fromkeys(TABLES, 1)
            if winner == "cancel-before-claim":
                decisions.append(cancellation.request_cancel())
                assert cancellation.is_set()
                claim_commit()
            else:
                claim_commit()
                assert self.connection.in_transaction
                decisions.append(cancellation.request_cancel())
                assert not cancellation.is_set()

        original(self, review_cutover)

    monkeypatch.setattr(MemoryRepository, "_guard_commit", guard_commit)
    request = QuestionRequest("copper", meeting_ids=(MEETING_ID,), mode="provider")
    result = product.ask(request, cancellation)

    accepted = winner == "cancel-before-claim"
    assert decisions == [accepted]
    assert not result.cached
    assert result.answer.status == ("cancelled" if accepted else "ok")
    with _database(memory) as connection:
        assert _counts(connection) == dict.fromkeys(TABLES, int(not accepted))
    assert len(calls) == 1


@pytest.mark.parametrize("origin", ["fresh", "cached", "historical"])
def test_t4_presentation_rejects_record_after_uncited_source_deletion(
    memory,
    transport,
    monkeypatch,
    origin,
):
    product, request, fresh, calls, by_meeting = _base_answer(memory, transport, monkeypatch)
    assert fresh.answer_id is not None
    amber, blue, _ = request.meeting_ids
    if origin == "cached":
        stale = product.ask(request, Event())
        assert stale.cached
    elif origin == "historical":
        _, revision, _ = _revision_inventory(memory, (blue,))[0]
        blue_texts = [*by_meeting[blue][:-1], BLUE_RETRY_REPLACEMENT["text"]]
        _ingest(memory, "blue-new", blue, blue_texts, revision_of=revision)
        stale = product.get_answer(fresh.answer_id)
        assert stale is not None and stale.historical
    else:
        stale = fresh

    assert stale.answer_id == fresh.answer_id
    assert set(stale.source_meeting_ids) == {amber, blue}
    (claim,) = stale.answer.claims
    (citation,) = claim.citations
    assert citation.meeting_id == amber
    assert memory.resolve_citation(citation).segment_id == citation.segment_id

    other = MemoryService(memory.data_dir, sessions_root=memory.data_dir.parent / "origins")
    assert other.delete_meeting(blue).status == "completed"
    assert other.resolve_citation(citation).segment_id == citation.segment_id
    assert product.get_answer(fresh.answer_id) is None

    assert hasattr(product, "present"), "T4 has no guarded result presentation entry point"
    assert product.present(stale) is None
    assert len(calls) == 1


def test_t4_presentation_resolves_live_record_and_visible_citation(
    memory,
    transport,
    monkeypatch,
):
    product, _, live, calls, _ = _base_answer(memory, transport, monkeypatch)
    (claim,) = live.answer.claims
    (citation,) = claim.citations
    target = memory.resolve_citation(citation)

    assert hasattr(product, "present"), "T4 has no guarded result presentation entry point"
    presentation = product.present(live)
    assert presentation is not None
    assert presentation.result == live
    assert presentation.targets == {citation: target}
    assert len(calls) == 1
