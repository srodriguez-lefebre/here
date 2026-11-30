"""Exercise the provider and publication boundary using intercepted SDK requests."""

from __future__ import annotations

import json
from contextlib import ExitStack, closing
from dataclasses import replace
from threading import Event

import httpx
import pytest
from fixtures.intelligence_provider_payloads import (
    CROSS_MEETING_RESPONSE,
    REJECTED_RESPONSES,
)
from openai import OpenAI
from test_intelligence_verifier import evidence
from test_memory_search import _Factory, _identity, _open_catalog, _publish
from test_memory_search_guarded import _record

from here.intelligence import models
from here.config.settings import ProviderConfigurationError, Settings
from here.intelligence.retrieval import Retriever
from here.memory.search import SearchService

MODEL = "gpt-synthetic-mock"
QUESTION = "What did the two meetings confirm?"


class SnapshotSearch:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.queries = []
        self.revalidations = []
        self.valid = True
        self.reading = False

    def evidence_snapshot(self, query):
        self.queries.append(query)
        self.reading = True
        try:
            return replace(self.snapshot, query=query)
        finally:
            self.reading = False

    def revalidate_evidence(self, snapshot):
        assert not self.reading
        self.revalidations.append(snapshot)
        return self.valid and snapshot.blocks == self.snapshot.blocks


def response_body(payload):
    return {
        "id": "resp_synthetic",
        "object": "response",
        "created_at": 0,
        "model": MODEL,
        "status": "completed",
        "output": [{
            "id": "msg_synthetic",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "annotations": [],
                "text": json.dumps(payload, ensure_ascii=False),
            }],
        }],
    }


@pytest.fixture
def provider_harness(monkeypatch):
    from here.intelligence import providers
    from here.intelligence.service import IntelligenceService

    def build(snapshot, on_request, *, search=None, model=MODEL):
        if search is None:
            search = SnapshotSearch(snapshot)
        requests = []
        cancellation = Event()

        def handle(request):
            assert not getattr(search, "reading", False)
            assert request.method == "POST"
            assert request.url.path == "/v1/responses"
            body = json.loads(request.content)
            requests.append(body)
            result = on_request(search, cancellation, len(requests))
            return result if isinstance(result, httpx.Response) else httpx.Response(
                200, json=response_body(result),
            )

        clients = ExitStack()

        def build_client():
            return clients.enter_context(OpenAI(
                api_key="sk-synthetic-test",
                base_url="https://provider.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(handle)),
            ))

        monkeypatch.setattr(providers, "build_client", build_client)
        # Explicit configuration keeps tests independent of the model ruling.
        monkeypatch.setattr(providers, "require_provider_key", lambda: "sk-synthetic-test")
        provider = providers.OpenAIProvider(model=model)
        service = IntelligenceService(Retriever(search), provider=provider)
        question = models.QuestionRequest(
            QUESTION,
            meeting_ids=snapshot.query.meeting_ids,
            mode="provider",
            budget=models.Budget(output_tokens=321),
        )
        return service, question, cancellation, search, requests, clients

    return build


def test_mock_transport_uses_strict_schema_bounds_and_revalidates_exact_snapshot(provider_harness):
    blocks, snapshot = evidence()
    service, question, cancel, search, requests, client = provider_harness(
        snapshot, lambda *_: CROSS_MEETING_RESPONSE,
    )
    with client:
        answer = service.ask(question, cancel)
    assert answer.mode == "provider"
    assert answer.model == MODEL
    assert answer.coverage == models.Coverage(segments=2, meetings=2)
    assert answer.claims[0].kind == "synthesis"
    assert tuple(c.meeting_id for c in answer.claims[0].citations) == question.meeting_ids
    expected = replace(snapshot, query=search.queries[0])
    assert search.revalidations == [expected, expected]
    assert search.queries[0].meeting_ids == question.meeting_ids
    assert not search.queries[0].whole_library

    body, = requests
    assert body["model"] == MODEL
    assert body["store"] is False
    assert body["max_output_tokens"] == 321
    assert not body.get("tools")
    response_format = body["text"]["format"]
    assert response_format["type"] == "json_schema"
    assert response_format["strict"] is True
    schema = response_format["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"claims", "extractions"}
    claim_schema = schema["properties"]["claims"]["items"]
    if "$ref" in claim_schema:
        claim_schema = schema["$defs"][claim_schema["$ref"].rsplit("/", 1)[-1]]
    assert claim_schema["additionalProperties"] is False
    assert set(claim_schema["properties"]) == {
        "kind", "text", "evidence_ids", "quotes", "uncertainty",
    }
    wire = json.dumps(body, ensure_ascii=False)
    for block in blocks:
        assert block.meeting_id in wire
        assert block.revision_id in wire
        assert block.segment_id in wire


def test_r7_settings_defaults():
    assert Settings.model_fields["INTELLIGENCE_MODEL"].default == "gpt-6-luna"
    assert Settings.model_fields["INTELLIGENCE_MODE"].default == "local"


@pytest.mark.parametrize("model", ["gpt-6-luna", MODEL])
def test_r7_reasoning_is_only_sent_for_luna(provider_harness, model):
    _, snapshot = evidence()
    service, question, cancel, _, requests, clients = provider_harness(
        snapshot, lambda *_: CROSS_MEETING_RESPONSE, model=model,
    )
    with clients:
        assert service.ask(question, cancel).model == model

    body, = requests
    assert body["model"] == model
    if model == "gpt-6-luna":
        assert body["reasoning"] == {"effort": "none"}
    else:
        assert "reasoning" not in body


def test_no_evidence_abstains_without_transport(provider_harness):
    _, snapshot = evidence()
    service, question, cancel, _, requests, client = provider_harness(
        replace(snapshot, blocks=()), lambda *_: pytest.fail("unexpected provider request"),
    )
    with client:
        answer = service.ask(question, cancel)
    assert answer.status == "insufficient_evidence"
    assert not answer.claims
    assert not requests


@pytest.mark.parametrize("valid_repair", [True, False])
def test_exactly_one_repair_with_same_evidence(provider_harness, valid_repair):
    _, snapshot = evidence()

    def reply(search, cancellation, request_no):
        if request_no == 2 and valid_repair:
            return CROSS_MEETING_RESPONSE
        return REJECTED_RESPONSES["unknown_evidence_id"]

    service, question, cancel, search, requests, client = provider_harness(snapshot, reply)
    with client:
        if valid_repair:
            assert service.ask(question, cancel).claims
        else:
            with pytest.raises(models.VerificationFailed):
                service.ask(question, cancel)
    assert len(requests) == 2
    assert requests[0]["text"] == requests[1]["text"]
    assert requests[0]["max_output_tokens"] == requests[1]["max_output_tokens"]
    assert requests[0] != requests[1]
    assert len(search.queries) == 1
    expected = replace(snapshot, query=search.queries[0])
    assert search.revalidations == [expected] * (2 + int(valid_repair))


@pytest.mark.parametrize("change_at", ["first_response", "fresh_read"])
def test_default_provider_keeps_operation_model_through_repair_and_publication(
    tmp_path, monkeypatch, change_at,
):
    from here.intelligence.service import IntelligenceService
    from here.transcription import client as sdk_client

    root = tmp_path / "library"
    source = "The meeting confirmed assembly."
    library, repo = _open_catalog(root)
    with closing(library):
        _publish(repo, 1, texts=(source,))
    factory = _Factory(root)
    search = SearchService(factory)
    service = IntelligenceService(Retriever(search))
    question = models.QuestionRequest(
        "confirm assembly", meeting_ids=(_identity(1),), mode="provider",
    )
    accepted = {
        "claims": [{
            "kind": "fact",
            "text": source,
            "evidence_ids": ["E1"],
            "quotes": [source],
            "uncertainty": False,
        }],
        "extractions": [],
    }
    updated_model = "gpt-synthetic-updated"
    monkeypatch.setenv("INTELLIGENCE_MODEL", MODEL)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-synthetic-operation")
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    sent_models = []

    def handle(request):
        assert request.url.path == "/v1/responses"
        assert request.headers["Authorization"] == "Bearer sk-synthetic-operation"
        assert all(connection.closed for connection in factory.connections)
        sent_models.append(json.loads(request.content)["model"])
        payload = accepted
        if len(sent_models) == 1:
            if change_at == "first_response":
                monkeypatch.setenv("INTELLIGENCE_MODEL", updated_model)
            payload = REJECTED_RESPONSES["unknown_evidence_id"]
        return httpx.Response(200, json={**response_body(payload), "model": sent_models[-1]})

    def openai_with_mock_transport(*, api_key):
        return OpenAI(
            api_key=api_key,
            base_url="https://provider.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handle), trust_env=False),
        )

    # Intercept SDK construction so the real factory and credential lookup still run.
    monkeypatch.setattr(sdk_client, "OpenAI", openai_with_mock_transport)
    revalidate = search.revalidate_evidence

    def guarded_read(snapshot):
        if change_at == "fresh_read" and len(sent_models) == 2:
            monkeypatch.setenv("INTELLIGENCE_MODEL", updated_model)
        return revalidate(snapshot)

    monkeypatch.setattr(search, "revalidate_evidence", guarded_read)

    answer = service.ask(question, Event())

    assert answer.claims
    assert len(factory.connections) == 4
    assert all(connection.closed for connection in factory.connections)
    assert sent_models == [MODEL, MODEL]
    assert answer.model == MODEL

    refreshed = service.ask(question, Event())
    assert refreshed.claims
    assert sent_models == [MODEL, MODEL, updated_model]
    assert refreshed.model == updated_model


@pytest.mark.parametrize(
    ("mode", "pre_cancelled", "no_hits", "status"),
    [
        ("local", False, False, "ok"),
        ("provider", True, False, "cancelled"),
        ("provider", False, True, "insufficient_evidence"),
    ],
)
def test_default_service_skips_provider_configuration_without_a_call(
    monkeypatch, mode, pre_cancelled, no_hits, status,
):
    from here.config import settings
    from here.intelligence.service import IntelligenceService

    def prohibit_settings(*args, **kwargs):
        pytest.fail("provider configuration was read without an eligible provider call")

    monkeypatch.setattr(settings, "Settings", prohibit_settings)
    _, snapshot = evidence()
    if no_hits:
        snapshot = replace(snapshot, blocks=())
    service = IntelligenceService(Retriever(SnapshotSearch(snapshot)))
    question = models.QuestionRequest(QUESTION, meeting_ids=snapshot.query.meeting_ids, mode=mode)
    cancel = Event()
    if pre_cancelled:
        cancel.set()

    assert service.ask(question, cancel).status == status


def test_fresh_guard_failure_prevents_publication_without_further_request(provider_harness):
    _, snapshot = evidence()

    def reply(search, cancellation, request_no):
        search.valid = False
        return CROSS_MEETING_RESPONSE

    service, question, cancel, search, requests, client = provider_harness(snapshot, reply)
    with client, pytest.raises(models.VerificationFailed):
        service.ask(question, cancel)
    assert len(requests) == 1
    expected = replace(snapshot, query=search.queries[0])
    assert search.revalidations == [expected, expected]


@pytest.mark.parametrize("when", ["before", "after"])
def test_cancel_never_publishes_provider_claims(provider_harness, when):
    _, snapshot = evidence()

    def reply(search, cancellation, request_no):
        cancellation.set()
        return CROSS_MEETING_RESPONSE

    service, question, cancel, _, requests, client = provider_harness(snapshot, reply)
    if when == "before":
        cancel.set()
    with client:
        answer = service.ask(question, cancel)
    assert answer.status == "cancelled"
    assert not answer.claims
    assert len(requests) == int(when == "after")


def test_provider_is_explicit_and_missing_key_precedes_client_creation(monkeypatch):
    from here.intelligence import providers
    from here.intelligence.service import IntelligenceService

    _, snapshot = evidence()
    search = SnapshotSearch(snapshot)

    def unavailable():
        raise ProviderConfigurationError("synthetic missing credential")

    def prohibit_client():
        pytest.fail("missing credential must prevent client construction")

    monkeypatch.setattr(providers, "require_provider_key", unavailable)
    monkeypatch.setattr(providers, "build_client", prohibit_client)
    service = IntelligenceService(Retriever(search), provider=providers.OpenAIProvider(model=MODEL))
    question = models.QuestionRequest(QUESTION, meeting_ids=snapshot.query.meeting_ids)
    assert service.ask(question, Event()).mode == "local"
    with pytest.raises(models.ProviderUnavailable):
        service.ask(replace(question, mode="provider"), Event())


def test_transport_failure_is_redacted_and_does_not_retry(provider_harness):
    _, snapshot = evidence()
    sentinel = "SYNTHETIC_PRIVATE_SERVER_DETAIL"
    service, question, cancel, _, requests, client = provider_harness(
        snapshot,
        lambda *_: httpx.Response(503, json={"error": {"message": sentinel}}),
    )
    with client, pytest.raises(models.ProviderUnavailable) as failure:
        service.ask(question, cancel)
    assert sentinel not in str(failure.value)
    assert len(requests) == 1


def test_content_filtered_partial_json_is_unavailable_without_repair(provider_harness):
    _, snapshot = evidence()
    sentinel = "SYNTHETIC_FILTERED_OUTPUT"
    body = response_body(CROSS_MEETING_RESPONSE)
    body["status"] = "incomplete"
    body["incomplete_details"] = {"reason": "content_filter"}
    body["output"][0]["status"] = "incomplete"
    body["output"][0]["content"][0]["text"] = '{"claims":["' + sentinel
    service, question, cancel, search, requests, clients = provider_harness(
        snapshot, lambda *_: httpx.Response(200, json=body),
    )

    with clients, pytest.raises(models.ProviderUnavailable) as failure:
        service.ask(question, cancel)

    assert len(requests) == 1
    assert search.revalidations == [replace(snapshot, query=search.queries[0])]
    assert sentinel not in str(failure.value)


def test_real_guard_reopens_after_provider_and_rejects_pending_meeting(
    tmp_path, provider_harness,
):
    root = tmp_path / "library"
    library, repo = _open_catalog(root)
    with closing(library):
        _publish(repo, 1, texts=("Two meetings confirm assembly.",))
    factory = _Factory(root)
    search_service = SearchService(factory)
    question = models.QuestionRequest(QUESTION, meeting_ids=(_identity(1),), mode="provider")
    snapshot = Retriever(search_service).retrieve(question).snapshot
    assert len(snapshot.blocks) == 1
    factory.connections.clear()
    result = {"claims": [{
        "kind": "fact",
        "text": "Assembly was confirmed.",
        "evidence_ids": ["E1"],
        "quotes": ["Two meetings confirm assembly."],
        "uncertainty": False,
    }], "extractions": []}

    def reply(search, cancellation, request_no):
        assert len(factory.connections) == 2
        assert all(connection.closed for connection in factory.connections)
        _record(root, _identity(1), phase="pending")
        return result

    service, question, cancel, _, requests, client = provider_harness(
        snapshot, reply, search=search_service,
    )
    with client, pytest.raises(models.VerificationFailed):
        service.ask(question, cancel)
    assert len(requests) == 1
    assert len(factory.connections) == 3
    assert all(connection.closed for connection in factory.connections)

def test_provider_extracts_literal_fields_from_only_the_selected_meeting(
    tmp_path, provider_harness,
):
    root = tmp_path / "library"
    source = "Lucía tiene que confirmar el montaje el viernes."
    unused_text = "UNSELECTED_SENTINEL: el montaje corresponde a otra reunión."
    library, repo = _open_catalog(root)
    with closing(library):
        meeting_id, revision_id, (segment_id,) = _publish(repo, 1, texts=(source,))
        unused_meeting_id, _, _ = _publish(repo, 2, texts=(unused_text,))

    request = models.ExtractionRequest(meeting_id, kinds=("task",), mode="provider")
    factory = _Factory(root)
    search = SearchService(factory)
    snapshot = Retriever(search).retrieve(request).snapshot
    assert tuple(block.segment_id for block in snapshot.blocks) == (segment_id,)
    factory.connections.clear()

    payload = {
        "claims": [],
        "extractions": [{
            "kind": "task",
            "text": "confirmar el montaje",
            "evidence_ids": ["E1"],
            "owner_text": "Lucía",
            "due_text": "el viernes",
        }],
    }

    def reply(search, cancellation, request_no):
        assert len(factory.connections) == 2
        assert all(connection.closed for connection in factory.connections)
        return payload

    service, _, cancel, _, requests, clients = provider_harness(snapshot, reply, search=search)
    with clients:
        answer = service.extract(request, cancel)

    assert answer.mode == "provider"
    assert answer.status == "ok"
    assert answer.coverage == models.Coverage(segments=1, meetings=1)
    extraction, = answer.extractions
    assert extraction.kind == "task"
    assert extraction.owner_text == "Lucía"
    assert extraction.due_text == "el viernes"
    citation, = extraction.citations
    assert (citation.meeting_id, citation.revision_id, citation.segment_id) == (
        meeting_id, revision_id, segment_id,
    )
    assert len(factory.connections) == 3
    assert all(connection.closed for connection in factory.connections)

    body, = requests
    wire = json.dumps(body, ensure_ascii=False)
    assert source in wire
    assert meeting_id in wire
    assert unused_meeting_id not in wire
    assert "UNSELECTED_SENTINEL" not in wire


@pytest.mark.parametrize(
    ("change_at", "cancel_on_change", "expected_sends", "expected_reads"),
    [
        pytest.param("progress", False, 0, 2, id="stale-before-first-send"),
        pytest.param("rejected_reply", False, 1, 3, id="stale-before-repair"),
        pytest.param("rejected_reply", True, 1, 2, id="cancelled-with-stale-evidence"),
        pytest.param(None, False, 2, 4, id="unchanged-repair-and-publication"),
    ],
)
def test_real_r50_checks_evidence_before_each_provider_send(
    tmp_path, provider_harness, change_at, cancel_on_change, expected_sends, expected_reads,
):
    root = tmp_path / "library"
    question_text = "confirm assembly"
    source = "The meeting confirmed assembly. SYNTHETIC_PROTECTED_SOURCE"
    library, repo = _open_catalog(root)
    with closing(library):
        meeting_id, revision_id, (segment_id,) = _publish(repo, 1, texts=(source,))
        excluded_id, _, _ = _publish(repo, 2, texts=("UNSELECTED_ASSEMBLY_SENTINEL",))

    factory = _Factory(root)
    search = SearchService(factory)
    snapshot = Retriever(search).retrieve(
        models.QuestionRequest(question_text, meeting_ids=(meeting_id,), mode="provider")
    ).snapshot
    assert tuple(block.segment_id for block in snapshot.blocks) == (segment_id,)
    assert all(connection.closed for connection in factory.connections)
    factory.connections.clear()

    accepted = {
        "claims": [{
            "kind": "fact",
            "text": "Assembly was confirmed.",
            "evidence_ids": ["E1"],
            "quotes": ["The meeting confirmed assembly."],
            "uncertainty": False,
        }],
        "extractions": [],
    }
    views_at_send = []

    def reply(search, cancellation, request_no):
        assert all(connection.closed for connection in factory.connections)
        views_at_send.append(len(factory.connections))
        if request_no == 1 and change_at != "progress":
            if change_at == "rejected_reply":
                _record(root, meeting_id, phase="pending")
                if cancel_on_change:
                    cancellation.set()
            return REJECTED_RESPONSES["unknown_evidence_id"]
        return accepted

    def progress(coverage):
        assert coverage == models.Coverage(segments=1, meetings=1)
        assert all(connection.closed for connection in factory.connections)
        if change_at == "progress":
            _record(root, meeting_id, phase="pending")

    service, question, cancel, _, requests, clients = provider_harness(
        snapshot, reply, search=search,
    )
    question = replace(question, question=question_text)
    with clients:
        if cancel_on_change or change_at is None:
            answer = service.ask(question, cancel, progress=progress)
            if cancel_on_change:
                assert answer.status == "cancelled"
                assert not answer.claims
            else:
                claim, = answer.claims
                citation, = claim.citations
                assert (citation.meeting_id, citation.revision_id, citation.segment_id) == (
                    meeting_id, revision_id, segment_id,
                )
        else:
            with pytest.raises(models.VerificationFailed) as failure:
                service.ask(question, cancel, progress=progress)
            for protected in (source, meeting_id, revision_id, segment_id):
                assert protected not in str(failure.value)

    assert len(requests) == expected_sends
    assert views_at_send == list(range(2, 2 + expected_sends))
    assert len(factory.connections) == expected_reads
    assert all(connection.closed for connection in factory.connections)
    for body in requests:
        wire = json.dumps(body, ensure_ascii=False)
        for protected in (source, meeting_id, revision_id, segment_id):
            assert protected in wire
        assert excluded_id not in wire
        assert "UNSELECTED_ASSEMBLY_SENTINEL" not in wire
