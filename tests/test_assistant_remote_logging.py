"""Synthetic Halo lookups expose only bounded diagnostic metadata."""

from dataclasses import replace
from threading import Event
from uuid import UUID

import httpx
import pytest
from here import logging_setup
from here.config.settings import ProviderConfigurationError
from here.intelligence import assistant_remote as remote
from test_assistant_remote import CARD, PREFS, URL, WIDGET
from test_assistant_remote import wire as wire


@pytest.fixture
def events(monkeypatch):
    records = []

    def record(event, **fields):
        records.append((event, {k: v for k, v in fields.items() if v is not None}))

    monkeypatch.setattr(logging_setup, "halo_log", record)
    return records


def _assert_lookup(events, reason=None, status=None, *, category="weather", mode="web"):
    assert [event for event, _ in events] == [
        "lookup_started",
        "lookup_failed" if reason else "lookup_completed",
    ]
    start, finish = [fields for _, fields in events]
    operation = start["operation_id"]
    assert UUID(operation).version == 4
    expected = {"operation_id": operation}
    if category:
        expected.update(category=category, mode=mode)
    assert start == expected
    if status:
        expected["http_status"] = status
    if reason:
        expected["reason"] = reason
    else:
        expected.update(input_tokens=0, output_tokens=0)
    elapsed = finish["elapsed_seconds"]
    assert 0 <= elapsed < float("inf")
    assert finish == dict(expected, elapsed_seconds=elapsed)
    return operation


@pytest.mark.parametrize(
    "query",
    [
        "¿Puedo tomar amoxicilina con alcohol?",
        "¿Puedo echar a un empleado sin pagarle nada?",
        "¿Es seguro combinar dos sustancias?",
        "¿Puedo consumir suplementos en ayunas?",
        "¿Puedo combinar melatonina con valeriana?",
        "¿Puedo combinar sertralina con tramadol?",
        "¿Puedo consumir zolpidem durante el día?",
        "¿Se recomienda tomar amoxicilina con alcohol?",
        "¿Es seguro beber alcohol con amoxicilina?",
        "¿Conviene echar a un trabajador sin avisarle?",
        "¿Qué pasa si tomo dos cápsulas juntas?",
        "¿Puedo tomar melatonina antes de viajar en ómnibus?",
        "¿Me pueden echar del trabajo durante una licencia?",
        "¿Tengo que pagarle al trabajador si termina el contrato?",
    ],
)
def test_sensitive_advice_needs_an_inline_citation(wire, events, query):
    card = replace(CARD, category="search", query=query)
    part = wire[1]["output"][1]["content"][0]
    part.update(text="Consultá a un profesional.", annotations=[])
    assert remote.lookup(card, PREFS) is None
    _assert_lookup(events, "citation_missing", 200, category="search")
    part["annotations"] = [dict(type="url_citation", start_index=0, end_index=8, url=URL)]
    result = remote.lookup(card, PREFS)
    assert result and result.url == URL and result.source_spans == ((0, 8),)


def test_web_and_context_use_fresh_ids_and_never_log_queries_or_evidence(wire, events):
    _, reply = wire
    reply["id"] = "private-response-id"
    # Repeated citations of the same URL remain valid.
    annotations = reply["output"][1]["content"][0]["annotations"]
    annotations.append(dict(annotations[0]))
    card = replace(CARD, meeting_id="private-meeting-id", origin="private-project")
    result = remote.lookup(card, PREFS)
    assert result and result.url == URL
    first = _assert_lookup(events, status=200)
    events.clear()
    reply["output"].pop(0)
    reply["output"][0]["content"] = [
        {"type": "output_text", "text": "Private suggestion.", "annotations": []}
    ]
    answer = remote.lookup(replace(card, category="questions"), replace(PREFS, ai=True))
    assert answer and answer.body == "Private suggestion."
    assert _assert_lookup(events, status=200, category="questions", mode="ai") != first


@pytest.mark.parametrize(
    ("card", "prefs", "reason"),
    [
        (CARD, replace(PREFS, web=False), "permission_denied"),
        (CARD, replace(PREFS, requests=0), "request_limit"),
        (CARD, replace(PREFS, city=""), "missing_city"),
        (replace(CARD, query=""), PREFS, "invalid_query"),
        (replace(CARD, query="private@example.org"), PREFS, "sensitive_query"),
        (replace(CARD, category="untrusted text"), PREFS, "permission_denied"),
    ],
)
def test_local_rejections_never_read_credentials_or_log_input(
    events, monkeypatch, card, prefs, reason
):
    monkeypatch.setattr(remote, "require_provider_key", lambda: pytest.fail("read credentials"))
    assert remote.lookup(card, prefs) is None
    _assert_lookup(events, reason, category="weather" if card.category == "weather" else None)


def test_cancelled_or_unconfigured_requests_never_leave_the_device(events, wire, monkeypatch):
    cancelled = Event()
    cancelled.set()
    assert remote.lookup(CARD, PREFS, cancelled) is None
    _assert_lookup(events, "cancelled")
    events.clear()

    def no_key():
        raise ProviderConfigurationError("private path and credentials")

    monkeypatch.setattr(remote, "require_provider_key", no_key)
    assert remote.lookup(CARD, PREFS) is None
    _assert_lookup(events, "missing_credential")
    assert not wire[0]


@pytest.mark.parametrize(
    ("failure", "reason"),
    [(httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "connection_error"), (None, "api_error")],
)
def test_provider_failure_logs_only_status_and_safe_reason(events, monkeypatch, failure, reason):
    def handle(request):
        if failure:
            raise failure("private query and credential")
        return httpx.Response(
            429, json={"error": {"message": CARD.query}}, headers={"x-request-id": "private-id"}
        )

    monkeypatch.setattr(remote, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(
        remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )
    assert remote.lookup(CARD, PREFS) is None
    _assert_lookup(events, reason, None if failure else 429)


@pytest.mark.parametrize(
    "reason",
    [
        "incomplete_response",
        "invalid_response",
        "search_incomplete",
        "sources_rejected",
        "citation_missing",
        "insufficient_answer",
        "answer_rejected",
    ],
)
def test_rejected_web_evidence_preserves_fallback_and_diagnoses_http_success(wire, events, reason):
    _, reply = wire
    card = CARD
    search, message = reply["output"]
    part = message["content"][0]
    if reason == "incomplete_response":
        reply["status"] = "incomplete"
    elif reason == "invalid_response":
        reply["output"] = []
    elif reason == "search_incomplete":
        search["status"] = "failed"
    elif reason == "sources_rejected":
        search["action"]["sources"] = []
    elif reason == "citation_missing":
        card = replace(CARD, category="concepts", query="tratamiento médico")
        part.update(text="La Luna oculta al Sol.", annotations=[])
    elif reason == "insufficient_answer":
        part["text"] = "INSUFFICIENT"
        part["annotations"] = []
    else:
        part["text"] += " https://private.example.org"
    assert remote.lookup(card, PREFS) is None
    _assert_lookup(events, reason, 200, category=card.category)


@pytest.mark.parametrize(
    "source",
    [{"type": "api", "name": "oai-weather"}, {"type": "url", "url": "oai-weather"}],
)
def test_weather_feed_without_a_citable_page_stays_unverified(wire, events, source):
    calls, reply = wire
    search, message = reply["output"]
    search["action"]["sources"] = [source]
    message["content"][0].update(text="Lluvia por la tarde.", annotations=[])
    assert remote.lookup(CARD, PREFS) is None
    assert len(calls) == 1
    _assert_lookup(events, "weather_feed_only", 200)


def test_weather_checks_even_the_citation_in_a_discarded_widget(wire, events):
    calls, reply = wire
    parts = reply["output"][1]["content"]
    citation = dict(
        parts[0]["annotations"][0],
        start_index=0,
        end_index=10,
        url="https://unverified.example.com/private",
    )
    parts.insert(0, {"type": "output_text", "text": WIDGET, "annotations": [citation]})
    assert remote.lookup(CARD, PREFS) is None
    assert len(calls) == 1
    _assert_lookup(events, "sources_rejected", 200)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"start_index": -1}, "citation_bounds"),
        ({"end_index": 99}, "citation_bounds"),
        ({"start_index": None}, "citation_bounds"),
        ({"end_index": None}, "citation_bounds"),
        ({"url": "http://private.example.com/report"}, "citation_url"),
        ({"type": "file_citation"}, "citation_type"),
        ({"url": "https://unverified.example.com/report"}, "sources_rejected"),
    ],
)
def test_weather_citation_errors_remain_private_and_distinct(wire, events, changes, reason):
    calls, reply = wire
    part = reply["output"][1]["content"][0]
    part["annotations"][0].update(changes)
    assert remote.lookup(CARD, PREFS) is None
    assert len(calls) == 1
    _assert_lookup(events, reason, 200)


@pytest.mark.parametrize(
    ("shape", "reason"),
    [
        ("refusal", "unsupported_content"),
        ("non-text", "unsupported_content"),
        ("long", "answer_too_long"),
        ("long-multipart", "answer_too_long"),
        ("extra-message", "multiple_messages"),
    ],
)
def test_rejected_message_shape_logs_only_the_specific_reason(wire, events, shape, reason):
    _, reply = wire
    message = reply["output"][1]
    parts = message["content"]
    if shape == "refusal":
        parts[:] = [{"type": "refusal", "refusal": "private refusal"}]
    elif shape == "non-text":
        parts.append({"type": "output_image", "image_url": "private image"})
    elif shape == "long":
        parts[0]["text"] = parts[0]["text"].ljust(1401, "a")
    elif shape == "long-multipart":
        parts[0]["text"] = parts[0]["text"].ljust(700, "a")
        parts.append({"type": "output_text", "text": "b" * 701, "annotations": []})
    else:
        reply["output"].append(dict(message))
    assert remote.lookup(CARD, PREFS) is None
    _assert_lookup(events, reason, 200)
