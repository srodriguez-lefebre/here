"""One public-city Halo lookup. The live transport requires both explicit opt-ins."""

import json
import os
import re
from datetime import datetime, timezone

import httpx
import pytest
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences


def _weather_report(monkeypatch, key, transport):
    prefs = Preferences(enabled=True, web=True, city="Montevideo Uruguay")
    (request_card,) = Engine().process("¿Cómo está el clima?", prefs)
    if request_card.category != "weather" or request_card.query != "clima Montevideo Uruguay":
        raise ValueError("Unexpected weather detection")
    report = dict(attempts=0, http=None, evidence="none", sources=0, length=0)

    def guard(request):
        report["attempts"] += 1
        data = json.loads(request.content)
        if (
            report["attempts"] != 1
            or request.method != "POST"
            or request.url != "https://api.openai.com/v1/responses"
            or data.get("input") != request_card.query
            or data.get("model") != "gpt-4.1-mini"
            or data.get("store") is not False
            or data.get("tools") != [{"type": "web_search"}]
            or data.get("tool_choice") != "required"
            or data.get("max_tool_calls") != 1
            or data.get("include") != ["web_search_call.action.sources"]
        ):
            raise ValueError("Unexpected weather request")

    def observe(response):
        report["http"] = response.status_code
        response.read()
        if response.is_success:
            body = response.json()
            if re.fullmatch(r"gpt-4\.1-mini(?:-\d{4}-\d{2}-\d{2})?", str(body.get("model"))):
                report["model"] = body["model"]
            usage = body.get("usage") or {}
            for field in ("input_tokens", "output_tokens", "total_tokens", "cost"):
                if type(usage.get(field)) in (int, float):
                    report[field] = usage[field]

    def client():
        return httpx.Client(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [guard], "response": [observe]},
        )

    def observe_result(event, **fields):
        if event in {"lookup_failed", "lookup_completed"}:
            report["reason"] = fields.get("reason")
            report["seconds"] = round(fields["elapsed_seconds"], 2)

    monkeypatch.setattr(remote.logging_setup, "halo_log", observe_result)
    monkeypatch.setattr(remote, "require_provider_key", lambda: key)
    monkeypatch.setattr(remote, "_client", client)
    card = remote.lookup(request_card, prefs)
    if card:
        sources = (card.url,) if card.url else card.consulted_urls
        report.update(
            evidence="cited" if card.url else "consulted",
            sources=len(sources),
            https=all(remote.valid_url(url) for url in sources),
            length=len(card.body),
            words=len(card.body.split()),
            lines=len(card.body.splitlines()),
        )
    return report


def _check_report(report):
    assert report["attempts"] == 1 and report["http"] == 200
    assert report["evidence"] in {"cited", "consulted"}
    assert report["sources"] > 0 and report["https"]
    assert 0 < report["length"] <= 140
    assert 0 < report["words"] <= 30 and report["lines"] == 1


def test_weather_consulted_source_without_inline_citation(monkeypatch):
    text = "Montevideo, 20 de diciembre, 28 °C y sin lluvia próxima."
    source = {"type": "url", "url": "https://weather.example.com/montevideo"}
    reply = {
        "status": "completed",
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        "output": [
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "sources": [source]},
            },
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            },
        ],
    }
    wire = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    report = _weather_report(monkeypatch, "synthetic-test-key", wire)
    _check_report(report)
    assert report["evidence"] == "consulted" and report["sources"] == 1
    assert report["reason"] == "sources_only"
    assert report["length"] == len(text) and report["total_tokens"] == 120


def test_halo_weather_provider_smoke(monkeypatch, record_property):
    if os.getenv("HERE_RUN_HALO_WEATHER") != "1":
        pytest.skip("Halo weather smoke disabled")
    key = os.environ.pop("HERE_PROVIDER_SMOKE_KEY", None)
    if not key:
        pytest.skip("Dedicated smoke credential absent")
    record_property("date", datetime.now(timezone.utc).date().isoformat())
    try:
        report = _weather_report(monkeypatch, key, httpx.HTTPTransport(trust_env=False, retries=0))
    except Exception as exc:
        pytest.fail(f"Weather smoke failed ({type(exc).__name__})", pytrace=False)
    del key
    record_property("weather", json.dumps(report))
    print(report)
    _check_report(report)
