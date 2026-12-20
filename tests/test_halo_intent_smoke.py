"""Explicit opt-in only. Three synthetic classifications and one public weather search."""

import json
import os
from dataclasses import replace

import httpx
import pytest
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences


def test_intent_provider_smoke(monkeypatch, record_property):
    if os.getenv("HERE_RUN_HALO_INTENT") != "1":
        pytest.skip("Halo intent smoke disabled")
    key = os.environ.pop("HERE_PROVIDER_SMOKE_KEY", None)
    if not key:
        pytest.skip("Dedicated smoke credential absent")
    prefs = Preferences(enabled=True, ai=True, web=True, city="Montevideo Uruguay")
    prompts = (
        "Qué temperatura hay hoy",
        "A qué hora abre el museo del Prado hoy",
        "Qué nos resta resolver del encuentro",
    )
    weather = "clima Montevideo Uruguay temperatura hoy"
    allowed = {*prompts, weather}
    events = []

    def guard(request):
        data = json.loads(request.content)
        question = data["input"]
        if (
            request.method != "POST"
            or request.url != "https://api.openai.com/v1/responses"
            or question not in allowed
            or data["model"] != "gpt-4.1-mini"
            or data["store"] is not False
            or data.get("tools") != ([{"type": "web_search"}] if question == weather else None)
            or (question == weather and data.get("max_tool_calls") != 1)
        ):
            raise ValueError("Unexpected smoke request")
        allowed.remove(question)

    def observe(event, **fields):
        if event in {"lookup_failed", "lookup_completed"}:
            events.append((event, fields["reason"], round(fields["elapsed_seconds"], 2)))

    def client():
        return httpx.Client(
            trust_env=False, follow_redirects=False, event_hooks={"request": [guard]}
        )

    monkeypatch.setattr(remote, "_client", client)
    monkeypatch.setattr(remote, "require_provider_key", lambda: key)
    monkeypatch.setattr(remote.logging_setup, "halo_log", observe)
    results = []
    for phrase in prompts:
        (card,) = Engine().process(f"¿{phrase}?", prefs)
        if card.intent != "classify":
            pytest.fail("Unexpected local detection", pytrace=False)
        result = remote.lookup(card, prefs)
        results.append((result.category, result.intent) if result else None)
        if phrase == prompts[0] and result and result.intent == "web" and result.query == weather:
            reply = remote.lookup(replace(result, intent=""), prefs)
            results.append(
                bool(reply and (reply.url or reply.consulted_urls) and "°" in reply.body)
            )
    monkeypatch.undo()
    report = {"outcomes": results, "events": events, "calls": 4 - len(allowed)}
    record_property("intent", json.dumps(report))
    print(report)
    assert results == [("weather", "web"), True, ("search", "web"), ("questions", "tasks")]
    assert not allowed
