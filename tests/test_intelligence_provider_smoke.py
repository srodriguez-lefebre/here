"""Opt-in provider acceptance over controlled source text.

Run only under the root R19 handoff with a dedicated smoke credential and an
isolated environment. JUnit records model, date and usage for ACCEPTANCE.md.
"""

import os
from contextlib import ExitStack
from datetime import datetime, timezone
from threading import Event

import httpx
import pytest
from openai import OpenAI
from test_intelligence_provider import SnapshotSearch
from test_intelligence_verifier import evidence

from here.intelligence import models
from here.intelligence.retrieval import Retriever

SMOKE_SOURCE = "The synthetic planning meeting confirmed the sample is green."


def test_real_provider_verifies_synthetic_evidence(monkeypatch, record_property):
    smoke_key = os.environ.get("HERE_PROVIDER_SMOKE_KEY")
    if not smoke_key:
        pytest.skip("R19 opt-in provider credential is absent")

    from here.config.settings import Settings
    from here.intelligence import providers
    from here.intelligence.service import IntelligenceService

    settings = Settings(_env_file=None)
    usage = []

    def remember_usage(response):
        if response.is_success:
            response.read()
            reported = response.json().get("usage")
            if isinstance(reported, dict):
                usage.append({
                    key: reported[key]
                    for key in ("input_tokens", "output_tokens", "total_tokens")
                    if type(reported.get(key)) is int
                })

    with ExitStack() as clients:
        def build_client():
            http_client = clients.enter_context(
                httpx.Client(trust_env=False, event_hooks={"response": [remember_usage]})
            )
            return clients.enter_context(OpenAI(
                api_key=smoke_key,
                base_url="https://api.openai.com/v1",
                http_client=http_client,
                max_retries=0,
            ))

        monkeypatch.setattr(providers, "build_client", build_client)
        monkeypatch.setattr(providers, "require_provider_key", lambda: smoke_key)
        provider = providers.OpenAIProvider(model=settings.INTELLIGENCE_MODEL)
        _, snapshot = evidence({"E1": SMOKE_SOURCE})
        service = IntelligenceService(Retriever(SnapshotSearch(snapshot)), provider=provider)
        question = models.QuestionRequest(
            "What color did the synthetic planning meeting confirm? Cite the source.",
            meeting_ids=snapshot.query.meeting_ids,
            mode="provider",
        )
        answer = service.ask(question, Event())

    assert answer.mode == "provider"
    assert any(
        citation.quote and citation.quote in SMOKE_SOURCE
        for claim in answer.claims
        for citation in claim.citations
    )
    assert usage and all(item.get("total_tokens", 0) > 0 for item in usage)
    record_property("model", answer.model)
    record_property("date_utc", datetime.now(timezone.utc).date().isoformat())
    record_property("reported_usage", str(usage))
