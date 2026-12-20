"""Opt-in meeting change extraction through the synthetic Responses transport."""

import json
from dataclasses import replace
from threading import Event

import pytest
from here.intelligence import assistant_remote
from here.intelligence.assistant_types import Preferences
from here.intelligence.memory_changes import Change
from here.intelligence.memory_semantic import interpret
from test_assistant_remote import wire as wire

QUOTE = "La reserva ya quedó confirmada."
DONE = dict(kind="done", subject="la reserva", value="", quote=QUOTE)
PREFS = Preferences(enabled=True, ai=True, live_memory=True, city="Ciudad ajena")


def _response(wire, changes):
    _, reply = wire
    part = {"type": "output_text", "text": json.dumps({"changes": changes}), "annotations": []}
    reply["output"] = [
        {"type": "message", "role": "assistant", "status": "completed", "content": [part]}
    ]
    return part


def test_extracts_evidenced_change_without_web_or_unrelated_context(wire):
    calls, _ = wire
    _response(wire, [DONE])
    assert interpret((QUOTE,), replace(PREFS, web=True), Event()) == [Change(**DONE)]
    (request,) = calls
    assert request.method == "POST" and str(request.url) == "https://api.openai.com/v1/responses"
    payload = json.loads(request.content)
    assert payload["store"] is False and not payload.get("tools")
    assert not payload.get("previous_response_id") and not payload.get("conversation")
    assert QUOTE in json.dumps(payload["input"], ensure_ascii=False)
    assert PREFS.city not in json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize(
    ("kind", "subject", "value", "quote"),
    [
        ("open", "enviar el plano", "", "Hay que enviar el plano."),
        ("cancel", "la reserva", "", "Cancelamos la reserva."),
        ("reopen", "la reserva", "", "Volvemos a abrir la reserva."),
        ("decision", "la fachada", "azul", "Decidimos pintar la fachada de azul."),
        ("budget", "el viaje", "500 pesos", "El presupuesto para el viaje es de 500 pesos."),
        ("date", "la visita", "el lunes", "La visita será el lunes."),
        ("owner", "el diseño", "Ana", "Ana coordina el diseño."),
        ("commitment", "enviar el contrato", "Ana", "Ana se compromete a enviar el contrato."),
    ],
)
def test_supported_kinds_preserve_original_evidence(wire, kind, subject, value, quote):
    change = dict(kind=kind, subject=subject, value=value, quote=quote)
    _response(wire, [change])
    assert interpret((quote,), PREFS, Event()) == [Change(**change)]


@pytest.mark.parametrize(
    "invented",
    [
        {"quote": "La reserva ya quedó confirmada"},
        {"quote": "La reserva ya quedó confirmada el jueves."},
        {"subject": "el contrato"},
        {"subject": ""},
        {"kind": "date", "value": "el lunes"},
        {"kind": "owner", "value": "Ana"},
        {"kind": "unknown"},
        {"subject": 42},
    ],
)
def test_no_invented_or_cross_fragment_evidence(wire, invented):
    _response(wire, [DONE | invented])
    fragments = (QUOTE, "Ana debe revisar el contrato el lunes.")
    assert interpret(fragments, PREFS, Event()) == []


@pytest.mark.parametrize(
    "permissions",
    [
        {"enabled": False},
        {"ai": False},
        {"live_memory": False, "meeting_context": True, "web": True},
        {"requests": 0},
    ],
)
def test_independent_consent_and_budget_checked_before_credentials(wire, monkeypatch, permissions):
    monkeypatch.setattr(assistant_remote, "require_provider_key", lambda: pytest.fail("key read"))
    assert interpret((QUOTE,), replace(PREFS, **permissions), Event()) == []
    assert not wire[0]


@pytest.mark.parametrize(
    "fragments",
    [
        (),
        ("",),
        ("Hay que llamar a ana@example.com.",),
        ("Hay que revisar https://example.com.",),
        ("Hay que cambiar la contraseña del equipo.",),
        ("Hay que reemplazar el token de prueba.",),
        ("Hay que llamar al 099123456.",),
        ("Hay que revisar " + "x" * 225,),
        tuple(f"Hay que revisar el documento {i}." for i in range(7)),
    ],
)
def test_rejects_sensitive_or_out_of_bounds_batches_before_network(wire, fragments):
    _response(wire, [DONE])
    assert interpret(fragments, PREFS, Event()) == []
    assert not wire[0]


def test_precancelled_request_never_reaches_transport(wire):
    _response(wire, [DONE])
    cancelled = Event()
    cancelled.set()
    assert interpret((QUOTE,), PREFS, cancelled) == []
    assert not wire[0]


@pytest.mark.parametrize("failure", ["timeout", "incomplete", "not-json", "invalid-shape"])
def test_failure_never_retries_or_guesses_a_change(wire, failure):
    calls, reply = wire
    part = _response(wire, [DONE])
    if failure == "timeout":
        reply.clear()
    elif failure == "incomplete":
        reply["status"] = "incomplete"
    elif failure == "not-json":
        part["text"] = QUOTE
    else:
        part["text"] = json.dumps({"changes": DONE})
    assert interpret((QUOTE,), PREFS, Event()) == []
    assert len(calls) == 1
