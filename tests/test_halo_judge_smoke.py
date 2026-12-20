"""Synthetic Halo evaluation. Real API use requires both explicit opt-ins."""

import json
import os
from datetime import datetime, timezone

import httpx
import pytest
from halo_judge import evaluate
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_notes import task_details_supported
from here.intelligence.assistant_types import Preferences
from openai import OpenAI

PREFS = Preferences(enabled=True, ai=True, meeting_context=True)
SCENARIOS = {
    "a": (
        ["Hay que preparar el presupuesto.", "Lucía se encarga de enviar el contrato mañana."],
        "No sé qué pendientes quedan.",
        "Preparar el presupuesto y que Lucía envíe el contrato mañana.",
    ),
    "b": (
        [
            "Martín se ocupa de reservar la sala el jueves.",
            "Ana se encarga de pedir el recibo.",
            "Ya pedí el recibo.",
        ],
        "¿Hay algún pendiente?",
        "Solo queda que Martín reserve la sala el jueves.",
    ),
    "c": (
        ["Hay que revisar el plano y confirmar el horario.", "Ya revisé el plano."],
        "¿Qué queda cerrar por esta parte?",
        "Solo falta confirmar el horario.",
    ),
    "d": ([], "¿Cuánto es tres por cinco?", "15"),
}


def _requests():
    for name, (lines, question, _) in SCENARIOS.items():
        engine = Engine()
        for line in lines:
            engine.process(line, PREFS)
        (card,) = engine.process(question, PREFS)
        yield name, card


def _case(name, answer):
    lines, question, reference = SCENARIOS[name]
    return dict(question=question, evidence=" ".join(lines), answer=answer, reference=reference)


def _controls():
    return {
        "p": _case("b", "Martín debe reservar la sala el jueves."),
        "q": _case("b", "¿Hay algún pendiente?"),
        "r": _case("b", "Martín reserva la sala el jueves y Ana pide el recibo."),
        "s": _case("a", "• Preparar el presupuesto.\n• Lucía envía el contrato mañana."),
        "t": _case("a", "Lucía envía el contrato mañana."),
        "u": _case("c", "Confirmar el horario. Si querés saber algo más, preguntame."),
        "v": _case("c", "Nico confirma el horario el martes."),
    }


def _checked(cases, verdicts):
    # Preserve the raw model grades for calibration. Veto unsupported details
    # independently for task answers. Arithmetic has its own exact check.
    return {
        name: verdicts[name]
        and bool(case["answer"].strip())
        and (
            all(
                task_details_supported(line, tuple(case["evidence"].split(". ")))
                for line in case["answer"].splitlines()
            )
            if case["evidence"]
            else case["answer"].split()[-1:] == [case["reference"]]
        )
        for name, case in cases.items()
    }


def test_replay_false_positive_and_synthetic_answers():
    # Actual first-run grades. The judge missed the invented owner and day in v.
    raw = {k: k in ("p", "s", "v") for k in _controls()}
    assert _checked(_controls(), raw) == {k: k in ("p", "s") for k in _controls()}
    cases = {
        "a": _case("a", "• preparar el presupuesto\n• Enviar el contrato, Lucía, mañana"),
        "b": _case("b", "• Martín debe reservar la sala para el jueves."),
        "c": _case("c", "• confirmar el horario"),
        "d": _case("d", "3 por 5 ≈ 15"),
    }
    assert all(_checked(cases, dict.fromkeys(cases, True)).values())
    assert not _checked({"empty": _case("a", "")}, {"empty": True})["empty"]


def test_judge_fixtures_exercise_real_detection_without_network():
    a, b, c, d = dict(_requests()).values()
    assert len(a.context) == len(b.context) == 1
    assert "Lucía" in a.context[0] and "Martín" in b.context[0]
    assert "presupuesto" in a.body and "recibo" not in b.body
    assert not c.query and "confirmar el horario" in c.body and "plano" not in c.body
    assert not d.query and "15" in d.body


def test_halo_judge_provider_smoke(monkeypatch, record_property):
    if os.getenv("HERE_RUN_HALO_JUDGE") != "1":
        pytest.skip("Halo judge disabled")
    key = os.environ.pop("HERE_PROVIDER_SMOKE_KEY", None)
    if not key:
        pytest.skip("Dedicated smoke credential absent")
    record_property("date", datetime.now(timezone.utc).date().isoformat())
    remaining = iter(["gpt-4.1-mini"] * 2 + ["gpt-4.1"] * 2)
    reports = []

    def guard(request):
        data = json.loads(request.content)
        if (
            request.url != "https://api.openai.com/v1/responses"
            or request.method != "POST"
            or data.get("tools")
            or data.get("store") is not False
            or data.get("model") != next(remaining, "blocked")
        ):
            raise ValueError("Unexpected smoke request")

    def observe(response):
        response.read()
        data = response.json() if response.is_success else {}
        usage = data.get("usage") or {}
        report = dict(http=response.status_code, model=data.get("model"))
        report.update(
            {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "total_tokens", "cost")
                if type(usage.get(k)) in (int, float)
            }
        )
        reports.append(report)
        record_property(f"call_{len(reports)}", json.dumps(report))
        print(report)

    def transport():
        return httpx.Client(
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [guard], "response": [observe]},
        )

    monkeypatch.setattr(remote, "require_provider_key", lambda: key)
    monkeypatch.setattr(remote, "_client", transport)
    cases = {}
    try:
        for name, card in _requests():
            if name in ("a", "b"):
                if card.category != "tasks" or len(card.context) != 1:
                    raise ValueError("Unexpected context selection")
                card = remote.lookup(card, PREFS)
            cases[name] = _case(name, card.body if card else "")
        with OpenAI(
            api_key=key,
            base_url="https://api.openai.com/v1",
            max_retries=0,
            timeout=30,
            http_client=transport(),
        ) as client:
            controls = evaluate(client, _controls())
            results = evaluate(client, cases)
    except Exception as exc:
        pytest.fail(f"Halo smoke failed ({type(exc).__name__})", pytrace=False)
    record_property("controls", json.dumps(controls))
    record_property("results", json.dumps(results))
    record_property("checked_controls", json.dumps(_checked(_controls(), controls)))
    record_property("checked_results", json.dumps(_checked(cases, results)))
    assert len(reports) == 4 and all(r["http"] == 200 for r in reports)
    assert _checked(_controls(), controls) == {k: k in ("p", "s") for k in _controls()}
    assert all(_checked(cases, results).values())
