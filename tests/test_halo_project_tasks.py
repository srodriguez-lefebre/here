"""Synthetic project task recall across meetings, with an isolated provider transport."""

import json

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences
from test_assistant_flow import assistant as assistant
from test_assistant_remote import wire as wire

LOCAL = Preferences(enabled=True)
OPTED_IN = Preferences(enabled=True, ai=True, web=True, meeting_context=True)
QUESTION = "¿Qué pendientes nos quedan?"


def _entry(day, title, text):
    return {
        "meeting_id": f"meeting-{day}",
        "started_at": f"2026-12-{day:02d}T10:00:00Z",
        "title": title,
        "text": text,
    }


FIRST = _entry(1, "Plan inicial", "Hay que enviar el contrato. Pendiente: revisar el plano.")
SECOND = _entry(2, "Coordinación", "Ana debe pedir los costos el lunes.")


@pytest.mark.parametrize(
    "question",
    [
        "Bien, no sé qué tarea nos queda.",
        "¿Qué tarea nos quedan?",
        QUESTION,
        "¿Qué tareas quedan pendientes?",
        "¿Qué tarea queda pendiente?",
        "¿Qué tareas nos quedan pendientes?",
    ],
)
def test_conversational_recall_uses_explicit_project_and_live_tasks_locally(question):
    engine = Engine()
    engine.set_context([FIRST, SECOND])
    engine.process("Hay que confirmar el horario.", OPTED_IN)
    (card,) = engine.process(question, OPTED_IN)
    assert card.category == "tasks" and not card.query and not card.context
    body = card.body.casefold()
    for item in ("enviar el contrato", "revisar el plano", "ana", "pedir los costos", "lunes"):
        assert item in body
    assert "confirmar el horario" in body
    assert FIRST["title"] in card.body and SECOND["title"] in card.body


def test_commitment_recall_preserves_quotes_before_pending_fallback():
    engine = Engine()
    for phrase in ("Me comprometo a enviar el informe", "Ana debe pedir los costos el lunes"):
        engine.process(phrase, OPTED_IN)
    card = engine.recall_intent("commitments")
    assert card.title == "Compromisos"
    assert "Me comprometo a enviar el informe" in card.body
    assert "Ana debe pedir los costos el lunes" in card.body
    assert (
        engine.recall_intent("commitments", "informe").quote == "Me comprometo a enviar el informe"
    )


def test_questions_are_not_assignments_and_repeated_tasks_appear_once():
    engine = Engine()
    engine.set_context(
        [
            FIRST,
            _entry(2, "Revisión", "Pendiente: enviar el contrato. ¿Hay que emitir la factura?"),
            _entry(3, "Consultas", "¿Ana debe pedir un taxi? ¿Ya envié el contrato?"),
        ]
    )
    engine.process("Hay que revisar el plano.", LOCAL)
    (card,) = engine.process(QUESTION, LOCAL)
    body = card.body.casefold()
    assert body.count("enviar el contrato") == 1
    assert body.count("revisar el plano") == 1
    assert "factura" not in body and "taxi" not in body


@pytest.mark.parametrize("live", [False, True], ids=["later-meeting", "current-recording"])
def test_completion_retires_only_the_matching_task_even_with_newest_entry_first(live):
    engine = Engine()
    done = "Ya envié el contrato."
    entries = [SECOND, FIRST]
    if not live:
        entries.insert(0, _entry(3, "Seguimiento", done))
    engine.set_context(entries)
    if live:
        engine.process(done, LOCAL)
    (card,) = engine.process(QUESTION, LOCAL)
    body = card.body.casefold()
    assert "contrato" not in body
    assert "revisar el plano" in body and "pedir los costos" in body


def test_reset_keeps_project_tasks_but_replacing_the_snapshot_discards_old_evidence():
    engine = Engine()
    engine.set_context([FIRST])
    engine.process("Hay que confirmar el horario.", LOCAL)
    engine.reset()
    (card,) = engine.process(QUESTION, LOCAL)
    assert "contrato" in card.body.casefold() and "horario" not in card.body.casefold()
    engine.set_context([SECOND])
    (other,) = engine.process(QUESTION, LOCAL)
    assert "costos" in other.body.casefold() and "contrato" not in other.body.casefold()
    assert FIRST["title"] not in other.body
    engine.set_context([])
    (empty,) = engine.process(QUESTION, LOCAL)
    assert "costos" not in empty.body.casefold() and SECOND["title"] not in empty.body


def test_automatic_task_updates_do_not_display_other_project_items():
    engine = Engine()
    engine.set_context([FIRST, SECOND])
    for phrase in ("Hay que llamar al taller.", "Ya llamé al taller.", "Ya envié el contrato."):
        (update,) = engine.process(phrase, LOCAL)
        assert "plano" not in update.body and SECOND["title"] not in update.body
    (recall,) = engine.process(QUESTION, LOCAL)
    assert "plano" in recall.body and SECOND["title"] in recall.body
    assert "contrato" not in recall.body and "taller" not in recall.body


@pytest.mark.parametrize("timeout", [False, True], ids=["success", "timeout"])
def test_live_lookup_never_sends_project_history_and_preserves_local_results(
    assistant, qtbot, wire, timeout
):
    calls, response = wire
    if timeout:
        response.clear()
    else:
        response["output"].pop(0)
        response["output"][0]["content"] = [
            {"type": "output_text", "text": "• Lucía reserva la sala mañana.", "annotations": []}
        ]
    assignment = "Lucía se encarga de reservar la sala mañana"
    assistant.set_context([FIRST])
    assistant._apply_preferences(OPTED_IN)
    assistant.feed("Hay que confirmar el horario.")
    assistant.feed(assignment + ".")
    assistant.feed(QUESTION)
    qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
    (call,) = calls
    payload = json.loads(call.content)
    assert not payload.get("tools") and payload["store"] is False
    sent = json.loads(payload["input"])
    assert sent == {"question": "¿Qué pendientes quedan?", "fragments": [assignment]}
    card = assistant.current
    assert card and card.category == "tasks" and not card.context
    assert FIRST["title"] in card.body
    assert "contrato" in card.body.casefold() and "horario" in card.body.casefold()
    if not timeout:
        assert "Lucía" in card.body
