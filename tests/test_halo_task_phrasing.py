"""Spoken task recalls must stay on the meeting's task path, even with AI enabled."""

import pytest
from here.intelligence.assistant_local import Engine as LocalAssistant
from here.intelligence.assistant_types import Preferences
from test_assistant_flow import assistant as assistant
from test_assistant_remote import wire as wire

QUESTIONS = (
    "Después, ¿qué, qué pendientes quedan?",
    "No, no sé, no sé cuáles son las tareas o los pendientes que quedan.",
    "¿Qué tareas faltan por trabajar?",
    "Qué más queda por hacer.",
    "¿Hay algo más para hacer?",
    "¿Qué más nos resta?",
)
ASSIGNMENT = "Lucía se encarga de reservar la sala mañana"
OPEN = ["• revisar el plano", "• enviar el contrato"]


def test_recall_in_halo_after_remote_allowance_is_exhausted(assistant, qtbot, wire):
    assistant._apply_preferences(Preferences(enabled=True, ai=True, web=True, requests=0))
    assistant.feed("Hay que revisar el plano y enviar el contrato.")
    qtbot.waitUntil(lambda: not assistant.work)
    assert getattr(assistant, "current") is None
    assistant.feed("Después, ¿qué, qué pendientes quedan?")
    qtbot.waitUntil(lambda: bool(assistant.current))
    assert assistant.current.category == "tasks"
    assert assistant.current.body.splitlines() == OPEN
    assert not wire[0]


def _meeting(prefs):
    assistant = LocalAssistant()
    assistant.process("Hay que revisar el plano y enviar el contrato.", prefs)
    assistant.process("Hay que pedir el recibo.", prefs)
    assistant.process("Ya pedí el recibo.", prefs)
    return assistant


@pytest.mark.parametrize("question", QUESTIONS)
@pytest.mark.parametrize(
    "prefs",
    [
        Preferences(enabled=True),
        Preferences(enabled=True, ai=True, web=True),
        Preferences(enabled=True, ai=True, web=True, meeting_context=True),
    ],
    ids=["local", "ai-without-context", "meeting-context"],
)
def test_spoken_recall_preserves_explicit_tasks_and_only_sends_opted_in_commitment(question, prefs):
    assistant = _meeting(prefs)
    assert not assistant.process(ASSIGNMENT + ".", prefs)
    assert not assistant.process("La oficina tiene ventanas grandes.", prefs)
    (card,) = assistant.process(question, prefs)
    assert card.category == "tasks" and card.group == "tasks"
    assert card.body.splitlines() == OPEN
    if prefs.meeting_context:
        assert card.query == "¿Qué pendientes quedan?"
        assert card.context == (ASSIGNMENT,)
    else:
        assert not card.query and not card.context


@pytest.mark.parametrize("question", QUESTIONS)
def test_context_permission_alone_never_sends_explicit_tasks_to_generic_ai(question):
    prefs = Preferences(enabled=True, ai=True, web=True, meeting_context=True)
    (card,) = _meeting(prefs).process(question, prefs)
    assert card.category == "tasks" and not card.query and not card.context
    assert card.body.splitlines() == OPEN


@pytest.mark.parametrize(
    "statement",
    [
        "Después vemos qué pendientes quedan.",
        "Ya sé cuáles son las tareas o los pendientes que quedan.",
        "Anotamos qué tareas faltan por trabajar.",
        "El equipo sabe qué más queda por hacer.",
        "Hay algo más para hacer en el jardín.",
        "Trabajar de noche nos resta energía.",
    ],
)
def test_incidental_mentions_do_not_trigger_recall_or_change_open_tasks(statement):
    prefs = Preferences(enabled=True, ai=True, web=True, meeting_context=True)
    assistant = _meeting(prefs)
    assistant.process(ASSIGNMENT + ".", prefs)
    assert not assistant.process(statement, prefs)
    (card,) = assistant.process("¿Qué pendientes quedan?", prefs)
    assert card.body.splitlines() == OPEN and card.context == (ASSIGNMENT,)


@pytest.mark.parametrize(
    "action", ["ir al taller", "enviarle el contrato a Ana", "enviar el contrato"]
)
def test_requested_list_reflects_later_passive_task_in_same_turn(action):
    engine = LocalAssistant()
    prefs = Preferences(enabled=True)
    (card,) = engine.process(f"¿Qué pendientes quedan? Hay que {action}.", prefs)
    assert action in card.body
    assert card.origin == "¿Qué pendientes quedan?"
    assert action in engine.process("¿Qué pendientes quedan?", prefs)[0].body
