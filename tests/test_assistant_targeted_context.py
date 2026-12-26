"""Only opted-in, relevant fragments of this recording can expand a task recall."""

import json
from concurrent.futures import Future
from dataclasses import asdict, replace

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_remote import lookup
from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_halo import _key
from here.ui.assistant_preferences import load, project_file, save
from test_assistant_flow import assistant as assistant
from test_assistant_remote import wire as wire

ASSIGNMENT = "Lucía se encarga de enviar el contrato mañana."
QUESTION = "¿Qué pendientes hay?"
ANSWER = "• Enviar el contrato mañana (Lucía)."


@pytest.fixture
def opted_in():
    return Preferences(enabled=True, ai=True, web=True, meeting_context=True)


@pytest.mark.parametrize(
    "phrase", ["No sé qué pendientes quedan", "No sé qué pendientes queda", "Qué pendientes hay"]
)
def test_unpunctuated_recall_keeps_open_items_from_the_start(phrase):
    prefs = Preferences(enabled=True, ai=True, web=True)
    engine = Engine()
    engine.process("Hay que reservar la sala.", prefs)
    engine.process("Hay que enviar el presupuesto.", prefs)
    engine.process("Ya envié el presupuesto.", prefs)
    for i in range(50):
        engine.process(f"Pasamos al punto {i} del orden del día.", prefs)
    (card,) = engine.process(phrase, prefs)
    assert card.category == "tasks" and not card.query
    assert "reservar la sala" in card.body and "presupuesto" not in card.body


def test_meeting_context_requires_new_consent_even_if_ai_was_enabled(assistant, qtbot, tmp_path):
    prefs = Preferences(enabled=True, ai=True, web=False, reading_time="long")
    assert not prefs.meeting_context
    old = asdict(prefs)
    old.pop("meeting_context")
    path = project_file(tmp_path, "old")
    path.write_text(json.dumps(old), encoding="utf-8")
    assert load(path) == prefs
    dialog = AssistantDialog(assistant.host, load(path), [], assistant._source, assistant._vote)
    qtbot.addWidget(dialog)
    dialog.show()
    control = dialog.meeting_context
    assert "esta reunión" in control.text().casefold() and not control.isChecked()
    control.click()
    assert save(path, dialog.preferences())
    assert load(path) == replace(prefs, meeting_context=True)
    control.click()
    assert save(path, dialog.preferences())
    assert load(path) == prefs
    control.click()
    dialog.ai.click()
    assert not control.isEnabled() and not control.isChecked()
    dialog.ai.click()
    assert control.isEnabled() and not dialog.preferences().meeting_context
    path.write_text(json.dumps(old | {"meeting_context": 1}), encoding="utf-8")
    assert not load(path).meeting_context


def test_explicit_tasks_do_not_need_ai_even_with_permission(opted_in):
    engine = Engine()
    engine.process("Hay que revisar el plano.", opted_in)
    engine.process("Hay que pedir el recibo.", opted_in)
    engine.process("Ya pedí el recibo.", opted_in)
    (answer,) = engine.process(QUESTION, opted_in)
    assert not answer.query and not answer.context
    assert "revisar el plano" in answer.body and "recibo" not in answer.body


def test_recall_requests_only_the_relevant_fragment_once_without_web(opted_in, wire):
    calls, response = wire
    response["output"].pop(0)
    response["output"][0]["content"] = [{"type": "output_text", "text": ANSWER, "annotations": []}]
    engine = Engine()
    engine.set_context(
        [
            dict(
                meeting_id="library-entry",
                title="Informe histórico",
                started_at="2025",
                text="Diego se encarga de presentar el informe.",
            )
        ]
    )
    assert not engine.process(ASSIGNMENT, opted_in)
    assert not engine.process("El equipo se reúne en el edificio violeta.", opted_in)
    (unrelated,) = engine.process("¿Cuánto es tres por cinco?", opted_in)
    assert not unrelated.context and not unrelated.query
    (request,) = engine.process(QUESTION, opted_in)
    assert request.category == "tasks" and request.query
    assert isinstance(request.context, tuple) and len(request.context) == 1
    assert request.context[0].rstrip(".") == ASSIGNMENT.rstrip(".")
    assert not calls
    result = lookup(request, opted_in)
    assert result and result.body.splitlines()[0] == ANSWER
    assert "Diego se encarga de presentar el informe" in result.body
    assert "Informe histórico" in result.body
    (call,) = calls
    data = json.loads(call.content)
    assert not data.get("tools") and data["store"] is False
    payload = json.dumps(data["input"], ensure_ascii=False)
    assert "enviar el contrato" in payload and "Lucía" in payload
    for excluded in ("library-entry", "histórico", "Diego", "violeta"):
        assert excluded not in json.dumps(data, ensure_ascii=False)


@pytest.mark.parametrize(
    ("answer", "supported"),
    [
        ("• Nico debe enviar el contrato mañana.", False),
        ("• Lucía debe enviar el contrato el martes.", False),
        ("• Lucía debe enviar el contrato mañana.", True),
    ],
    ids=["invented-owner", "invented-day", "grounded"],
)
def test_task_recall_checks_owner_and_due_date_against_evidence(opted_in, wire, answer, supported):
    calls, response = wire
    response["output"].pop(0)
    response["output"][0]["content"] = [{"type": "output_text", "text": answer, "annotations": []}]
    engine = Engine()
    engine.process(ASSIGNMENT, opted_in)
    (request,) = engine.process(QUESTION, opted_in)
    (fragment,) = request.context
    assert fragment.rstrip(".") == ASSIGNMENT.rstrip(".")
    result = lookup(request, opted_in)
    assert len(calls) == 1
    if supported:
        assert result and result.body == answer
    else:
        assert result is None


@pytest.mark.parametrize(
    "disabled",
    [
        {"enabled": False},
        {"ai": False},
        {"meeting_context": False},
        {"categories": ("questions", "search")},
    ],
)
def test_targeted_context_cannot_outlive_permissions(opted_in, disabled, wire):
    restricted = replace(opted_in, **disabled)
    engine = Engine()
    engine.process(ASSIGNMENT, restricted)
    (before,) = engine.process(QUESTION, opted_in)
    assert not before.query and not before.context
    engine.process(ASSIGNMENT, opted_in)
    (allowed,) = engine.process(QUESTION, opted_in)
    assert allowed.context
    assert lookup(allowed, restricted) is None
    assert not wire[0]


def test_context_never_attaches_to_other_questions_or_web_searches(opted_in, wire):
    engine = Engine()
    engine.process(ASSIGNMENT, opted_in)
    for phrase in ("¿Cómo podemos organizar la revisión?", "Here, buscá eclipse solar."):
        (request,) = engine.process(phrase, opted_in)
        assert request.query and not request.context
        lookup(replace(request, context=(ASSIGNMENT,)), opted_in)
        assert all("contrato" not in call.content.decode() for call in wire[0])


def test_reset_and_permission_changes_forget_candidates(assistant, qtbot, opted_in, wire):
    assistant._apply_preferences(opted_in)
    for change in ("consent", "recording"):
        assistant.feed(ASSIGNMENT)
        qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
        assert not assistant.current and not wire[0]
        if change == "consent":
            assistant._apply_preferences(replace(opted_in, meeting_context=False))
            assistant._apply_preferences(opted_in)
        else:
            assistant.end()
            assistant.begin()
        assistant.feed(QUESTION)
        qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
        assert assistant.current and "no tengo pendientes" in assistant.current.body.casefold()
        assert not wire[0]
        assistant._action("close")


@pytest.fixture
def pending_recall(assistant, qtbot, opted_in, monkeypatch, request):
    # Simulate a lookup that's already on the wire and cannot be unsent.
    sent = []

    def submit(worker, card, prefs, cancelled):
        future: Future[object] = Future()
        assert future.set_running_or_notify_cancel()
        sent.append((card, future))
        return future

    monkeypatch.setattr(assistant.remote, "submit", submit)
    assistant._apply_preferences(opted_in)
    assistant.feed(ASSIGNMENT)
    assistant.feed(getattr(request, "param", QUESTION))
    qtbot.waitUntil(lambda: not assistant.work and bool(assistant.pending))
    assert len(sent) == 1 and sent[0][0].context
    return sent


def test_completion_invalidates_a_late_task_answer(assistant, qtbot, pending_recall):
    request, future = pending_recall[0]
    assistant.feed("Lucía ya envió el contrato.")
    qtbot.waitUntil(lambda: not assistant.work)
    future.set_result(replace(request, body=ANSWER, context=()))
    assistant._poll()
    assert len(pending_recall) == 1 and not assistant.pending
    assert not any("contrato" in card.body for card in [*assistant.history, *assistant.waiting])
    assert not assistant.current or "contrato" not in assistant.current.body


@pytest.mark.parametrize("pending_recall", ["Here, " + QUESTION], indirect=True)
@pytest.mark.parametrize("success", [True, False], ids=["answer", "fallback"])
def test_context_key_survives_without_retaining_fragments(assistant, pending_recall, success):
    request, future = pending_recall[0]
    expected = _key(request)
    future.set_result(replace(request, body=ANSWER, context=()) if success else None)
    assistant._poll()
    assert assistant.current and assistant.history == [assistant.current]
    assert not assistant.current.context
    assert _key(assistant.current) == expected


def test_failed_passive_recall_stays_silent(assistant, pending_recall):
    _, future = pending_recall[0]
    future.set_result(None)
    assistant._poll()
    assert not assistant.current and not assistant.history and not assistant.waiting


@pytest.mark.parametrize("pending_recall", ["Here, " + QUESTION], indirect=True)
def test_failed_recall_does_not_claim_no_tasks_when_candidates_exist(assistant, pending_recall):
    _, future = pending_recall[0]
    future.set_result(None)
    assistant._poll()
    assert assistant.current
    assert "0" not in assistant.current.title
    assert "no tengo pendientes" not in assistant.current.body.casefold()


@pytest.mark.parametrize(
    "phrase",
    [
        "Here, ¿qué quedó pendiente?",
        "¿Qué tenemos pendiente?",
        "¿Queda algo por hacer?",
        "Che, ¿qué falta cerrar?",
        "¿Qué nos queda por hacer?",
        "¿Nos queda algo pendiente?",
    ],
)
def test_conversational_tasks_after_completion(phrase, opted_in):
    engine = Engine()
    engine.process("Hay que reservar la sala.", opted_in)
    engine.process("Martín se encarga de revisar el presupuesto mañana.", opted_in)
    engine.process("Ya se revisó el presupuesto.", opted_in)
    (answer,) = engine.process(phrase, opted_in)
    assert answer.body == "• reservar la sala" and not answer.query


def test_completion_in_same_chunk_never_sends_stale_assignment(opted_in):
    engine = Engine()
    engine.process(ASSIGNMENT, opted_in)
    assert not engine.process("¿Hay algún pendiente? Lucía ya envió el contrato.", opted_in)
    (answer,) = engine.process(QUESTION, opted_in)
    assert not answer.context and not answer.query
