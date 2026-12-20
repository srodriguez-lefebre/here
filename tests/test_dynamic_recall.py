"""Local recall from a project file, saved transcripts and confirmed live speech."""

import re

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences

LOCAL = Preferences(enabled=True)
PENDING = "¿Qué pendientes nos quedan?"
NOTE = {
    "context_file": "Contexto-Ejemplo.txt",
    "text": "Hay que confirmar la reserva. Hay que pedir la garantía.",
}
PLAN = "Hay que revisar el contrato. Hay que enviar el presupuesto."
CONFIRMED = "La reserva ya quedó confirmada."
REOPENED = "Volvemos a abrir la reserva."
FACTS = (
    "El presupuesto es de 1000 pesos. La entrega es el lunes. "
    "Ana se encarga de la compra. Decidimos usar madera para el mostrador."
)
UPDATES = (
    "El presupuesto es de 1500 pesos.",
    "La entrega es el jueves.",
    "Lucía se encarga de la compra.",
    "Decidimos usar acero para el mostrador.",
    "Martín se compromete a enviar el informe el viernes.",
)


def _meeting(day, text):
    return {
        "meeting_id": f"demo-{day}",
        "started_at": f"2026-12-{day:02d}T10:00:00Z",
        "title": f"Sesión {day}",
        "text": text,
    }


def _session(saved, *updates, initial=PLAN):
    # Newest meeting first, as in the project store. A fresh engine has no live cache.
    engine = Engine()
    entries = [NOTE, _meeting(1, initial)]
    if saved:
        entries.insert(0, _meeting(2, " ".join(updates)))
    engine.set_context(entries)
    if not saved:
        for line in updates:
            engine.process(line, LOCAL)
    return engine


def _ask(engine, question=PENDING):
    (card,) = engine.process(question, LOCAL)
    assert not card.query and not card.context
    assert card.body.strip() and card.body != question
    return card.body.casefold()


@pytest.mark.parametrize("saved", [False, True], ids=["live", "reloaded"])
@pytest.mark.parametrize(
    ("phrase", "closed"),
    [
        (CONFIRMED, {"reserva"}),
        ("Ya confirmé la reserva y envié el presupuesto.", {"reserva", "presupuesto"}),
        ("El contrato ya lo revisamos ayer.", {"contrato"}),
        ("La garantía finalmente no hace falta pedirla.", {"garantía"}),
    ],
)
def test_only_resolved_or_cancelled_items_leave_the_list(saved, phrase, closed):
    pending = _ask(_session(saved, phrase))
    for subject in {"reserva", "presupuesto", "garantía", "contrato"}:
        assert (subject in pending) == (subject not in closed)


def test_reopening_and_adding_work_survive_saving_the_transcript():
    suggestion = "Habría que llamar al electricista."
    engine = _session(False, CONFIRMED)
    assert "reserva" not in _ask(engine)
    engine.process(REOPENED, LOCAL)
    engine.process(suggestion, LOCAL)
    for source in (engine, _session(True, CONFIRMED, REOPENED, suggestion)):
        pending = _ask(source)
        assert pending.count("reserva") == 1
        assert "llamar" in pending and "electricista" in pending


@pytest.mark.parametrize("saved", [False, True], ids=["live", "reloaded"])
def test_questions_negations_and_hypotheses_leave_tasks_unchanged(saved):
    engine = _session(
        saved,
        "¿La reserva ya quedó confirmada?",
        "El contrato todavía no lo revisamos.",
        "Si ya envié el presupuesto, avisame.",
        "Quizás la garantía ya no haga falta.",
        "Si cambia el horario, habría que llamar al electricista.",
    )
    pending = _ask(engine)
    assert all(item in pending for item in ("reserva", "contrato", "presupuesto", "garantía"))
    assert "electricista" not in pending


@pytest.mark.parametrize("saved", [False, True], ids=["live", "reloaded"])
def test_ambiguous_confirmation_does_not_resolve_either_reservation(saved):
    initial = "Hay que confirmar la reserva del hotel. Hay que confirmar la reserva del salón."
    engine = Engine()
    entries = [_meeting(1, initial)]
    if saved:
        entries.insert(0, _meeting(2, CONFIRMED))
    engine.set_context(entries)
    if not saved:
        engine.process(CONFIRMED, LOCAL)
    pending = _ask(engine)
    assert "hotel" in pending and "salón" in pending


@pytest.mark.parametrize("saved", [False, True], ids=["live", "reloaded"])
@pytest.mark.parametrize(
    ("question", "expected", "obsolete"),
    [
        ("¿Cuál es el presupuesto?", ("1500",), "1000"),
        ("¿Cuándo es la entrega?", ("jueves",), "lunes"),
        ("¿Quién se encarga de la compra?", ("lucía",), "ana"),
        ("¿Qué decidimos?", ("acero",), "madera"),
        ("¿Qué compromisos asumimos?", ("martín", "informe", "viernes"), ""),
    ],
)
def test_recall_uses_latest_confirmed_values(saved, question, expected, obsolete):
    engine = _session(
        saved,
        *UPDATES,
        "¿La entrega es el martes?",
        "Si el presupuesto es de 9000 pesos, lo discutimos.",
        "Quizás Pedro se encarga de la compra.",
        initial=FACTS,
    )
    answer = re.sub(r"(?<=\d)[., ](?=\d)", "", _ask(engine, question))
    assert all(word in answer for word in expected)
    assert not obsolete or not re.search(rf"\b{obsolete}\b", answer)
    assert all(word not in answer for word in ("martes", "9000", "pedro"))


def test_new_project_drops_file_and_both_saved_and_live_facts():
    engine = _session(False, *UPDATES, initial=FACTS)
    engine.set_context([_meeting(3, "Hay que limpiar el local. El presupuesto es de 7200 pesos.")])
    pending = _ask(engine)
    assert "limpiar" in pending and "reserva" not in pending and "informe" not in pending
    budget = re.sub(r"(?<=\d)[., ](?=\d)", "", _ask(engine, "¿Cuál es el presupuesto?"))
    assert "7200" in budget and "1000" not in budget and "1500" not in budget
    for question in ("¿Cuándo es la entrega?", "¿Qué decidimos?", "¿Qué compromisos asumimos?"):
        for card in engine.process(question, LOCAL):
            assert not card.query and not card.context
            assert not any(
                word in card.body.casefold() for word in ("lunes", "jueves", "acero", "martín")
            )


def test_saved_review_applies_completion_beyond_the_old_transcript_prefix():
    transcript = "Seguimos conversando. " * 2500 + CONFIRMED
    pending = _ask(_session(True, transcript))
    assert "reserva" not in pending and "contrato" in pending
