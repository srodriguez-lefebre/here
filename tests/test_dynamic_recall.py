"""Local recall from a project file, saved transcripts and confirmed live speech."""

import re

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences
from here.intelligence.memory_signals import parse, relevant
from here.intelligence.memory_state import _match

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


@pytest.mark.parametrize("saved", [False, True])
def test_reopened_project_task_keeps_its_source(saved):
    initial = _session(False)
    reopened = _session(saved, CONFIRMED, REOPENED)
    assert reopened._notes.prior == initial._notes.prior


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


def test_completion_requires_unique_object_or_disambiguating_verb():
    choices = ["revisar el contrato", "enviar el contrato"]
    assert _match("mandé el contrato", choices) is None
    assert _match("revisé el contrato", choices) == choices[0]
    choices.append("revisar el contrato de alquiler antes de firmar")
    assert _match("mandé el contrato de alquiler antes de firmar", choices) is None
    assert _match("cerré el contrato de alquiler", choices) == choices[-1]


@pytest.mark.parametrize(
    "verb, action",
    [
        ("mandé", "enviar"),
        ("envié", "mandar"),
        ("solicité", "pedir"),
        ("pedí", "solicitar"),
        ("agendé", "reservar"),
        ("reservé", "agendar"),
        ("contacté", "llamar"),
        ("llamé", "contactar"),
    ],
)
def test_completion_accepts_synonyms(verb, action):
    task = f"{action} el presupuesto"
    assert _match(f"{verb} el presupuesto", [task]) == task


@pytest.mark.parametrize("verb, action", [("pagué", "pedir"), ("compré", "probar")])
def test_conflicting_completion_cannot_close_only_task(verb, action):
    assert _match(f"{verb} el equipo", [f"{action} el equipo"]) is None


def test_list_as_an_object_is_not_generic_completion():
    assert _match("envié la lista de clientes", ["enviar el correo de clientes"]) is None
    assert (
        _match(
            "la lista de clientes",
            ["revisar la lista de clientes"],
            "La lista de clientes ya quedó enviada.",
        )
        is None
    )


@pytest.mark.parametrize("state", ["cerrado", "revisado"])
def test_passive_completion_matches_unique_task(state):
    engine = _session(
        False,
        f"El contrato de alquiler ya quedó {state}.",
        initial="Hay que revisar el contrato de alquiler antes de firmar.",
    )
    assert "contrato" not in _ask(engine)


@pytest.mark.parametrize("saved", [False, True])
def test_natural_closures_replay_with_comma_pronoun_and_passive(saved):
    initial = (
        "Hay que revisar el contrato de alquiler antes de firmar. "
        "Hay que imprimir veinte copias del menú. "
        "Hay que confirmar el horario de la entrega con el proveedor."
    )
    printed = "Ya, la pedí y también imprimí las veinte copias."
    assert relevant(printed)
    assert [c.subject for c in parse(printed)] == ["imprimí las veinte copias"]
    engine = _session(
        saved,
        "Ya revisé el contrato de alquiler antes de firmar.",
        printed,
        "La entrega del proveedor ya quedó cerrada.",
        initial=initial,
    )
    body = _ask(engine)
    assert "contrato" not in body and "copias" not in body and "proveedor" not in body
    assert "reserva" in body and "garantía" in body


@pytest.mark.parametrize(
    "verb", ["hice", "hecho", "envie", "mande", "cerre", "imprimi", "pedi", "pague", "reserve"]
)
def test_completion_verbs_ignore_accents(verb):
    (change,) = parse(f"Ya, {verb} el contrato.")
    action = {
        "envie": "enviar",
        "mande": "mandar",
        "imprimi": "imprimir",
        "pedi": "pedir",
        "pague": "pagar",
        "reserve": "reservar",
    }.get(verb, "gestionar")
    task = f"{action} el contrato"
    assert _match(change.subject, [task]) == task


@pytest.mark.parametrize(
    "prefix",
    [
        "Capaz",
        "Capaz que",
        "Probablemente",
        "Posiblemente",
        "Puede que",
        "Creo que",
        "Supongo que",
        "A lo mejor",
        "Debería",
    ],
)
def test_speculative_completion_never_changes_pending_tasks(prefix):
    phrase = f"{prefix} ya envié el contrato."
    assert not relevant(phrase) and not parse(phrase)
    for saved in (False, True):
        engine = _session(saved, phrase, initial="Hay que enviar el contrato.")
        assert "enviar el contrato" in _ask(engine)


def test_uncertainty_guard_does_not_hide_explicit_checking_tasks():
    phrase = "Hay que comprobar si queda café."
    for saved in (False, True):
        engine = _session(saved, phrase)
        assert "comprobar si queda café" in _ask(engine)


@pytest.mark.parametrize("prefix", ["No", "Quizás", "Tal vez", "Si", "¿"])
def test_completion_with_uncertainty_is_not_a_signal(prefix):
    sentence = f"{prefix} ya, imprimí las veinte copias."
    assert not parse(sentence) and not relevant(sentence)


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
