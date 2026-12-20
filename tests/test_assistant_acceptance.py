"""Synthetic conversational acceptance cases. No provider or real meeting data."""

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences

LOCAL = Preferences(enabled=True)
WEB = Preferences(enabled=True, web=True, city="Montevideo, Uruguay")
TASKS = ("enviar el presupuesto", "reservar sala", "llamar al taller", "pedir planos", "cotizar")


def with_tasks() -> Engine:
    engine = Engine()
    for task in TASKS:
        engine.process(f"Hay que {task}.", LOCAL)
    return engine


@pytest.mark.parametrize(
    "question", ["¿Qué falta cerrar esta reunión?", "¿Qué nos queda pendiente?"]
)
def test_recall_tasks(question: str) -> None:
    cards = with_tasks().process(question, LOCAL)
    assert any(all(task in card.body.lower() for task in TASKS) for card in cards)


@pytest.mark.parametrize(
    "question",
    [
        "¿Hay algún pendiente?",
        "Hay algún pendiente",
        "¿Qué queda cerrar por esta parte?",
        "¿Tenemos algo pendiente?",
    ],
)
def test_conversational_pending_questions_always_use_current_meeting(question):
    prefs = Preferences(enabled=True, web=True, ai=True)
    engine = with_tasks()
    engine.process("Ya envié el presupuesto.", prefs)
    (answer,) = engine.process(question, prefs)
    assert answer.category == "tasks" and not answer.query
    assert "presupuesto" not in answer.body and all(task in answer.body for task in TASKS[1:])

    engine.reset()
    (empty,) = engine.process(question, prefs)
    assert empty.category == "tasks" and not empty.query
    assert "no tengo pendientes" in empty.body.casefold()
    assert not any(task in empty.body for task in TASKS)


@pytest.mark.parametrize(
    "statement",
    [
        "Hay algún pendiente que se resolvió ayer.",
        "Tenemos algo pendiente de entrega.",
        "Anotamos qué queda cerrar por esta parte del contrato.",
    ],
)
def test_task_recall_does_not_fire_on_incidental_mentions(statement):
    assert not with_tasks().process(statement, Preferences(enabled=True, web=True, ai=True))


def test_completed_task() -> None:
    engine = with_tasks()
    engine.process("Ya envié el presupuesto", LOCAL)
    cards = engine.process("¿Qué nos queda pendiente?", LOCAL)
    assert any(
        "presupuesto" not in c.body.lower() and all(task in c.body.lower() for task in TASKS[1:])
        for c in cards
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("el monitor salía mil pesos", "el monitor sale mil quinientos pesos"),
        ("Decidimos usar azul para el logo", "Decidimos usar rojo para el logo"),
    ],
)
def test_project_revision(before: str, after: str) -> None:
    engine = Engine()
    engine.set_context(
        [
            dict(
                meeting_id="earlier",
                title="Ejemplo",
                text=before,
                started_at="2026-12-01T01:00:00Z",
            )
        ]
    )
    cards = engine.process(after, LOCAL)
    assert any(c.meeting_id == "earlier" and c.quote == before for c in cards)


def test_implicit_arithmetic() -> None:
    cards = Engine().process("no sé cuánto es tres por cinco", LOCAL)
    assert any(c.category == "calculation" and "15" in c.body for c in cards)


def test_minimal_places_query() -> None:
    prompt = "Estaría bueno tomar algo en un bar hoy de noche en Punta Carretas"
    assert not any(c.query for c in Engine().process(prompt, LOCAL))
    queries = [c.query.lower() for c in Engine().process(prompt, WEB) if c.category == "places"]
    assert any(
        "punta carretas" in q
        and "bar" in q
        and "estaría bueno" not in q
        and ("uruguay" in q or "montevideo" in q)
        for q in queries
    )


def test_regional_exchange() -> None:
    cards = Engine().process("¿A cuánto está el dólar hoy?", WEB)
    queries = [c.query.lower() for c in cards if c.category == "exchange"]
    assert any(
        "ars" not in q and any(region in q for region in ("montevideo", "uruguay", "uyu"))
        for q in queries
    )


def test_referential_search() -> None:
    engine = Engine()
    engine.process("Dicen que hay algo del botón de arrepentimiento que estaría bueno saber", WEB)
    cards = engine.process("Here, averiguame esto", WEB)
    assert any(
        "botón de arrepentimiento" in c.query.lower()
        and "dicen" not in c.query.lower()
        and "estaría" not in c.query.lower()
        for c in cards
    )


def test_contextual_tradeoff_uses_only_abstract_signals():
    ai = Preferences(enabled=True, ai=True)
    e = Engine()
    assert not e.process("El presupuesto de Acme es limitado.", ai)
    result = e.process("Me preocupa cómo vamos a mantener la calidad.", ai)
    assert result and "costo" in result[0].query and "calidad" in result[0].query
    assert "Acme" not in result[0].query and "mantener" not in result[0].query
    e.forget_prompt()
    assert not e.process("Me preocupa cómo vamos a mantener la calidad.", ai)
    assert not e.process("¿Cómo andás?", ai)


def test_decision_question_does_not_revive_closed_task():
    engine = with_tasks()
    engine.process("Ya envié el presupuesto.", LOCAL)
    assert all(
        c.category != "tasks" for c in engine.process("¿Hay que enviar el presupuesto?", LOCAL)
    )
    assert "presupuesto" not in engine.process("¿Qué falta cerrar esta reunión?", LOCAL)[0].body


@pytest.mark.parametrize(
    "phrase",
    [
        "¿Cómo te va?",
        "¿Qué hacés?",
        "¿Cómo andan todos?",
        "¿Qué tal todo?",
        "No voy a salir a tomar algo en Punta Carretas.",
    ],
)
def test_no_trivial_interventions(phrase):
    assert not Engine().process(
        phrase, Preferences(enabled=True, web=True, ai=True, city="Montevideo")
    )


def test_no_proactive_names_or_question_as_evidence():
    e = Engine()
    prefs = Preferences(enabled=True, ai=True)
    result = e.process("No sabemos si Martina viaja mañana.", prefs)
    assert all("Martina" not in c.query for c in result)
    e.set_context(
        [
            dict(
                meeting_id="old",
                title="test",
                started_at="2025",
                text="Decidimos usar rojo para el logo?",
            )
        ]
    )
    assert not e.process("Decidimos usar azul para el logo.", prefs)[0].quote
    e.process("Estamos hablando del botón de arrepentimiento.", WEB)
    assert e.process("Here, averiguame esto.", WEB)[0].query == "botón de arrepentimiento"


def test_close_all_and_ambiguous_completion():
    e = Engine()
    e.process("Hay que llamar al taller.", LOCAL)
    e.process("Hay que pedir planos.", LOCAL)
    e.process("Ya lo hice.", LOCAL)
    assert e.process("¿Qué nos queda pendiente?", LOCAL)[0].body.count("•") == 2
    e.process("Marcá como hecho llamar al taller.", LOCAL)
    e.process("Ya pedimos planos.", LOCAL)
    card = e.process("¿Qué nos queda pendiente?", LOCAL)[0]
    assert "2 resueltos" in card.title and "•" not in card.body
