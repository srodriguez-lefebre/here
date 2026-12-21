"""Synthetic Spanish meeting statements for local memory and the opt-in AI filter."""

import unicodedata

import pytest
from here.intelligence.memory_changes import Change
from here.intelligence.memory_signals import parse, relevant


def _fold(text):
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text.casefold())
        if not unicodedata.combining(char)
    )


@pytest.mark.parametrize(
    ("sentence", "kind", "subjects"),
    [
        ("La reserva ya quedó confirmada", "done", ("reserva",)),
        ("Ya confirmé la reserva y envié el presupuesto", "done", ("reserva", "presupuesto")),
        ("El contrato ya lo revisamos ayer", "done", ("contrato",)),
        ("La garantía finalmente no hace falta pedirla", "cancel", ("garantia",)),
        ("Habría que llamar al electricista", "open", ("electricista",)),
        ("Volvemos a abrir la reserva", "reopen", ("reserva",)),
    ],
)
def test_task_changes_keep_their_subjects_and_original_sentence(sentence, kind, subjects):
    assert relevant(sentence)
    changes = parse(sentence)
    assert len(changes) == len(subjects)
    for change in changes:
        assert isinstance(change, Change) and change.kind == kind
        assert change.quote == sentence
    for subject in subjects:
        assert sum(subject in _fold(change.subject) for change in changes) == 1


@pytest.mark.parametrize(
    ("sentence", "kind", "topic", "detail"),
    [
        ("El presupuesto pasó de 1000 a 1500 pesos.", "budget", "presupuesto", "1500"),
        ("La fecha de entrega se pasó al viernes.", "date", "entrega", "viernes"),
        ("Decidimos usar madera para el piso.", "decision", "piso", "madera"),
        ("La responsable de la entrega es Lucía.", "owner", "entrega", "lucia"),
        ("Me comprometo a enviar el contrato mañana.", "commitment", "contrato", "enviar"),
    ],
)
def test_project_facts_keep_the_updated_detail_and_exact_quote(sentence, kind, topic, detail):
    assert relevant(sentence)
    changes = parse(sentence)
    matches = [change for change in changes if change.kind == kind]
    assert matches
    for change in changes:
        assert isinstance(change, Change) and change.quote == sentence
    assert any(
        topic in text and detail in text.replace(".", "").replace(" ", "")
        for change in matches
        for text in [_fold(f"{change.subject} {change.value}")]
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "Buen día, ¿cómo andás?",
        "Estuvo lindo el fin de semana.",
        "¿La reserva ya quedó confirmada?",
        "¿Ya confirmé la reserva y envié el presupuesto?",
        "¿Habría que llamar al electricista?",
        "¿Qué tareas nos quedan?",
        "No sé si ya revisamos el contrato.",
        "Todavía no confirmé la reserva.",
        "El contrato no lo revisamos ayer.",
        "No decidimos cambiar de proveedor.",
        "Si la reserva ya quedó confirmada, podríamos viajar.",
        "Si el presupuesto subiera a 1500 pesos, lo hablaríamos.",
        "Quizás podríamos pasar la entrega al viernes.",
    ],
)
def test_chatter_questions_negation_and_hypotheses_do_not_update_or_trigger_ai(sentence):
    assert parse(sentence) == []
    assert not relevant(sentence)
