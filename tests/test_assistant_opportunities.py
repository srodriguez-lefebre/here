from dataclasses import replace

import pytest
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_opportunities import opportunity
from here.intelligence.assistant_types import Preferences

PREFS = Preferences(enabled=True, web=True, ai=True)
NIGHT = "Estaría bueno tomar algo en un bar hoy de noche en Punta Carretas"
INTEREST = "Dicen que hay algo del botón de arrepentimiento que estaría bueno saber"
ROUTE = (
    "No, no sé cuál es la distancia entre Tacuarembó y Uruguay, eh, perdón, "
    "entre Tacuarembó y Montevideo."
)
WATER = "Para seguir trabajando habría que saber cuál es la composición del agua."


@pytest.mark.parametrize(
    ("passive", "direct", "category", "terms"),
    [
        (
            ROUTE,
            "¿Cuál es la distancia entre Tacuarembó y Montevideo?",
            "search",
            ("distancia", "tacuarembó", "montevideo"),
        ),
        (
            "No sé cuál es la distancia entre Salto y Paysandú.",
            "¿Cuál es la distancia entre Salto y Paysandú?",
            "search",
            ("distancia", "salto", "paysandú"),
        ),
        (WATER, "¿Cuál es la composición del agua?", "concepts", ("composición", "agua")),
    ],
    ids=["corrected-route", "other-cities", "public-topic"],
)
def test_passive_public_lookup_matches_the_direct_question(passive, direct, category, terms):
    (hint,) = Engine().process(passive, PREFS)
    (question,) = Engine().process(direct, PREFS)
    assert hint.category == question.category == category
    assert not hint.urgent and question.urgent
    assert hint.query == question.query
    query = hint.query.casefold()
    assert all(term in query for term in terms)
    assert all(word not in query for word in ("no sé", "perdón", "cuál", "trabajando", "habría"))


@pytest.mark.parametrize(("phrase", "category"), [(ROUTE, "search"), (WATER, "concepts")])
def test_passive_public_lookup_requires_web_and_category_even_with_ai(phrase, category):
    allowed = tuple(item for item in PREFS.categories if item != category)
    assert Engine().process(phrase, replace(PREFS, web=False)) == []
    assert Engine().process(phrase, replace(PREFS, categories=allowed)) == []


@pytest.mark.parametrize(
    "phrase",
    [
        "La distancia entre Tacuarembó y Montevideo figura en el plano.",
        "No quiero saber la distancia entre Tacuarembó y Montevideo.",
        "No sé cuál es la distancia entre Tacuarembó y la casa de Martina.",
        "No sé cuál es la distancia entre Tacuarembó y Uruguay.",
        "Hoy estudiamos la composición del agua.",
        "No habría que saber la composición del agua.",
        "Habría que saber cuál es la composición del equipo de Martina.",
        "Habría que saber cuál es la composición del agua, correo test@example.org.",
    ],
)
def test_passive_public_lookup_ignores_mentions_negations_and_private_data(phrase):
    assert Engine().process(phrase, PREFS) == []


def test_declining_a_public_topic_also_skips_referential_search():
    engine = Engine()
    assert engine.process("No me gustaría saber la composición del agua.", PREFS) == []
    assert not engine.process("Here, averiguame esto.", PREFS)[0].query


def test_public_lookup_keeps_distance_mode_and_multiword_city_names():
    engine = Engine()
    (road,) = engine.process("No sé, cuántos km hay de Treinta y Tres a San José de Mayo.", PREFS)
    (line,) = engine.process(
        "¿Qué distancia hay entre Treinta y Tres y San José de Mayo en línea recta?", PREFS
    )
    assert "por carretera" in road.query and "en línea recta" in line.query
    for result in (road, line):
        assert "Treinta y Tres" in result.query and "San José de Mayo" in result.query


def test_passive_interest_does_not_preempt_explicit_tasks_or_decisions():
    engine = Engine()
    for prefix, expected in (("Pendiente", "tasks"), ("Decidimos que", "decisions")):
        (note,) = engine.process(f"{prefix} hay que saber cuál es la composición del agua.", PREFS)
        assert note.category == expected and not note.query
    (hint,) = engine.process("Hay que saber cuál es la composición del agua.", PREFS)
    assert hint.category == "concepts" and hint.query


@pytest.mark.parametrize("city", ["", "Córdoba"])
def test_neighborhood_beats_default_city(city):
    result = opportunity(NIGHT, replace(PREFS, city=city))
    assert result and result.category == "places"
    assert result.query == "bares abiertos esta noche Punta Carretas Montevideo Uruguay"


def test_city_fallback():
    result = opportunity("Podríamos ir a cenar", replace(PREFS, city="Salto, Uruguay"))
    assert result and result.query == "restaurantes Salto Uruguay"


@pytest.mark.parametrize(
    ("phrase", "topic"),
    [
        (INTEREST, "botón de arrepentimiento"),
        ("Me interesa entender la economía circular", "economía circular"),
        ("Estaría bueno saber más sobre el interés compuesto", "interés compuesto"),
    ],
)
def test_topic(phrase, topic):
    result = opportunity(phrase, PREFS)
    assert result and result.category == "concepts" and result.query == topic


@pytest.mark.parametrize(
    "phrase",
    [
        "¿Cómo andás?",
        "No quiero ir a un bar en Punta Carretas",
        "Me interesa entender la clave de Ana",
        "Me interesa entender el saldo de 203040",
        "Me interesa entender el correo de test@example.com",
        "Ya salimos del bar",
        "Me interesa entender el contrato de Martina",
    ],
)
def test_silence(phrase):
    assert opportunity(phrase, PREFS) is None


def test_minimal_contextual_request():
    raw = "Estamos atrasados con la entrega de Proyecto Ficticio y no llegamos al viernes"
    result = opportunity(raw, PREFS)
    assert result and result.category == "suggestions" and result.body
    assert result.query and "Ficticio" not in result.query and "viernes" not in result.query
    assert opportunity(raw, replace(PREFS, ai=False)) is None


@pytest.mark.parametrize("phrase", [NIGHT, INTEREST])
def test_no_automatic_web_query(phrase):
    result = opportunity(phrase, replace(PREFS, web=False))
    assert not result or not result.query


def test_constraint_pair_without_identifiers():
    result = opportunity("Me preocupa la calidad con el presupuesto de Proyecto X", PREFS)
    assert result and "costo y calidad" in result.query and "Proyecto X" not in result.query
