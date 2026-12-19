from dataclasses import replace

import pytest
from here.intelligence.assistant_opportunities import opportunity
from here.intelligence.assistant_types import Preferences

PREFS = Preferences(enabled=True, web=True, ai=True)
NIGHT = "Estaría bueno tomar algo en un bar hoy de noche en Punta Carretas"
INTEREST = "Dicen que hay algo del botón de arrepentimiento que estaría bueno saber"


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
