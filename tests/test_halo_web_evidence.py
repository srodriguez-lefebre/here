"""Distinguish a cited claim from pages merely consulted by Halo's web search."""

from dataclasses import replace

import pytest
from here.intelligence import assistant_remote as remote
from test_assistant_remote import CARD, PREFS, URL, WIDGET
from test_assistant_remote import wire as wire

OTHER = "https://another.example.org/guide"
PLACES = replace(CARD, category="places", query="bares abiertos esta noche Punta Carretas")


@pytest.mark.parametrize("same_line", [False, True])
@pytest.mark.parametrize("rain", [False, True])
def test_multiple_citations_must_support_the_forecast_line(wire, same_line, rain):
    search, message = wire[1]["output"]
    search["action"]["sources"].append(dict(type="url", url=OTHER))
    forecast = "Mañana habrá lluvia." if rain else "Mañana, 30 °C con sol."
    markers = f"([weather.example.com]({URL})) ([another.example.org]({OTHER}))"
    text = f"{forecast} {markers}" if same_line else f"Dato no relacionado. {markers}\n{forecast}"
    message["content"][0].update(
        text=text,
        annotations=[
            dict(
                type="url_citation",
                url=url,
                start_index=text.index(url),
                end_index=text.index(url) + len(url),
            )
            for url in (URL, OTHER)
        ],
    )
    card = (
        replace(CARD, query="Rosario lluvia mañana", goal="")
        if rain
        else replace(CARD, query="clima Rosario mañana", goal="Pronóstico para mañana")
    )
    result = remote.lookup(card, PREFS)
    if same_line:
        assert result and result.body == forecast and result.consulted_urls == (URL, OTHER)
    else:
        assert result is None


@pytest.mark.parametrize(
    "question",
    [
        "¿Puedo tomar ibuprofeno con aspirina?",
        "¿Puedo despedir a un empleado sin indemnización?",
        "¿Cuánto paracetamol puedo tomar?",
        "¿Qué plazo tengo para impugnar un despido?",
        "¿Puedo tomar amoxicilina con alcohol?",
        "¿Puedo echar a un empleado sin pagarle nada?",
        "¿Qué pasa si mezclo clonazepam y cerveza?",
        "¿Está permitido suspender a una trabajadora?",
    ],
)
@pytest.mark.parametrize("field", ["query", "goal", "body"])
def test_sensitive_language_requires_direct_evidence(wire, question, field):
    _uncited(wire, question if field == "body" else "Respuesta de prueba.")
    card = replace(
        CARD,
        category="search",
        query=question if field == "query" else "consulta",
        goal=question if field == "goal" else "",
    )
    result = remote._answer(card, wire[1]["output"], True)
    assert isinstance(result, remote._Failure) and result.reason == "citation_missing"


def _uncited(wire, text):
    _, reply = wire
    search, message = reply["output"]
    message["content"][0].update(text=text, annotations=[])
    return search


@pytest.mark.parametrize("verified", [False, True])
def test_multiple_citations_require_every_url_and_keep_text_order(wire, verified):
    output = wire[1]["output"]
    search, message = output
    if verified:
        search["action"]["sources"].append(dict(type="url", url=OTHER))
    part = message["content"][0]
    text = f"Soleado, 24 °C. ([another.example.org]({OTHER})) ([Fuente]({URL}))"
    part.update(
        text=text,
        annotations=[
            dict(
                type="url_citation",
                url=url,
                start_index=text.index(url),
                end_index=text.index(url) + len(url),
            )
            for url in (URL, OTHER)
        ],
    )
    result = remote._answer(CARD, output, True)
    if not verified:
        assert isinstance(result, remote._Failure) and result.reason == "sources_rejected"
        return
    assert not isinstance(result, remote._Failure)
    assert result.body == "Soleado, 24 °C."
    assert not result.url and not result.source_spans
    assert result.consulted_urls == (OTHER, URL)
    assert result.origin == "OpenAI · Web · " + CARD.origin
    assert result.multiple_citations


@pytest.mark.parametrize("count,completed", [(2, True), (4, True), (2, False), (5, True)])
def test_combines_only_completed_searches(wire, count, completed):
    first = _uncited(wire, "Hay una versión nueva.")
    output = wire[1]["output"]
    first["action"]["type"] = "open_page"
    output[1:1] = [
        dict(
            type="web_search_call",
            status="completed" if completed else "failed",
            action=dict(type="search", sources=[dict(type="url", url=OTHER)]),
        )
    ] * (count - 1)
    result = remote._answer(replace(CARD, category="search", query="versión actual"), output, True)
    if not completed or count > 4:
        assert isinstance(result, remote._Failure) and result.reason == "search_incomplete"
    else:
        assert not isinstance(result, remote._Failure)
        assert result.consulted_urls == (URL, OTHER)


@pytest.mark.parametrize(
    "category,query",
    [
        ("concepts", "café"),
        ("search", "restaurantes Montevideo"),
        ("places", "hotel en Rosario"),
        ("search", "Última versión de Python"),
        ("search", "¿Puedo usar Python en Windows?"),
        ("search", "Cantidad de empleados de la empresa"),
        ("places", "¿Dónde puedo tomar café en Montevideo?"),
        ("search", "¿Qué ómnibus puedo tomar para ir al centro?"),
        ("search", "¿Puedo tomar fotos en el museo?"),
    ],
)
def test_non_sensitive_search_can_list_consulted_pages(wire, category, query):
    _uncited(wire, "Respuesta de prueba.")
    result = remote.lookup(replace(CARD, category=category, query=query), PREFS)
    assert result and result.consulted_urls == (URL,)
    assert "Sin cita directa" in result.origin


@pytest.mark.parametrize(
    "query,body",
    [
        ("¿Cómo puedo combinar dos listas en Python?", "Usá el operador +."),
        ("¿Cómo puedo consumir una API en Python?", "Usá un cliente HTTP."),
        ("Listas en Python", "Podés combinar listas con el operador +."),
    ],
)
def test_technical_advice_accepts_consulted_documentation(wire, query, body):
    docs = "https://docs.python.org/3/"
    search = _uncited(wire, body)
    search["action"]["sources"] = [dict(type="url", url=docs)]
    result = remote.lookup(replace(CARD, category="search", query=query), PREFS)
    assert result and result.body == body and result.consulted_urls == (docs,)
    assert not result.url and "Sin cita directa" in result.origin


def test_cited_text_keeps_only_its_own_link_even_with_other_pages(wire):
    _, reply = wire
    search, message = reply["output"]
    search["action"]["sources"].insert(0, {"type": "url", "url": OTHER})
    part = message["content"][0]
    part["text"] = "Soleado, 24 °C."
    part["annotations"][0].update(start_index=0, end_index=7)
    result = remote.lookup(CARD, PREFS)
    assert result and result.url == URL and result.source_spans == ((0, 7),)
    assert result.consulted_urls == ()


def test_uncited_weather_keeps_current_conditions_and_only_valid_pages_in_search_order(wire):
    search = _uncited(wire, WIDGET)
    search["action"]["sources"] = [
        {"type": "api", "name": "oai-weather"},
        {"type": "url", "url": OTHER},
        {"type": "url", "url": "http://unsafe.example.com"},
        {"type": "url", "url": "https://localhost"},
        {"type": "url", "url": URL},
        {"type": "url", "url": OTHER},
    ]
    result = remote.lookup(CARD, PREFS)
    assert result and result.body == "Mayormente nublado, 28°C."
    assert result.consulted_urls == (OTHER, URL)
    assert result.url == "" and result.source_spans == ()
    assert len(wire[0]) == 1


@pytest.mark.parametrize(
    "query",
    [
        PLACES.query,
        "restaurantes Montevideo Uruguay",
        "cafeterías abiertas esta noche Rosario",
        "un café en Montevideo",
    ],
)
def test_simple_food_recommendations_can_show_consulted_pages_without_inline_links(wire, query):
    text = "Probá La Plaza, frente al parque."
    search = _uncited(wire, text)
    search["action"]["sources"] = [{"type": "url", "url": OTHER}]
    result = remote.lookup(replace(PLACES, query=query), PREFS)
    assert result and result.body == text and result.consulted_urls == (OTHER,)
    assert result.url == "" and result.source_spans == ()


@pytest.mark.parametrize(
    ("category", "query"),
    [
        ("concepts", "asesoramiento legal"),
        ("search", "precio del dólar"),
        ("search", "tratamiento médico"),
        ("search", "consejo financiero"),
        ("exchange", "cotización dolar en uruguay"),
        ("places", "farmacia de turno Rosario"),
        ("places", "hospital cerca del bar Rosario"),
        ("places", "restaurantes cerca de la farmacia Rosario"),
        ("places", "restaurantes sin gluten Rosario"),
        ("places", "restaurantes sin TACC"),
        ("places", "bares con asesoramiento legal"),
        ("places", "cafés para inversores en acciones"),
    ],
)
def test_other_lookups_require_a_citation_even_with_valid_pages(wire, category, query):
    _uncited(wire, "Respuesta de prueba.")
    assert remote.lookup(replace(CARD, category=category, query=query), PREFS) is None
    assert len(wire[0]) == 1


@pytest.mark.parametrize("action", ["open_page", None])
def test_uncited_sources_must_come_from_a_search(wire, action):
    search = _uncited(wire, "Soleado, 25 °C.")
    search["action"]["type"] = action
    assert remote.lookup(CARD, PREFS) is None


@pytest.mark.parametrize("text", ["Seguro para diabéticos.", "Sin contaminación cruzada."])
def test_no_uncited_health_claims_on_an_ordinary_request(wire, text):
    _uncited(wire, text)
    assert remote.lookup(PLACES, PREFS) is None


def test_markdown_source_label_does_not_count_as_a_direct_citation(wire):
    _uncited(wire, f"Soleado, 24 °C. ([Fuente]({URL}))")
    result = remote.lookup(CARD, PREFS)
    assert result and result.body == "Soleado, 24 °C."
    assert result.consulted_urls == (URL,) and not result.url and not result.source_spans


@pytest.mark.parametrize("card", [CARD, PLACES], ids=["weather", "places"])
@pytest.mark.parametrize("failure", ["empty", "unsafe", "feed", "incomplete", "fake-link"])
def test_consulted_pages_require_completed_search_and_safe_evidence(wire, card, failure):
    search = _uncited(wire, "Respuesta de prueba.")
    if failure == "empty":
        search["action"]["sources"] = []
    elif failure == "unsafe":
        search["action"]["sources"] = [{"type": "url", "url": "http://unsafe.example.com"}]
    elif failure == "feed":
        search["action"]["sources"] = [{"type": "api", "name": "oai-weather"}]
    elif failure == "incomplete":
        search["status"] = "failed"
    else:
        _uncited(wire, f"Respuesta de prueba [aquí]({OTHER}).")
    assert remote.lookup(card, PREFS) is None


@pytest.mark.parametrize("card", [CARD, PLACES], ids=["weather", "places"])
def test_an_invalid_citation_never_falls_back_to_consulted_pages(wire, card):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = "Respuesta de prueba."
    part["annotations"][0].update(start_index=0, end_index=9, url=OTHER)
    assert remote.lookup(card, PREFS) is None
