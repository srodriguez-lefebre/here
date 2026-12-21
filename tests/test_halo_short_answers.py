"""Synthetic public questions and Responses output, with no provider client."""

import pytest
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Card, Preferences

CITY = "Montevideo Uruguay"
PREFS = Preferences(enabled=True, web=True, city=CITY)
RAIN = Card("weather", "Clima", "", query=f"clima {CITY} lluvia hoy")
WATER = Card("concepts", "Concepto", "", query="composición del agua")
URL = "https://public.example.org/report"


def _answer(card, body, *, cited=False):
    annotations = []
    if cited:
        marker = f"[Fuente]({URL})"
        body += " " + marker
        annotations.append(
            {
                "type": "url_citation",
                "url": URL,
                "start_index": len(body) - len(marker),
                "end_index": len(body),
            }
        )
    search = {
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "sources": [{"type": "url", "url": URL}]},
    }
    message = {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": body, "annotations": annotations}],
    }
    return remote._answer(card, [search, message], web=True)


def test_indirect_rain_question_keeps_today_and_city_without_sending_the_phrase():
    (card,) = Engine().process("No sé si va a llover hoy", PREFS)
    assert card.category == "weather"
    query = card.query.casefold()
    assert "lluvia hoy" in query and CITY.casefold() in query
    assert set(query.split()) <= {"clima", "lluvia", "hoy", "montevideo", "uruguay"}


def test_cloud_cover_alone_does_not_answer_whether_it_will_rain_today():
    result = _answer(RAIN, "Mayormente nublado, 26°C.")
    assert isinstance(result, remote._Failure)


@pytest.mark.parametrize(
    "irrelevant",
    [
        "Se esperan lluvias mañana.",
        "## Clima para Montevideo\nCondiciones actuales: Nublado, 26°C\n* lunes: Lluvia.",
        "Hoy el cielo estará cubierto. Para mañana se esperan chubascos.",
    ],
)
def test_no_rain_outlook_from_another_day_or_table(irrelevant):
    assert isinstance(_answer(RAIN, irrelevant), remote._Failure)


def test_rain_keeps_a_change_later_in_the_day():
    text = "Sin lluvia esta mañana. Lluvia probable esta tarde."
    result = _answer(RAIN, text)
    assert isinstance(result, Card) and result.body == text


def test_rain_does_not_mistake_the_morning_for_tomorrow():
    (card,) = Engine().process("¿Va a llover esta mañana?", PREFS)
    assert card.query.endswith("lluvia esta mañana")
    assert isinstance(_answer(card, "Lluvia esta mañana."), Card)


def test_rain_query_keeps_requested_day_and_drops_today():
    (card,) = Engine().process("¿Va a llover mañana?", PREFS)
    assert card.query.endswith("lluvia mañana")
    result = _answer(card, "Hoy no llueve. Mañana se espera lluvia.")
    assert isinstance(result, Card) and result.body == "Mañana se espera lluvia."


@pytest.mark.parametrize(
    ("phrase", "period", "wrong"),
    [
        ("por la mañana", "esta mañana", "Mañana podría llover."),
        ("de mañana", "esta mañana", "Lluvia esta noche."),
        ("pasado mañana", "pasado mañana", "Se prevén lluvias mañana."),
        ("esta noche", "esta noche", "Lluvia por la mañana."),
        ("mañana", "mañana", "Lluvias pasado mañana."),
    ],
)
def test_rain_period_is_consistent_on_both_sides(phrase, period, wrong):
    (card,) = Engine().process(f"¿Va a llover {phrase}?", PREFS)
    assert card.query == f"clima {CITY} lluvia {period}"
    assert isinstance(_answer(card, wrong), remote._Failure)
    assert isinstance(_answer(card, f"Probable lluvia {phrase}."), Card)


def test_multiline_items_without_bullets_survive_compaction():
    items = "\n".join(f"Elemento {n} del listado de materiales." for n in range(5))
    result = _answer(WATER, items, cited=True)
    assert isinstance(result, Card) and result.body == items


@pytest.mark.parametrize("outlook", ["Lluvia probable esta tarde.", "Hoy no se esperan lluvias."])
def test_consulted_pages_keep_the_rain_outlook_even_in_the_second_sentence(outlook):
    paragraph = (
        f"Mayormente nublado, 26°C. {outlook} "
        "El viento irá cambiando de dirección durante las próximas horas y la humedad "
        "relativa se mantendrá elevada hasta el final del día."
    )
    result = _answer(RAIN, paragraph)
    assert isinstance(result, Card)
    assert outlook in result.body and len(result.body) <= 140 and len(result.body.split()) <= 30
    assert len(result.body.splitlines()) == 1
    assert result.consulted_urls == (URL,) and not result.url and not result.source_spans


def test_concept_within_limit_keeps_paragraph_and_trailing_source():
    answer = "El agua es H₂O, dos átomos de hidrógeno y uno de oxígeno."
    paragraph = (
        f"{answer} En condiciones normales es un líquido transparente e inodoro. "
        "Su estructura molecular y la distribución de sus cargas explican muchas de sus "
        "propiedades físicas, como la tensión superficial y la capacidad de disolver sales."
    )
    result = _answer(WATER, paragraph, cited=True)
    assert isinstance(result, Card) and result.body == paragraph
    assert result.url == URL and not result.source_spans and not result.consulted_urls


def test_numbered_concept_list_keeps_every_item_and_source():
    items = (
        "1. La molécula de agua contiene dos átomos de hidrógeno.\n"
        "2. También contiene un átomo de oxígeno.\n"
        "3. Los átomos se unen mediante enlaces covalentes.\n"
        "4. La molécula tiene una geometría angular.\n"
        "5. La distribución de las cargas le da polaridad."
    )
    result = _answer(WATER, items, cited=True)
    assert isinstance(result, Card) and result.body == items
    assert result.url == URL and not result.source_spans
