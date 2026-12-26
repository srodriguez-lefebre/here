"""Synthetic Responses transport, including malformed and ungrounded replies."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event

import httpx
import pytest
from here import logging_setup
from here.config import paths
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_types import Card, Preferences
from here.ui import assistant_halo
from test_assistant_flow import assistant as assistant
from test_halo_log_fields import product_log as product_log

URL = "https://weather.example.com/today"
CARD = Card("weather", "Tiempo", "PRIVATE", quote="PRIVATE", query="clima Rosario")
PREFS = Preferences(enabled=True, web=True, city="Rosario")
WIDGET = (
    "## Clima para Rosario, Argentina:\n"
    "Condiciones actuales: Mayormente nublado, 82°F (28°C)\n"
    "Pronóstico meteorológico para el día:\n"
    "* lunes: Mínima: 69°F (20°C). Máxima: 86°F (30°C). Descripción: Lluvia.\n"
    "* martes: Mínima: 59°F (15°C). Máxima: 68°F (20°C). Descripción: Tormentas."
)


@pytest.fixture
def wire(monkeypatch):
    # Montevideo is still on Dec 20 when the provider's UTC day is Dec 21.
    now = datetime(2026, 12, 20, 22, 50, tzinfo=timezone(timedelta(hours=-3)))
    monkeypatch.setattr(remote, "_now", lambda: now)
    calls = []
    reply = {
        "status": "completed",
        "output": [
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "sources": [{"type": "url", "url": URL}]},
            },
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Soleado. [Fuente](" + URL + ")",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": URL,
                                "start_index": 9,
                                "end_index": 19 + len(URL),
                            }
                        ],
                    }
                ],
            },
        ],
    }

    def handle(request):
        calls.append(request)
        if len(calls) == 2 and "summary" in reply:
            summary = reply["summary"]
            if summary is None:
                raise httpx.ReadTimeout("synthetic")
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "output_text", "text": summary, "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 23, "output_tokens": 7},
                },
            )
        if not reply:
            raise httpx.ReadTimeout("synthetic")
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(remote, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(
        remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )
    return calls, reply


def test_no_implicit_consent_or_sensitive_query(wire, monkeypatch):
    monkeypatch.setattr(remote, "require_provider_key", lambda: pytest.fail("read settings"))
    for prefs in [
        replace(PREFS, enabled=False),
        replace(PREFS, city=""),
        replace(PREFS, categories=()),
        replace(PREFS, web=False, ai=True),
    ]:
        assert remote.lookup(CARD, prefs) is None
    for query in ["", "clima a@b.org", "token: secret", "https://internal", "a" * 221, "sk-test"]:
        assert remote.lookup(replace(CARD, query=query), PREFS) is None
    assert remote.lookup(replace(CARD, category="questions"), PREFS) is None
    assert not wire[0]


@pytest.mark.parametrize(
    "credential",
    [
        "PIN",
        "CVV",
        "CVC",
        "OTP",
        "2FA",
        "passcode",
        "CBU",
        "IBAN",
        "contrasena",
        "código de seguridad",
        "codigo de verificacion",
        "código de acceso",
    ],
)
def test_block_short_credentials_before_http(wire, credential):
    text = f"Mi {credential} es 1234, quién es el presidente de Uruguay?"
    search = replace(CARD, category="search")
    for card in (replace(search, query=text), replace(search, goal=text)):
        assert remote.lookup(card, PREFS) is None
    assert not wire[0]
    assert not remote._SENSITIVE.search("opinar sobre pintura")


@pytest.mark.parametrize("category", ["search", "concepts", "questions"])
@pytest.mark.parametrize("body", ["dato " * 65 + "fin.", "a" * 420 + "."])
def test_oversized_single_sentence_is_rejected(wire, category, body):
    output = wire[1]["output"]
    part = output[1]["content"][0]
    part.update(text=body, annotations=[])
    web = category != "questions"
    result = remote._answer(replace(CARD, category=category), output if web else output[1:], web)
    assert isinstance(result, remote._Failure) and result.reason == "answer_too_long"


def test_answer_with_42_words_and_250_characters_fits(wire):
    body = "texto " * 41 + "fin."
    assert len(body) == 250 and len(body.split()) == 42
    wire[1]["output"][1]["content"][0].update(text=body, annotations=[])
    result = remote.lookup(replace(CARD, category="search"), PREFS)
    assert result and result.body == body


@pytest.mark.parametrize("discarded", [False, True])
def test_compact_paragraphs_never_transfer_discarded_citation(wire, discarded):
    first = "La capital es Montevideo."
    body = first + "\n\n" + "Otro dato " * 32 + "final."
    part = wire[1]["output"][1]["content"][0]
    part["text"] = body
    word = "Otro" if discarded else "Montevideo"
    start = body.index(word)
    part["annotations"][0].update(start_index=start, end_index=start + len(word))
    result = remote.lookup(replace(CARD, category="search"), PREFS)
    if discarded:
        assert result is None
    else:
        assert result and result.body == first and result.url == URL
        assert result.source_spans == ((start, start + len(word)),)


def test_discarded_paragraph_cannot_supply_a_hidden_citation(wire):
    part = wire[1]["output"][1]["content"][0]
    prefix = "La capital es Montevideo.\n" + "Otro dato " * 41
    part["text"] = prefix + f"([weather.example.com]({URL}))"
    part["annotations"][0].update(start_index=len(prefix), end_index=len(part["text"]))
    assert remote.lookup(replace(CARD, category="search"), PREFS) is None


@pytest.mark.parametrize("category", ["search", "concepts", "questions"])
@pytest.mark.parametrize(
    "body",
    [
        "El dólar " + "vale " * 63 + "algo.",
        "El dólar " + "a" * 411 + ".",
        "- El dólar varía. " + "Dato " * 61 + "final.",
    ],
)
def test_long_sensitive_prose_is_rejected_without_trimming(wire, category, body):
    assert len(body.split()) == 66 or len(body) == 421
    output = wire[1]["output"]
    part = output[1]["content"][0]
    part["text"] = body
    start = body.index("dólar")
    part["annotations"][0].update(start_index=start, end_index=start + 5)
    web = category != "questions"
    if not web:
        part["annotations"] = []
    result = remote._answer(replace(CARD, category=category), output if web else output[1:], web)
    assert isinstance(result, remote._Failure) and result.reason == "answer_too_long"


@pytest.mark.parametrize("keep", [0, 1, 2])
@pytest.mark.parametrize("hidden", [False, True])
def test_compact_multiple_sources_only_keeps_retained_paragraph(wire, keep, hidden):
    output = wire[1]["output"]
    search, message = output
    search["action"]["sources"] = []
    part = message["content"][0]
    first = "La capital es Montevideo."
    text = first
    annotations = []
    urls = []
    for i, word in enumerate(("capital", "Montevideo")[:keep] + ("Python", "Linux")):
        if i == keep:
            text += "\nPython y Linux. " + "Otros datos " * 40
        url = f"https://docs.example.org/{word}"
        urls.append(url)
        search["action"]["sources"].append(dict(type="url", url=url))
        if hidden:
            text += f" ([docs.example.org]({url}))"
        label = url if hidden else word
        start = text.index(label)
        annotations.append(
            dict(type="url_citation", url=url, start_index=start, end_index=start + len(label))
        )
    part.update(text=text, annotations=annotations)
    result = remote._answer(replace(CARD, category="search"), output, True)
    if not keep:
        assert isinstance(result, remote._Failure) and result.reason == "answer_rejected"
        return
    assert not isinstance(result, remote._Failure) and result.body == first
    assert result.multiple_citations == (keep > 1)
    assert result.url == (urls[0] if keep == 1 else "")
    assert result.consulted_urls == (tuple(urls[:keep]) if keep > 1 else ())
    assert result.source_spans == (((3, 10),) if keep == 1 and not hidden else ())


@pytest.mark.parametrize("suffix", ["Si querés saber algo más preguntame.", "Otro dato " * 40])
def test_discarded_suffix_cannot_add_a_second_source(wire, suffix):
    search, message = wire[1]["output"]
    other = "https://another.example.org/ref"
    search["action"]["sources"].append(dict(type="url", url=other))
    first = "La capital es Montevideo."
    part = message["content"][0]
    part["text"] = f"{first} {suffix} ([Fuente]({other}))"
    part["annotations"][0].update(start_index=3, end_index=10)
    start = part["text"].index(other)
    part["annotations"].append(
        dict(type="url_citation", url=other, start_index=start, end_index=start + len(other))
    )
    result = remote.lookup(replace(CARD, category="search"), PREFS)
    assert result and result.body == first and result.url == URL
    assert result.source_spans == ((3, 10),) and not result.consulted_urls


def test_forecast_keeps_only_sources_on_the_selected_line(wire):
    search, message = wire[1]["output"]
    other = "https://another.example.org/ref"
    search["action"]["sources"].append(dict(type="url", url=other))
    forecast = "Mañana, 30 °C con sol."
    part = message["content"][0]
    part["text"] = forecast + "\nPython y Linux."
    part["annotations"][0].update(start_index=0, end_index=6)
    start = len(forecast) + 1
    part["annotations"].append(
        dict(type="url_citation", url=other, start_index=start, end_index=start + 6)
    )
    result = remote.lookup(
        replace(CARD, query="clima Rosario mañana", goal="Pronóstico para mañana"), PREFS
    )
    assert result and result.body == forecast and result.url == URL
    assert result.source_spans == ((0, 6),) and not result.consulted_urls


@pytest.fixture
def timed_wire(wire, monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_development_root", tmp_path)

    # Advance the clock only when the fake transport receives each request.
    def clock():
        return (10000.0, 10002.84, 10003.46)[len(wire[0])]

    monkeypatch.setattr(remote, "monotonic", clock)
    monkeypatch.setattr(assistant_halo, "monotonic", clock)
    monkeypatch.setattr(
        assistant_halo.semantic, "evaluate", lambda *_: pytest.fail("unexpected IA")
    )
    return wire


@pytest.mark.parametrize("compact", [False, True])
def test_dev_lookup_times_only_performed_provider_calls(timed_wire, compact):
    calls, reply = timed_wire
    card = CARD
    if compact:
        card = replace(CARD, category="concepts", query="Python", goal="Resumen")
        reply["summary"] = "Python es un lenguaje."
        part = reply["output"][1]["content"][0]
        part["text"] = "Python es un lenguaje, " + "según los datos disponibles " * 20 + "."
        part["annotations"][0].update(start_index=0, end_index=15)

    result = remote.lookup(card, PREFS)
    assert result and len(calls) == (2 if compact else 1)
    assert result.web_ms == 2840
    assert result.compact_ms == (620 if compact else None)


@pytest.mark.parametrize("category", ["suggestions", "tasks"])
@pytest.mark.parametrize("pipeline", [False, True], ids=["lookup", "halo"])
def test_dev_ai_lookup_never_counts_as_web(
    timed_wire, assistant, product_log, qtbot, category, pipeline
):
    calls, reply = timed_wire
    contextual = category == "tasks"
    prefs = Preferences(enabled=True, ai=True, web=False, meeting_context=contextual)
    assignment = "Lucía se encarga de enviar el contrato mañana."
    question = "¿Qué pendientes hay?" if contextual else "Me preocupa el costo y la calidad."
    answer = "• Enviar el contrato mañana (Lucía)." if contextual else "Compará las opciones."
    reply["output"].pop(0)
    reply["output"][0]["content"][0].update(text=answer, annotations=[])
    if not pipeline:
        card = Card(category, "IA", "", query=question, context=(assignment,) if contextual else ())
        timings: dict[str, int] = {}
        result = remote.lookup(card, prefs, timings=timings)
        assert result and result.web_ms is None and result.compact_ms is None
        assert timings == {"semantic_ms": 2840}
    else:
        assistant.prefs = prefs
        if contextual:
            assistant.feed(assignment)
            qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
        assistant.feed(question)
        qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
        snapshot = assistant.telemetry_snapshot()
        row = snapshot["timings"][-1]
        assert row["path"] == "Directo IA" and row["semantic_ms"] == 2840
        assert row["web_ms"] is row["compact_ms"] is None
        assert "IA " in row["breakdown"] and "Web" not in row["breakdown"]
        assert snapshot["avg_web_ms"] is None and snapshot["avg_direct_ai_ms"] == 2840
        events = logging_setup.recent_halo_events(product_log)
        event = next(e for e in events if e["event"] == "pipeline_timing")
        assert event["category"] == category and event["mode"] == "ai"
        assert event["semantic_ms"] == 2840 and "web_ms" not in event and "compact_ms" not in event
    assert len(calls) == 1 and not json.loads(calls[0].content).get("tools")


@pytest.mark.parametrize("summary", [None, "INSUFFICIENT"], ids=["timeout", "rejected"])
@pytest.mark.parametrize("pipeline", [False, True], ids=["lookup", "halo"])
def test_dev_failed_compaction_keeps_both_call_times(
    timed_wire, assistant, product_log, qtbot, summary, pipeline
):
    calls, reply = timed_wire
    reply["summary"] = summary
    part = reply["output"][1]["content"][0]
    part.update(text="Hoy 24 °C con " + "viento " * 220, annotations=[])
    if not pipeline:
        timings: dict[str, int] = {}
        assert remote.lookup(CARD, PREFS, timings=timings) is None
        assert timings == {"web_ms": 2840, "compact_ms": 620}
    else:
        assistant.prefs = PREFS
        assistant.feed("Qué lindo día, voy a salir.")
        qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
        assert len(calls) == 2
        (row,) = assistant.telemetry_snapshot()["timings"]
        assert row["path"] == "Error" and row["total_ms"] == 3460
        assert row["web_ms"] == 2840 and row["compact_ms"] == 620
        assert row["semantic_ms"] is row["ui_ms"] is None
        assert "Web " in row["breakdown"] and "Compact 620 ms" in row["breakdown"]
        events = logging_setup.recent_halo_events(product_log)
        (event,) = (e for e in events if e["event"] == "pipeline_timing")
        assert event["mode"] == "web" and event["category"] == "weather"
        assert event["web_ms"] == 2840 and event["compact_ms"] == 620
        assert "semantic_ms" not in event and "ui_ms" not in event
    assert len(calls) == 2


def test_dev_lookup_timeout_and_disabled_request(timed_wire):
    calls, reply = timed_wire
    reply.clear()
    timings: dict[str, int] = {}
    assert remote.lookup(CARD, Preferences(), timings=timings) is None
    assert not timings and not calls
    assert remote.lookup(CARD, PREFS, timings=timings) is None
    assert timings == {"web_ms": 2840} and len(calls) == 1


def test_minimal_search(wire):
    timings: dict[str, int] = {}
    result = remote.lookup(CARD, PREFS, timings=timings)
    assert not timings
    assert result and result.body == "Soleado." and result.url == URL
    assert not paths.is_development()
    assert result.web_ms is result.compact_ms is None
    (request,) = wire[0]
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert b"PRIVATE" not in request.content
    data = json.loads(request.content)
    assert data["input"] == CARD.query and data["store"] is False
    assert data["tools"] == [{"type": "web_search"}]
    assert data["max_tool_calls"] == 1


def test_weather_requests_a_citable_public_forecast_page_with_one_search(wire):
    calls, _ = wire
    assert remote.lookup(CARD, PREFS)
    assert remote.lookup(replace(CARD, category="concepts", query="eclipse"), PREFS)
    weather, other = (json.loads(request.content) for request in calls)
    assert weather["max_tool_calls"] == 1 and other["max_tool_calls"] == 2
    assert weather["include"] == ["web_search_call.action.sources"]
    assert other["tools"] == [{"type": "web_search"}]
    assert weather["tools"] == other["tools"]
    assert "site:" in weather["instructions"]
    prompt = weather["instructions"].casefold()
    assert all(word in prompt for word in ("public", "forecast", "page", "https", "cit"))
    assert "feed" in prompt or "widget" in prompt
    assert "forecast" not in other["instructions"].casefold()


@pytest.mark.parametrize("category", ["weather", "search", "places", "concepts", "exchange"])
@pytest.mark.parametrize("goal", ["", "Verificar el dato actual"])
def test_web_uses_today_and_limits_tool_calls(wire, category, goal):
    remote.lookup(replace(CARD, category=category, goal=goal), PREFS)
    data = json.loads(wire[0][0].content)
    assert data["instructions"].startswith("Today is 2026-12-20. ")
    assert data["max_tool_calls"] == (1 if category == "weather" else 2)
    if goal:
        assert "28 words" in data["instructions"]


@pytest.mark.parametrize("multipart", [True, False])
def test_repeated_web_line_preserves_second_citation_and_following_offsets(wire, multipart):
    parts = wire[1]["output"][1]["content"]
    line = "El presidente asumió en enero."
    repeat = line.replace("asumió", "  asumió")
    tail = "Otra línea."
    parts[0].update(text=line, annotations=[])
    if multipart:
        parts.append(dict(type="output_text", text="", annotations=[]))
    part = parts[-1]
    text = ("" if multipart else line + "\n") + repeat + "\n" + tail
    part.update(
        text=text,
        annotations=[
            dict(
                type="url_citation",
                url=URL,
                start_index=text.rindex(word),
                end_index=text.rindex(word) + len(word),
            )
            for word in ("enero", "Otra")
        ],
    )
    result = remote.lookup(replace(CARD, category="search", query="presidente"), PREFS)
    assert result and result.body == line + "\n" + tail and result.url == URL
    assert [result.body[a:b] for a, b in result.source_spans] == ["enero", "Otra"]


def test_two_sentence_web_answer_keeps_qualification(wire):
    text = (
        "La primera versión estable llegó en enero con soporte para equipos pequeños. "
        "La segunda incorporó herramientas de colaboración que permiten editar documentos "
        "desde distintos dispositivos al mismo tiempo y compartirlos."
    )
    assert len(text.split()) == 30
    part = wire[1]["output"][1]["content"][0]
    part["text"] = text
    part["annotations"][0].update(start_index=0, end_index=len(text))
    result = remote.lookup(replace(CARD, category="search", query="versiones"), PREFS)
    assert result and result.body == text and result.source_spans == ((0, len(text)),)


@pytest.mark.parametrize("multipart", [False, True], ids=["single", "multipart"])
def test_weather_prefers_cited_summary_after_widget_and_rebases_link(wire, multipart):
    calls, reply = wire
    parts = reply["output"][1]["content"]
    part = parts[0]
    if multipart:
        parts.insert(0, {"type": "output_text", "text": WIDGET, "annotations": []})
    summary = "Rosario, 28 °C. Posible lluvia esta tarde."
    part["text"] = summary if multipart else f"{WIDGET}\n\n{summary}"
    start = part["text"].index("lluvia")
    part["annotations"][0].update(start_index=start, end_index=start + len("lluvia"))
    result = remote.lookup(CARD, PREFS)
    assert len(calls) == 1
    assert result and result.url == URL and result.body == summary
    offset = summary.index("lluvia")
    assert result.source_spans == ((offset, offset + len("lluvia")),)


def test_weather_widget_without_summary_keeps_only_current_condition_and_celsius(wire):
    calls, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = WIDGET
    start = WIDGET.index("Mayormente")
    part["annotations"][0].update(start_index=start, end_index=WIDGET.index("28°C") + 3)
    result = remote.lookup(CARD, PREFS)
    assert len(calls) == 1
    assert result and result.url == URL
    assert "mayormente nublado" in result.body.casefold()
    assert "28°C" in result.body.replace(" ", "")
    assert len(result.body) <= 280 and len(result.body.split()) <= 45
    assert len(result.body.splitlines()) == 1
    assert not any(
        detail in result.body.casefold()
        for detail in ("°f", "##", "*", "lunes", "lluvia", "tormentas", "20°", "30°")
    )
    assert all(0 <= a < b <= len(result.body) for a, b in result.source_spans)


@pytest.mark.parametrize("category", ["weather", "search"])
def test_cited_daily_rows_are_not_a_weather_summary(wire, category):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = (
        "## Clima para Rosario:\nCondiciones actuales: Soleado, 22°C\n"
        "- lunes: 24°C\n- martes: lluvia, 16°C"
    )
    part["annotations"][0].update(start_index=0, end_index=len(part["text"]))
    result = remote.lookup(replace(CARD, category=category), PREFS)
    assert result and result.body == "Soleado, 22°C." and result.url == URL


def test_weather_does_not_flatten_a_short_daily_table(wire):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = "• lunes: 24°C\n• martes: lluvia, 16°C"
    part["annotations"][0].update(start_index=0, end_index=len(part["text"]))
    assert remote.lookup(CARD, PREFS) is None


def test_single_dated_forecast_is_not_a_daily_table(wire):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = "Domingo 20 de diciembre: 28 °C, sin lluvia."
    part["annotations"][0].update(start_index=0, end_index=len(part["text"]))
    result = remote.lookup(CARD, PREFS)
    assert result and result.body == part["text"]


@pytest.mark.parametrize(
    "text",
    [
        "## Clima para Rosario:\n* Mañana: Mínima: 15°C. Máxima: 30°C.",
        "## Clima para Rosario:\nCondiciones actuales: Nublado, 82°F\n* Mañana: 23°C.",
    ],
)
def test_weather_does_not_infer_current_celsius_from_forecast(wire, text):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = text
    part["annotations"][0].update(start_index=0, end_index=len(text))
    assert remote.lookup(CARD, PREFS) is None


@pytest.mark.parametrize(
    "text",
    ["Hoy 21 °C. " + "Nubosidad variable. " * 16, "Hoy 21 °C. " + "Sol " * 49],
    ids=["characters", "words"],
)
def test_weather_bounds_apply_even_without_widget_markup(wire, text):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = text
    part["annotations"][0].update(start_index=0, end_index=3)
    result = remote.lookup(CARD, PREFS)
    if result:
        assert len(result.body) <= 280 and len(result.body.split()) <= 45
        assert len(result.body.splitlines()) == 1 and result.url == URL


@pytest.mark.parametrize(
    ("cited", "label"),
    [("Rosario", "Rosario"), (f"[Servicio Meteorológico]({URL})", "Servicio Meteorológico")],
)
def test_citation_matches_visible_label_after_normalizing_whitespace(wire, cited, label):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    prefix = "  Pronóstico   de  "
    part["text"] = prefix + cited + "   para hoy."
    part["annotations"][0].update(start_index=len(prefix), end_index=len(prefix) + len(cited))
    result = remote.lookup(CARD, PREFS)
    assert result and result.url == URL
    assert result.body == f"Pronóstico de {label} para hoy."
    start = result.body.index(label)
    assert result.source_spans == ((start, start + len(label)),)


def test_domain_marker_does_not_break_an_otherwise_valid_answer(wire):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = f"Soleado. ([www.weather.example.com]({URL}))"
    part["annotations"][0].update(start_index=10, end_index=len(part["text"]) - 1)
    result = remote.lookup(CARD, PREFS)
    assert result and result.url == URL and result.body == "Soleado."
    assert not result.source_spans


def test_multipart_message_offsets_citation_from_second_part(wire):
    _, reply = wire
    parts = reply["output"][1]["content"]
    parts.insert(0, {"type": "output_text", "text": "Clima de hoy", "annotations": []})
    parts[1]["text"] = "Se espera lluvia de tarde."
    start = parts[1]["text"].index("lluvia")
    parts[1]["annotations"][0].update(start_index=start, end_index=start + len("lluvia"))
    result = remote.lookup(replace(CARD, category="search"), PREFS)
    assert result and result.body == "Clima de hoy\nSe espera lluvia de tarde."
    assert result.url == URL
    offset = result.body.index("lluvia")
    assert result.source_spans == ((offset, offset + len("lluvia")),)


@pytest.mark.parametrize("invalid", ["past-part", "different-source", "unverified"])
def test_multipart_message_checks_each_part_before_combining(wire, invalid):
    _, reply = wire
    search, message = reply["output"]
    other = "https://other.example.com/forecast"
    citation = dict(message["content"][0]["annotations"][0], start_index=0, end_index=5)
    if invalid == "past-part":
        citation["end_index"] = 7  # Within the combined text, beyond the first part.
    else:
        citation["url"] = other
        if invalid == "different-source":
            search["action"]["sources"].append({"type": "url", "url": other})
    message["content"].insert(
        0, {"type": "output_text", "text": "Clima", "annotations": [citation]}
    )
    result = remote.lookup(CARD, PREFS)
    if invalid == "different-source":
        assert result and result.consulted_urls == (other, URL)
    else:
        assert result is None


def test_punctuation_after_a_generic_citation_is_not_a_click_target(wire):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = f"Soleado[Fuente]({URL})."
    part["annotations"][0].update(start_index=7, end_index=len(part["text"]))
    result = remote.lookup(CARD, PREFS)
    assert result and result.url == URL and result.body == "Soleado."
    assert result.source_spans == ()


def test_context_no_web(wire):
    calls, reply = wire
    reply["output"].pop(0)
    reply["output"][0]["content"] = [
        {"type": "output_text", "text": "Revisá el plazo.", "annotations": []}
    ]
    result = remote.lookup(
        replace(CARD, category="questions", query="¿Qué falta?"), replace(PREFS, web=False, ai=True)
    )
    assert result and not result.url and result.body == "Revisá el plazo."
    assert not json.loads(calls[0].content).get("tools")


@pytest.mark.parametrize(
    "ending",
    [
        "Si querés saber algo más preguntame.",
        "¿Querés que te pase la ruta?",
        "Si necesitas más información, avísame.",
    ],
)
def test_short_answer_drops_conversational_ending_but_keeps_qualification(wire, ending):
    calls, reply = wire
    part = reply["output"][1]["content"][0]
    fact = "Unos 42 km por carretera. El desvío puede sumar 5 km."
    part["text"] = f"{fact} {ending}"
    part["annotations"][0].update(start_index=5, end_index=len(part["text"]))
    result = remote.lookup(replace(CARD, category="search", query="distancia"), PREFS)
    assert result and result.body == fact and result.source_spans == ((5, len(fact)),)
    assert result.url == URL and len(calls) == 1


def test_omitted_offer_still_requires_valid_citations(wire):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    part["text"] = "Unos 42 km. Si querés saber algo más, preguntame."
    part["annotations"][0].update(
        start_index=12, end_index=len(part["text"]), url="https://unverified.example.com/"
    )
    assert remote.lookup(CARD, PREFS) is None


@pytest.mark.parametrize(
    "last", ["Necesitás que te firmen el permiso.", "¿Querés que te envíen la copia?"]
)
def test_numbered_requirement_is_not_a_closing_offer(wire, last):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    text = f"1. Llevá la cédula.\n2. {last}"
    part["text"] = text
    span = (text.index(last), len(text))
    part["annotations"][0].update(start_index=span[0], end_index=span[1])
    result = remote.lookup(replace(CARD, category="search"), PREFS)
    assert result and result.body == text and result.source_spans == (span,)


@pytest.mark.parametrize("web", [False, True], ids=["context", "web"])
@pytest.mark.parametrize("multipart", [False, True], ids=["single", "multipart"])
def test_answer_drops_final_offer_preserving_list_conditions_and_citation(wire, web, multipart):
    calls, reply = wire
    parts = reply["output"][1]["content"]
    part = parts[0]
    heading = "Dos alternativas."
    text = "1. Usá la ruta corta.\n2. Si llueve, tomá el desvío."
    offer = (
        "Si quieres la distancia exacta o en línea recta, por favor confirma."
        if web
        else "Si querés saber algo más, preguntame."
    )
    if multipart:
        parts.insert(0, {"type": "output_text", "text": heading, "annotations": []})
        part["text"] = text
        parts.append({"type": "output_text", "text": offer, "annotations": []})
    else:
        part["text"] = f"{heading}\n{text} {offer}"
    if web:
        label = "ruta corta"
        start = part["text"].index(label)
        part["annotations"][0].update(start_index=start, end_index=start + len(label))
        result = remote.lookup(
            replace(CARD, category="search", query="distancia entre ciudades"), PREFS
        )
    else:
        reply["output"].pop(0)
        part["annotations"] = []
        result = remote.lookup(
            replace(CARD, category="questions", query="¿Qué opciones hay?"),
            replace(PREFS, web=False, ai=True),
        )
    assert len(calls) == 1
    assert result and result.body == heading + "\n" + text
    if web:
        offset = result.body.index(label)
        assert result.url == URL and result.source_spans == ((offset, offset + len(label)),)
    else:
        assert not result.url and not result.source_spans


@pytest.mark.parametrize("web", [False, True], ids=["context", "web"])
def test_multiline_checklist_keeps_items_and_second_line_citation(wire, web):
    _, reply = wire
    part = reply["output"][1]["content"][0]
    prefix = "  1.   Elegí la fecha.  \r\n  \t\r\n  2. Revisá el   "
    label = "pronóstico local"
    cited = f"[{label}]({URL})" if web else label
    part["text"] = prefix + cited + ".  \n\n  3.\tConfirmá la salida.  \r\n"
    if web:
        part["annotations"][0].update(start_index=len(prefix), end_index=len(prefix) + len(cited))
        result = remote.lookup(replace(CARD, category="search"), PREFS)
    else:
        reply["output"].pop(0)
        part["annotations"] = []
        result = remote.lookup(
            replace(CARD, category="questions", query="¿Qué falta para salir?"),
            replace(PREFS, web=False, ai=True),
        )
    expected = "1. Elegí la fecha.\n2. Revisá el pronóstico local.\n3. Confirmá la salida."
    assert result and result.body == expected
    start = expected.index(label)
    assert result.source_spans == (((start, start + len(label)),) if web else ())
    assert result.url == (URL if web else "")


def test_missing_source_and_timeout(wire):
    calls, reply = wire
    reply["output"][0]["action"]["sources"] = []
    assert remote.lookup(CARD, PREFS) is None
    reply["output"][1]["content"][0]["annotations"] = []
    assert remote.lookup(CARD, PREFS) is None
    reply.clear()
    assert remote.lookup(CARD, PREFS) is None
    assert len(calls) == 3


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "http://public.org",
        "https://localhost",
        "https://127.0.0.1",
        "https://[::1]",
        "https://name:pwd@site.org",
        "https://test.local",
        "https://site.org:8099",
        "https://site.org\\@example.org",
        "https://site.org\n",
        "https://2130706433",
        "https://0x7f.0x01",
    ],
)
def test_unsafe_urls(url):
    assert not remote.valid_url(url)


def test_stop_before_dispatch(wire):
    from threading import Event

    cancelled = Event()
    cancelled.set()
    assert remote.lookup(CARD, PREFS, cancelled) is None
    assert not wire[0]


def test_web_to_halo_and_suppress(wire, qtbot, tmp_path):
    from here.ui.assistant_halo import HaloAssistant
    from PySide6.QtWidgets import QWidget

    host, overlay = QWidget(), QWidget()
    qtbot.addWidget(host)
    qtbot.addWidget(overlay)
    a = HaloAssistant(host, overlay, tmp_path)
    try:
        a.set_project("demo")
        a.prefs = PREFS
        a.begin()
        a.feed("Qué lindo día, voy a salir.")
        qtbot.waitUntil(lambda: bool(a.current))
        assert a.current is not None
        assert a.current.body == "Soleado." and a.current.url == URL
        a._action("skip")
        a.end()
        a.begin()
        a.feed("Qué lindo día, voy a salir.")
        qtbot.waitUntil(lambda: not a.work and not a.pending)
        assert not a.current and len(wire[0]) == 1
    finally:
        a.shutdown()


GOAL = "Decidir si conviene llevar gorro hoy en Rosario"
ADVICE = "Sí, llevá gorro: sol fuerte y UV alto esta tarde, sin lluvia."


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ("Hoy a las 17, usá gorro por el UV alto.", True),
        ("A las 17:30, usá gorro por el UV alto.", True),
        ("Hoy a las 22, refresca.", False),
        ("Hoy a las 22, usá gorro por el UV alto.", False),
        ("Mañana a las 17, usá gorro.", False),
    ],
)
def test_goal_afternoon_clock_consulted_pages(wire, text, valid):
    wire[1]["output"][1]["content"][0].update(text=text, annotations=[])
    result = remote.lookup(
        replace(CARD, query="clima Rosario pronóstico esta tarde", goal="Llevar gorro esta tarde"),
        PREFS,
    )
    if valid:
        assert result and result.body == text and result.consulted_urls == (URL,)
    else:
        assert result is None


@pytest.mark.parametrize(
    ("clock", "parts"),
    [
        ("a las 17", ["tarde"]),
        ("a las 17:30", ["tarde"]),
        ("17 h", ["tarde"]),
        ("17 hs", ["tarde"]),
        ("17:00", ["tarde"]),
        ("5 pm", ["tarde"]),
        ("10 am", ["mañana"]),
        ("12 AM", ["noche"]),
        ("00:00", ["noche"]),
        ("04:30", ["noche"]),
        ("05:00", ["mañana"]),
        ("12 pm", ["mañana", "tarde"]),
        ("19:00", ["tarde", "noche"]),
        ("23 h", ["noche"]),
    ],
)
def test_clock_daypart_boundaries(clock, parts):
    for part in ("mañana", "tarde", "noche"):
        for day in ("", "Hoy "):
            assert remote._rain_period_matches(f"{day}{clock}, lluvia.", f"esta {part}") == (
                part in parts
            )


@pytest.mark.parametrize(
    "text",
    [
        "Hoy llueve.",
        "Ayer a las 17.",
        "Mañana a las 17.",
        "Esta mañana a las 17.",
        "Esta tarde a las 22.",
        "A las 17 y a las 22.",
        "A las 17 y 22.",
        "Entre las 21 y las 23.",
    ],
)
def test_clock_cannot_override_contradictions(text):
    assert not remote._rain_period_matches(text, "esta tarde")


@pytest.mark.parametrize("cited", [False, True])
@pytest.mark.parametrize("tail", ["\n- Martes 23 C", "\n- Martes 23 C\nGracias por consultar."])
def test_weather_goal_keeps_recommendation_before_daily_table(wire, cited, tail):
    advice = "A las 17, usá gorro por el UV alto."
    part = wire[1]["output"][1]["content"][0]
    part["text"] = "## Clima\n" + advice + tail
    if cited:
        start = part["text"].index("UV alto")
        part["annotations"][0].update(start_index=start, end_index=start + 7)
    else:
        part["annotations"] = []
    result = remote.lookup(replace(CARD, goal=GOAL), PREFS)
    assert result and result.body == advice
    if cited:
        assert result.url == URL and not result.consulted_urls
        offset = advice.index("UV alto")
        assert result.source_spans == ((offset, offset + 7),)
    else:
        assert result.consulted_urls == (URL,) and not result.source_spans and not result.url


@pytest.mark.parametrize(
    ("text", "goal"),
    [
        ("## Clima\nGracias por consultar.", GOAL),
        ("Gracias por consultar el índice UV.", GOAL),
        ("No tengo datos de lluvia.", GOAL),
        ("Martes 23 C", GOAL),
        ("Mañana usá gorro por el sol.", GOAL),
        ("Hoy, 21 °C.", "¿Llevo gorro mañana?"),
        ("Ahora hay sol.", "¿Llevo gorro mañana?"),
    ],
)
def test_weather_goal_rejects_filler_and_current_only_for_future(wire, text, goal):
    wire[1]["output"][1]["content"][0].update(text=text, annotations=[])
    assert remote.lookup(replace(CARD, goal=goal), PREFS) is None


def _hourly_rows():
    rows = ["Pronóstico meteorológico por hora:"]
    for hour in range(24):
        suffix = "a.m." if hour < 12 else "p.m."
        detail = {15: "83°F (28°C), Soleado", 18: "78°F (25°C), Tormentas eléctricas"}
        rows.append(f"* {hour % 12 or 12}:00 {suffix}: {detail.get(hour, '72°F (22°C), Nublado')}")
    return rows


@pytest.mark.parametrize(
    "intro",
    [
        "No hay datos para mañana. Este es el pronóstico de hoy.",
        "No hay datos para mañana.\nEl 22 de diciembre, 24 °C.",
        "No encontré información para mañana.",
        "Pronóstico no disponible para mañana.",
        "Sin datos para mañana.",
        "Pronóstico de hoy.",
        "Condiciones actuales: Algunas nubes, 75°F (24°C)",
    ],
)
def test_hourly_widget_rejects_conflicting_intro(wire, intro):
    part = wire[1]["output"][1]["content"][0]
    part.update(text="\n".join([intro, *_hourly_rows()]), annotations=[])
    card = replace(CARD, query="clima Montevideo Uruguay mañana", goal="Pronóstico para mañana")
    assert remote.lookup(card, replace(PREFS, city="Montevideo")) is None


@pytest.mark.parametrize(
    "period, summary",
    [
        ("mañana", "No hay lluvia mañana."),
        ("mañana", "No hay riesgo de tormentas para mañana."),
        ("pasado mañana", "Pasado mañana por la mañana, 20 °C."),
    ],
)
def test_future_forecast_distinguishes_dayparts_and_absent_rain(period, summary):
    result = remote._compact_weather(summary, (), consulted=True, query=f"clima Rosario {period}")
    assert result == (summary, ())


@pytest.mark.parametrize(
    "period, date_text, valid",
    [
        ("mañana", "15 de enero de 2020", False),
        ("mañana", "21 de diciembre del 2020", False),
        ("mañana", "21 de diciembre, 2020", False),
        ("mañana", "21 de diciembre , 2020", False),
        ("mañana", "21 de diciembre del 2026", True),
        ("mañana", "21 de diciembre, 2026", True),
        ("mañana", "31 de febrero", False),
        ("mañana", "31 de febrero de 2026", False),
        ("mañana", "20 de diciembre", False),
        ("mañana", "21 de diciembre", True),
        ("mañana", "22 de diciembre de 2026", True),
        ("pasado mañana", "21 de diciembre", False),
        ("pasado mañana", "22 de diciembre", True),
        ("pasado mañana", "23 de diciembre de 2026", True),
        ("hoy", "20 de diciembre", True),
        ("hoy", "21 de diciembre", True),
        ("hoy", "22 de diciembre", False),
    ],
)
def test_forecast_calendar_matches_local_or_utc_day(wire, period, date_text, valid):
    summary = f"El {date_text}, en Montevideo, 30 °C con sol."
    wire[1]["output"][1]["content"][0].update(text=summary, annotations=[])
    card = replace(CARD, query=f"clima Montevideo {period}", goal=f"Pronóstico para {period}")
    result = remote.lookup(card, replace(PREFS, city="Montevideo"))
    if valid:
        assert result and result.body == summary
    else:
        assert result is None


@pytest.mark.parametrize("temperature", ["30 °C", "22 a 30 °C", "24,5 °C"])
def test_yearless_forecast_crosses_new_year(wire, monkeypatch, temperature):
    now = datetime(2026, 12, 31, 12, tzinfo=timezone(timedelta(hours=-3)))
    monkeypatch.setattr(remote, "_now", lambda: now)
    summary = f"El 1 de enero, {temperature} con sol."
    wire[1]["output"][1]["content"][0].update(text=summary, annotations=[])
    card = replace(CARD, query="clima Rosario mañana", goal="Pronóstico para mañana")
    result = remote.lookup(card, PREFS)
    assert result and result.body == summary


def test_verified_domain_only_forecast_citation(wire):
    url = "https://www.meteoblue.com/es/tiempo/montevideo"
    summary = (
        "El 22 de diciembre de 2026, en Montevideo, se espera una temperatura máxima de "
        "29°C y mínima de 24°C, con posibilidad de tormentas locales y lluvias entre 0 y 10 mm."
    )
    output = wire[1]["output"]
    output[0]["action"]["sources"][0]["url"] = url
    part = output[1]["content"][0]
    part["text"] = f"{summary} ([meteoblue.com]({url}))"
    part["annotations"][0].update(
        url=url, start_index=len(summary) + 1, end_index=len(part["text"])
    )
    card = replace(CARD, query="clima Montevideo mañana", goal="¿Y mañana cómo va a estar?")
    result = remote.lookup(card, replace(PREFS, city="Montevideo"))
    assert result and result.body == summary and result.url == url
    assert not result.source_spans and not result.consulted_urls


@pytest.mark.parametrize(
    ("prefix", "marker"),
    [
        ("Dato no relacionado. ", f"([weather.example.com]({URL}))"),
        ("Dato no relacionado", "."),
        ("Dato no relacionado.\n", f"([weather.example.com]({URL}))"),
    ],
    ids=["unrelated-domain", "punctuation", "standalone-domain"],
)
def test_future_forecast_cannot_borrow_a_hidden_citation(wire, prefix, marker):
    part = wire[1]["output"][1]["content"][0]
    part["text"] = f"{prefix}{marker}\nMañana, 30 °C con sol."
    part["annotations"][0].update(start_index=len(prefix), end_index=len(prefix + marker))
    card = replace(CARD, query="clima Rosario mañana", goal="Pronóstico para mañana")
    assert remote.lookup(card, PREFS) is None


def test_widget_cannot_promote_a_cited_parenthesis_to_a_forecast_link(wire):
    part = wire[1]["output"][1]["content"][0]
    summary = "Mañana, 30 °C con sol. "
    part["text"] = f"{summary}([weather.example.com]({URL}))\n## Clima"
    part["annotations"][0].update(start_index=len(summary), end_index=len(summary) + 1)
    card = replace(CARD, query="clima Rosario mañana", goal="Pronóstico para mañana")
    assert remote.lookup(card, PREFS) is None


def test_current_conditions_cannot_reuse_a_historical_date(wire):
    part = wire[1]["output"][1]["content"][0]
    part.update(
        text="## Clima\nCondiciones actuales: El 15 de enero de 2020 nublado, 24°C", annotations=[]
    )
    assert remote.lookup(replace(CARD, query="clima Rosario hoy"), PREFS) is None


def test_weather_goal_keeps_cited_long_calendar_summary(wire):
    summary = (
        "El 22 de diciembre de 2026, en Montevideo se espera una temperatura máxima de "
        "29°C y mínima de 24°C, con posibilidad de tormentas locales y lluvias entre 10 y 20 mm."
    )
    part = wire[1]["output"][1]["content"][0]
    part["text"] = summary
    part["annotations"][0].update(start_index=0, end_index=len(summary))
    card = replace(CARD, query="clima Montevideo mañana", goal="¿Y mañana cómo va a estar?")
    result = remote.lookup(card, replace(PREFS, city="Montevideo"))
    assert result and result.body == summary and result.source_spans == ((0, len(summary)),)


@pytest.mark.parametrize("goal", ["¿Y mañana cómo va a estar?", ""])
@pytest.mark.parametrize("marker_only", [False, True])
def test_cited_calendar_summary_before_long_widget(wire, goal, marker_only):
    url = "https://www.meteoblue.com/es/tiempo/montevideo"
    summary = (
        "El 22 de diciembre de 2026, en Montevideo, Uruguay, se espera una temperatura "
        "máxima de 29°C y mínima de 24°C, con posibilidad de tormentas locales y chubascos."
    )
    lead = f"{summary} ([meteoblue.com]({url}))"
    widget = "\n".join(_hourly_rows()).replace("Nublado", "Nublado con intervalos de sol")
    output = wire[1]["output"]
    output[0]["action"]["sources"][0]["url"] = url
    part = output[1]["content"][0]
    part["text"] = (
        f"{lead}\n\n## Clima para Montevideo, Montevideo, Uruguay:\n"
        f"Condiciones actuales: Algunas nubes, 75°F (24°C)\n\n{widget}"
    )
    assert len(part["text"]) > 1400
    start = lead.index("[") if marker_only else 0
    part["annotations"][0].update(url=url, start_index=start, end_index=len(lead))
    card = replace(CARD, query="clima Montevideo Uruguay mañana", goal=goal)
    result = remote.lookup(card, replace(PREFS, city="Montevideo"))
    assert result and result.body == summary and result.url == url
    assert result.source_spans == ((0, len(summary)),)


@pytest.mark.parametrize("period", ["mañana", "pasado mañana"])
@pytest.mark.parametrize("goal", [True, False])
def test_verified_hourly_forecast_without_summary(wire, period, goal):
    card = replace(
        CARD,
        query=f"clima Montevideo {period}",
        goal=f"Conocer el pronóstico del tiempo para {period} en Montevideo Uruguay"
        if goal
        else "",
    )
    part = wire[1]["output"][1]["content"][0]
    rows = _hourly_rows()
    part.update(text="\n".join(rows), annotations=[])
    prefs = replace(PREFS, city="Montevideo")
    result = remote.lookup(card, prefs)
    assert result and result.body == f"{period.capitalize()}: 22 a 28 °C, con tormentas."
    assert result.consulted_urls == (URL,) and not result.source_spans
    unrelated = remote._compact_weather(
        "Dato citado.\n" + part["text"], ((0, 11),), goal=card.goal, query=card.query
    )
    assert isinstance(unrelated, remote._Failure)
    part["text"] = "\n".join(rows[:-1])
    assert remote.lookup(card, prefs) is None
    part["text"] = "Condiciones actuales: Nublado, 72°F (22°C)"
    assert remote.lookup(card, prefs) is None


@pytest.mark.parametrize("cited", [True, False])
def test_weather_goal_preserved_through_search_and_usage(wire, cited):
    calls, reply = wire
    reply["usage"] = {"input_tokens": 123, "output_tokens": 24}
    part = reply["output"][1]["content"][0]
    part["text"] = ADVICE
    if cited:
        part["annotations"][0].update(start_index=0, end_index=2)
    else:
        part["annotations"] = []
    card = replace(CARD, query="índice UV Rosario 17h lluvia hoy", goal=GOAL)
    result = remote.lookup(card, PREFS)
    assert result and result.body == ADVICE
    assert (result.url, result.consulted_urls) == ((URL, ()) if cited else ("", (URL,)))
    assert (result.input_tokens, result.output_tokens) == (123, 24)
    request = json.loads(calls[0].content)
    assert request["input"] == f"{card.query}\nObjetivo: {GOAL}"
    assert GOAL not in request["instructions"]
    assert "PRIVATE" not in request["input"]


@pytest.mark.parametrize("risk", ["salud", "alergia", "legal", "inversión", "emergencia"])
def test_risky_goal_requires_direct_citation(wire, risk):
    part = wire[1]["output"][1]["content"][0]
    part.update(text=ADVICE, annotations=[])
    assert remote.lookup(replace(CARD, goal=f"Evaluar {risk}"), PREFS) is None


@pytest.mark.parametrize("bad", ["# Sol", "Sol\nLluvia", "90 °F", "Sol " + "a" * 340, "sol " * 56])
def test_weather_goal_still_requires_short_plain_answer(wire, bad):
    wire[1]["output"][1]["content"][0].update(text=bad, annotations=[])
    assert remote.lookup(replace(CARD, goal=GOAL), PREFS) is None


def test_goal_sensitive_rejected_before_dispatch(wire):
    assert remote.lookup(replace(CARD, goal="token: secreto"), PREFS) is None
    assert not wire[0]


def test_weather_prose_and_bold_offsets(wire):
    part = wire[1]["output"][1]["content"][0]
    text = "Hoy lunes 21 de diciembre hay **24 °C** y viento suave.\nLa máxima: 26 °C, sin lluvia."
    part["text"] = text
    start = text.index("24")
    part["annotations"][0].update(start_index=start, end_index=start + 5)
    part["annotations"].append(
        dict(part["annotations"][0], start_index=text.index("26"), end_index=text.index("26") + 5)
    )
    answer = remote.lookup(
        replace(CARD, goal="Salir a caminar, temperatura y cómo va a estar el día"), PREFS
    )
    assert answer and answer.body == text.replace("**", "").replace("\n", " ")
    assert answer.source_spans == (
        (start - 2, start + 3),
        (text.index("26") - 4, text.index("26") + 1),
    )
    text = (
        "Hoy 21 de diciembre hay 24 °C, con viento suave del este y cielo algo nublado. "
        "Durante la tarde se esperan algunas lluvias aisladas y una máxima de 26 °C, "
        "con mejoras hacia el final del día."
    )
    part.update(text=text, annotations=[])
    answer = remote.lookup(CARD, PREFS)
    assert answer and answer.body == text


@pytest.mark.parametrize("category", ["weather", "search", "concepts", "questions"])
def test_pack_complete_sentences(wire, category):
    first = "Hoy hay 24 °C. La máxima será de 26 °C."
    part = wire[1]["output"][1]["content"][0]
    part.update(text=first + " Otros " + "datos " * 75 + ".", annotations=[])
    answer = remote.lookup(
        replace(CARD, category=category, goal="Caminar hoy" if category == "weather" else ""),
        replace(PREFS, ai=True),
    )
    assert answer and answer.body == first and len(wire[0]) == 1


@pytest.mark.parametrize(
    "category,query,summary",
    [
        ("weather", "Rosario temperatura mañana", "Mañana habrá 24 °C."),
        ("search", "distancia", "El camino mide 40 kilómetros."),
        ("concepts", "Python", "Python es un lenguaje."),
    ],
)
def test_verified_summary(wire, category, query, summary):
    calls, reply = wire
    reply.update(summary=summary, usage={"input_tokens": 10, "output_tokens": 5})
    part = reply["output"][1]["content"][0]
    part["text"] = summary.rstrip(".") + ", " + "según los datos disponibles " * 20 + "."
    part["annotations"][0].update(start_index=0, end_index=15)
    answer = remote.lookup(replace(CARD, category=category, query=query, goal="Resumen"), PREFS)
    assert answer and answer.body == summary and answer.url == URL and not answer.source_spans
    assert (answer.input_tokens, answer.output_tokens) == (33, 12)
    assert len(calls) == 2
    data = json.loads(calls[-1].content)
    assert "tools" not in data and data["store"] is False and data["max_output_tokens"] == 180
    assert "PRIVATE" not in data["input"]


@pytest.mark.parametrize(
    "summary", [None, "INSUFFICIENT", "https://example.org", "dato " * 70, "Hoy 24 °C."]
)
def test_failed_summary(wire, summary):
    calls, reply = wire
    reply["summary"] = summary
    part = reply["output"][1]["content"][0]
    part.update(text="Mañana 24 °C con " + "viento " * 220, annotations=[])
    result = remote._request(
        replace(CARD, query="Rosario temperatura mañana"), PREFS, None, lambda _: None
    )
    assert result == remote._Failure("answer_too_long") and len(calls) == 2


@pytest.mark.parametrize(
    "category,query,text,reason",
    [
        ("weather", "Rosario temperatura mañana", "Hoy 24 °C", "answer_rejected"),
        ("search", "dólar", "El dólar vale 40", "citation_missing"),
    ],
)
def test_unverified_never_summarized(wire, category, query, text, reason):
    calls, reply = wire
    reply["output"][1]["content"][0].update(text=text + " dato" * 80, annotations=[])
    result = remote._request(
        replace(CARD, category=category, query=query), PREFS, None, lambda _: None
    )
    assert result == remote._Failure(reason) and len(calls) == 1


def test_cancelled_between_web_and_summary(wire):
    calls, reply = wire
    cancelled = Event()
    reply["output"][1]["content"][0].update(text="Hoy 24 °C con " + "viento " * 70, annotations=[])
    result = remote._request(CARD, PREFS, cancelled, lambda _: cancelled.set())
    assert isinstance(result, remote._Failure) and len(calls) == 1


def test_summary_keeps_consulted_pages(wire):
    calls, reply = wire
    reply["summary"] = "Mañana habrá 24 °C."
    reply["output"][1]["content"][0].update(
        text="Mañana 24 °C con " + "viento " * 220, annotations=[]
    )
    result = remote.lookup(
        replace(CARD, query="clima Rosario mañana", goal="Salir a caminar mañana"), PREFS
    )
    assert result and result.body == reply["summary"] and len(calls) == 2
    assert result.consulted_urls == (URL,) and not result.url and not result.source_spans


def test_goal_rain_requires_rain_evidence(wire):
    wire[1]["output"][1]["content"][0].update(text="Mañana, 30 °C con sol.", annotations=[])
    assert (
        remote.lookup(
            replace(CARD, query="Rosario lluvia mañana", goal="Pronóstico para mañana"), PREFS
        )
        is None
    )


def test_punctuation_only_cannot_back_sensitive_summary(wire):
    calls, reply = wire
    reply["summary"] = "El dólar varía."
    part = reply["output"][1]["content"][0]
    part["text"] = "El dólar " + "vale " * 69 + "algo."
    part["annotations"][0].update(start_index=len(part["text"]) - 1, end_index=len(part["text"]))
    assert remote.lookup(replace(CARD, category="search", query="dólar"), PREFS) is None
    assert len(calls) == 1


def _summarize_reply(wire, query, original, summary, *, goal="", labels=("Python",)):
    calls, reply = wire
    reply["summary"] = summary
    search, message = reply["output"]
    part = message["content"][0]
    part.update(text=original + " " + "según el informe " * 30, annotations=[])
    for i, label in enumerate(labels):
        url = URL if not i else URL + str(i)
        search["action"]["sources"].append(dict(type="url", url=url))
        start = original.index(label)
        part["annotations"].append(
            dict(type="url_citation", url=url, start_index=start, end_index=start + len(label))
        )
    card = replace(
        CARD,
        category="weather" if query.startswith("Rosario") else "search",
        query=query,
        goal=goal,
    )
    return remote._request(card, PREFS, None, lambda _: None)


@pytest.mark.parametrize(
    "identifier",
    [
        "DNI 12345678",
        "DNI 12.345.678",
        "CI 1 234 567-8",
        "CUIT 20-12345678-9",
        "CUIL 20 12345678 9",
        "RUT 123456789",
    ],
)
def test_summary_excludes_identity_numbers(wire, identifier):
    result = _summarize_reply(wire, "Python", identifier + " Python", "Python.")
    assert result == remote._Failure("answer_too_long") and len(wire[0]) == 1


@pytest.mark.parametrize("field", ["goal", "query", "context"])
def test_document_blocked_before_lookup(wire, field):
    card = replace(CARD, category="search", query="Python")
    prefs = replace(PREFS, ai=True, meeting_context=True)
    if field == "context":
        card = replace(card, category="tasks", context=("CI 1.234.567-8",))
    elif field == "goal":
        card = replace(card, goal="DNI 12.345.678")
    else:
        card = replace(card, query="DNI 12.345.678")
    assert remote._request(card, prefs, None, lambda _: None) == remote._Failure("sensitive_query")
    assert remote.lookup(card, prefs) is None and not wire[0]


@pytest.mark.parametrize(
    "query,original,summary",
    [
        ("Rosario lluvia mañana", "Mañana 24 °C sin lluvia", "Mañana 24 °C con lluvia."),
        ("Rosario lluvia mañana", "Mañana 24 °C con lluvia", "Mañana 24 °C sin lluvia."),
        (
            "Rosario lluvia mañana",
            "Mañana 24 °C no se esperan lluvias",
            "Mañana 24 °C con lluvias.",
        ),
        ("Rosario temperatura mañana", "Mañana 24 °C", "Mañana 50 °C."),
        (
            "Rosario temperatura mañana",
            "Mañana 24 °C y humedad 75%",
            "Mañana 24 °C con 75 Fahrenheit.",
        ),
        ("Rosario temperatura mañana", "Mañana 24 °C", "- Mañana 24 °C."),
        ("distancia", "El camino mide 40 km", "El camino mide 900 km."),
        ("distancia", "El camino mide 40,50 km", "El camino mide 40 km."),
        ("Python", "Python mejoró un 12%", "Python mejoró un 13%."),
        ("medicamento", "No tomar el medicamento", "Tomar el medicamento."),
        ("medicamento", "Evitar el medicamento por riesgo de alergia", "El medicamento es seguro."),
    ],
)
def test_summary_rejects_distortion(wire, query, original, summary):
    result = _summarize_reply(wire, query, original, summary, labels=(original,))
    assert result == remote._Failure("answer_too_long")
    assert len(wire[0]) == (1 if query == "medicamento" else 2)


@pytest.mark.parametrize("labels", [("Python",), ("Python", "Linux")])
def test_summary_never_inherits_unrelated_sources(wire, labels):
    result = _summarize_reply(
        wire,
        "capital",
        "La capital es Montevideo\nPython Linux",
        "La capital es Montevideo.",
        labels=labels,
    )
    assert result == remote._Failure("answer_too_long")
    assert "Montevideo" not in json.loads(wire[0][1].content)["input"]


def test_summary_filters_discarded_source(wire):
    result = _summarize_reply(
        wire,
        "Python",
        "Python es un lenguaje\nLinux es un sistema",
        "Python es un lenguaje.",
        labels=("Python", "Linux"),
    )
    assert isinstance(result, Card) and result.url == URL and not result.consulted_urls


@pytest.mark.parametrize(
    "query,text",
    [
        ("Rosario lluvia mañana", "Mañana 24 °C sin lluvia"),
        ("transporte", "No tomar el tren por la tarde"),
        ("distancia", "El camino mide 40,50 kilómetros"),
    ],
)
def test_summary_preserves_cited_facts(wire, query, text):
    result = _summarize_reply(wire, query, text, text + ".", labels=(text,))
    assert isinstance(result, Card) and result.url == URL and result.body == text + "."


def test_summary_cannot_drop_uncited_medical_warning(wire):
    result = _summarize_reply(
        wire,
        "medicamento",
        "No tomar durante el embarazo\nEl medicamento es de venta libre",
        "El medicamento es de venta libre.",
        labels=("medicamento",),
    )
    assert result == remote._Failure("answer_too_long")


def test_summary_keeps_both_supported_sources(wire):
    result = _summarize_reply(
        wire,
        "Python",
        "Python es un lenguaje\nLinux es un sistema",
        "Python es un lenguaje y Linux un sistema.",
        labels=("Python", "Linux"),
    )
    assert isinstance(result, Card) and result.consulted_urls == (URL, URL + "1") and not result.url


@pytest.mark.parametrize(
    "query,original,summary,label",
    [
        ("dólar", "El dólar vale 40 y el euro vale 50", "El dólar vale 50.", "dólar"),
        (
            "Rosario temperatura mañana",
            "Mañana 24 °C con cielo despejado",
            "Mañana 24 °C con cielo nublado.",
            "Mañana",
        ),
        (
            "Rosario lluvia mañana",
            "Mañana 24 °C con lluvia por la mañana y sin lluvia por la tarde",
            "Mañana 24 °C sin lluvia por la mañana y con lluvia por la tarde.",
            "Mañana",
        ),
        (
            "capital",
            "La capital es Montevideo\nEl capital de Python Linux",
            "La capital es Montevideo.",
            "Python",
        ),
    ],
)
def test_summary_preserves_associations(wire, query, original, summary, label):
    result = _summarize_reply(wire, query, original, summary, labels=(label,))
    assert result == remote._Failure("answer_too_long")


@pytest.mark.parametrize(
    "query,source,swapped",
    [
        (
            "medicamento",
            "No tomar el medicamento A y tomar el medicamento B",
            "Tomar el medicamento A y no tomar el medicamento B",
        ),
        (
            "contratos",
            "No firmar el contrato A y firmar el contrato B",
            "Firmar el contrato A y no firmar el contrato B",
        ),
        (
            "cuentas bancarias",
            "No usar la cuenta A y usar la cuenta B",
            "Usar la cuenta A y no usar la cuenta B",
        ),
        (
            "Rosario temperatura mañana",
            "Mañana, 24 °C por la tarde y 15 °C por la noche",
            "Mañana, 15 °C por la tarde y 24 °C por la noche",
        ),
        (
            "Rosario lluvia mañana",
            "Mañana, 24 °C con lluvia por la tarde",
            "Mañana, 24 °C con lluvia por la noche",
        ),
    ],
)
@pytest.mark.parametrize("faithful", [True, False])
def test_extract_associations(wire, query, source, swapped, faithful):
    result = _summarize_reply(
        wire, query, source, (source if faithful else swapped) + ".", labels=(source,)
    )
    if query in ("medicamento", "cuentas bancarias"):
        assert result == remote._Failure("answer_too_long") and len(wire[0]) == 1
        return
    assert len(wire[0]) == 2
    if faithful:
        assert isinstance(result, Card) and result.body == source + "." and result.url == URL
    else:
        assert result == remote._Failure("answer_too_long")


@pytest.mark.parametrize(
    "summary,expected",
    [
        ("Python permite automatizar tareas.", (URL,)),
        ("Python permite automatizar procesos.", (URL,)),
        ("Python automatiza tareas y Linux ejecuta programas.", (URL, URL + "1")),
        ("Python permite automatizar tareas. Linux permite ejecutar programas.", (URL, URL + "1")),
        ("Permite hacer cosas.", ()),
    ],
)
def test_summary_distinct_sources(wire, summary, expected):
    original = "Python permite automatizar tareas\nLinux permite ejecutar programas"
    result = _summarize_reply(wire, "Python", original, summary, labels=("Python", "Linux"))
    if expected:
        assert isinstance(result, Card)
        assert ((result.url,) if result.url else result.consulted_urls) == expected
    else:
        assert result == remote._Failure("answer_too_long")


def test_literal_summary_credits_only_matching_sentence_in_same_line(wire):
    source = "Python permite automatizar tareas; Linux permite ejecutar programas"
    result = _summarize_reply(
        wire,
        "Python",
        source,
        "Python permite automatizar tareas.",
        labels=("Python", "Linux"),
    )
    assert isinstance(result, Card) and result.url == URL and not result.consulted_urls


def test_summary_cannot_move_only_rain_period(wire):
    result = _summarize_reply(
        wire,
        "Rosario lluvia hoy",
        "Hoy 24 °C con lluvia por la tarde",
        "Hoy 24 °C con lluvia por la noche.",
        labels=("Hoy",),
    )
    assert result == remote._Failure("answer_too_long")


def test_summary_keeps_repeated_warnings(wire):
    result = _summarize_reply(
        wire,
        "medicamento",
        "No tomar el medicamento A y no tomar el medicamento B",
        "No tomar el medicamento A.",
        labels=("medicamento",),
    )
    assert result == remote._Failure("answer_too_long")


@pytest.mark.parametrize(
    "condition", ["solo si lo autoriza el médico", "únicamente bajo supervisión médica"]
)
def test_sensitive_extract_cannot_cut_a_clause(wire, condition):
    result = _summarize_reply(
        wire,
        "medicamento",
        "Tomar el medicamento A " + condition,
        "Tomar el medicamento A.",
        labels=("medicamento",),
    )
    assert result == remote._Failure("answer_too_long")


@pytest.mark.parametrize(
    "restriction",
    [
        ". Solo si lo autoriza el médico.",
        "; únicamente bajo supervisión médica.",
        " según la dosis indicada por el médico.",
    ],
)
def test_summary_requires_medical_qualification(wire, restriction):
    source = "Tomar el medicamento A" + restriction
    result = _summarize_reply(
        wire, "medicamento", source, "Tomar el medicamento A.", labels=(source,)
    )
    assert result == remote._Failure("answer_too_long") and len(wire[0]) == 1


def test_even_faithful_sensitive_summary_is_not_requested(wire):
    advice = "Tomar el medicamento A. Solo si lo autoriza el médico."
    result = _summarize_reply(
        wire, "medicamento", advice + " Hay más contexto", advice, labels=(advice,)
    )
    assert result == remote._Failure("answer_too_long") and len(wire[0]) == 1


@pytest.mark.parametrize(
    "summary,both",
    [
        ("Python permite automatizar tareas mediante programas.", False),
        ("Python automatiza tareas al ejecutar scripts.", False),
        ("Python automatiza tareas al ejecutar programas.", False),
        ("Python automatiza tareas y Linux ejecuta programas.", True),
    ],
)
def test_summary_requires_specific_source_coverage(wire, summary, both):
    source = "Python permite automatizar tareas\nLinux permite ejecutar programas"
    result = _summarize_reply(wire, "Python", source, summary, labels=("Python", "Linux"))
    assert isinstance(result, Card)
    if both:
        assert result.consulted_urls == (URL, URL + "1") and not result.url
    else:
        assert result.url == URL and not result.consulted_urls


@pytest.mark.parametrize(
    "summary,expected",
    [
        ("Python automatiza tareas y Linux ejecuta programas.", {URL}),
        ("Python automatiza tareas y Linux ejecuta programas locales.", {URL, URL + "1"}),
    ],
)
def test_paraphrase_needs_half_the_distinctive_terms(summary, expected):
    lines = [
        ("Python permite automatizar tareas", {URL}),
        ("Linux permite ejecutar programas locales remotos nativos", {URL + "1"}),
    ]
    assert remote._summary_sources(summary, lines) == expected


@pytest.mark.parametrize(
    "query,statement",
    [
        ("medicamento", "Tomar el medicamento A. Requiere receta previa."),
        ("medicamento", "Tomar el medicamento A. Suspender ante cualquier reacción alérgica."),
        ("medicamento", "Tomar el medicamento A. Exclusivamente bajo control de un especialista."),
        ("dólar", "El dólar vale 40 pesos."),
        ("consulta legal", "La respuesta depende del contrato."),
        ("¿Puedo despedir a un empleado?", "Hay condiciones para el despido."),
    ],
)
def test_oversized_sensitive_never_summarized(wire, query, statement):
    result = _summarize_reply(
        wire, query, statement, statement.split(".")[0] + ".", labels=(statement,)
    )
    assert result == remote._Failure("answer_too_long")
    assert len(wire[0]) == 1


@pytest.mark.parametrize(
    "query,statement",
    [
        ("medicamento", "Tomar el medicamento A. Solo si lo autoriza el médico."),
        ("consulta legal", "La respuesta depende del contrato. Consultá con un abogado."),
        ("dólar", "El dólar vale 40 pesos. La cotización puede variar."),
    ],
)
def test_sensitive_within_limit_keeps_entire_answer(wire, query, statement):
    calls, reply = wire
    part = reply["output"][1]["content"][0]
    body = (
        statement
        + " "
        + ("Esta referencia incluye el contexto y las condiciones publicadas. " * 5).strip()
    )
    assert 330 <= len(body) <= 420 and 50 <= len(body.split()) <= 65
    part["text"] = body
    part["annotations"][0].update(start_index=0, end_index=len(body))
    result = remote.lookup(replace(CARD, category="search", query=query), PREFS)
    assert result and result.body == body and result.url == URL
    assert result.source_spans == ((0, len(body)),) and len(calls) == 1


_RENT_QUERY = "¿Puedo cancelar mi contrato de alquiler?"


@pytest.mark.parametrize("punctuation", [".", ""])
def test_long_rental_advice_never_compacted(wire, punctuation):
    answer = f"Podés cancelar el contrato{punctuation}\nSolo si avisás con 30 días de anticipación."
    result = _summarize_reply(
        wire, _RENT_QUERY, answer, "Podés cancelar el contrato.", labels=("contrato",)
    )
    assert result == remote._Failure("answer_too_long")
    assert len(wire[0]) == 1


@pytest.mark.parametrize("cited", [True, False])
def test_rental_advice_requires_direct_source(wire, cited):
    calls, reply = wire
    part = reply["output"][1]["content"][0]
    body = "Podés cancelar el contrato.\nSolo si avisás con 30 días de anticipación."
    part["text"] = body
    start = body.index("contrato")
    if cited:
        part["annotations"][0].update(start_index=start, end_index=start + len("contrato"))
    else:
        part["annotations"] = []
    result = remote._request(
        replace(CARD, category="search", query=_RENT_QUERY), PREFS, None, lambda _: None
    )
    assert len(calls) == 1
    if cited:
        assert isinstance(result, Card) and result.body == body and result.url == URL
        assert result.source_spans == ((start, start + len("contrato")),)
    else:
        assert result == remote._Failure("citation_missing")


@pytest.mark.parametrize(
    "topic",
    [
        "contrato",
        "alquiler",
        "arrendamiento",
        "inquilino",
        "propietario del inmueble",
        "locador",
        "locatario",
        "cláusula",
        "hipoteca",
        "fianza",
        "penalidades",
    ],
)
def test_contract_terms_require_advice_intent(topic):
    assert remote._requires_citation(remote.normalized(f"¿Qué debo hacer sobre {topic}?"))
    assert not remote._requires_citation(remote.normalized(f"Definición de {topic}"))


@pytest.mark.parametrize(
    "query",
    [
        "¿Cómo puedo combinar dos listas en Python?",
        "¿Cómo puedo consumir una API en Python?",
        "¿Cómo puedo validar el contrato de una API en Python?",
        "¿Puedo usar la cláusula WHERE en SQL?",
        "¿Puedo salir a caminar con este clima?",
    ],
)
def test_contract_guard_does_not_block_technical_or_weather_queries(query):
    assert not remote._requires_citation(remote.normalized(query))


def test_technical_phrase_does_not_exempt_separate_rental_advice():
    query = "Tras revisar el contrato de la API, ¿puedo cancelar el alquiler?"
    assert remote._requires_citation(remote.normalized(query))


@pytest.mark.parametrize(
    "query",
    [
        "¿Es posible cancelar mi contrato de alquiler?",
        "¿Cómo cancelar mi contrato de alquiler?",
        "¿Puedo cancelar mi contrato según el Código Civil?",
    ],
)
@pytest.mark.parametrize("punctuation", [".", ""])
@pytest.mark.parametrize("cited", [True, False])
def test_contract_cancellation_requires_intact_cited_answer(wire, query, punctuation, cited):
    body = (
        f"Se admite cancelar el contrato{punctuation}\nSolo si avisás con 30 días de anticipación."
    )
    result = _summarize_reply(
        wire, query, body, "Se admite cancelar el contrato.", labels=("contrato",) if cited else ()
    )
    assert result == remote._Failure("answer_too_long" if cited else "citation_missing")
    assert len(wire[0]) == 1


@pytest.mark.parametrize(
    "query,answer",
    [
        ("¿Cómo puedo validar el contrato de mi API en Python?", "Usá jsonschema."),
        (
            "¿Cómo puedo identificar al propietario de un archivo en Python?",
            "Consultá el propietario con pathlib.",
        ),
        (
            "¿Cómo puedo validar el contrato de una API en Python?",
            "Podés validar el contrato con jsonschema.",
        ),
        ("¿Cómo puedo validar el contrato de mi API?", "Podés validar el contrato."),
    ],
)
def test_software_advice_accepts_consulted_pages(wire, query, answer):
    calls, reply = wire
    reply["output"][1]["content"][0].update(text=answer, annotations=[])
    result = remote.lookup(replace(CARD, category="search", query=query), PREFS)
    assert result and result.body == answer and result.consulted_urls == (URL,)
    assert not result.url and len(calls) == 1


@pytest.mark.parametrize(
    "query",
    [
        "Cancelar mi contrato",
        "Terminar el contrato",
        "¿Es posible renovar el alquiler?",
        "¿Cómo reclamar la fianza?",
        "¿Se puede anular la hipoteca?",
    ],
)
def test_contract_action_requires_evidence(query):
    assert remote._requires_citation(remote.normalized(query))


@pytest.mark.parametrize(
    "category,body",
    [
        ("exchange", "| Compra | Venta |\n|---|---|\n| 40 | 41 |"),
        ("places", "A continuación, se presentan algunas opciones destacadas:"),
        ("places", "| Lugar | Zona |\n| --- | --- |"),
        ("exchange", "La cotización es:"),
    ],
)
def test_lookup_no_tables_or_unfinished_cards(wire, category, body):
    part = wire[1]["output"][1]["content"][0]
    part["text"] = body
    part["annotations"][0].update(start_index=0, end_index=len(body))
    result = remote._request(
        replace(CARD, category=category, query="Consulta pública"), PREFS, None, lambda _: None
    )
    assert isinstance(result, remote._Failure)
    assert len(wire[0]) == 1
    assert "1–3" in json.loads(wire[0][0].content)["instructions"]


@pytest.mark.parametrize("category", ["exchange", "places"])
def test_compact_lookup_plain_prose(wire, category):
    part = wire[1]["output"][1]["content"][0]
    part["text"] = "Atiende el lunes. " + "Otros datos " * 45
    part["annotations"][0].update(start_index=0, end_index=7)
    result = remote.lookup(replace(CARD, category=category, query="Horario"), PREFS)
    assert result and result.body == "Atiende el lunes." and result.url == URL
