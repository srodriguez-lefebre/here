"""Synthetic confirmed speech through Halo, Qt workers and a scripted Responses endpoint."""

import json
from dataclasses import replace
from time import monotonic

import httpx
import pytest
from here import logging_setup
from here.intelligence import assistant_remote as remote
from here.ui import assistant_halo
from here.ui.dev_logs import HaloLogDialog
from loguru import logger
from test_assistant_flow import assistant as assistant

URL = "https://public.example.org/forecast"
WALK = "Estoy pensando en salir a caminar tipo cinco"
HAT = "¿Vale la pena llevar gorro hoy?"
COMMENT = "Qué lindo día, no sé qué temperatura hará afuera"
ADVICE = "Sí, llevá gorro por el sol y el UV alto esta tarde."
SILENT = dict(
    action="silent",
    category="questions",
    answer="",
    local_target="",
    local_topic="",
    search_query="",
    user_goal="",
    reason="not_helpful",
)


def weather(query, goal):
    return dict(
        SILENT,
        action="web_search",
        category="weather",
        reason="needs_web",
        search_query=query,
        user_goal=goal,
    )


@pytest.fixture
def speak(assistant, qtbot, monkeypatch):
    assistant.prefs = replace(assistant.prefs, ai=True, web=True, city="Montevideo", requests=12)
    assistant.set_context(
        [
            {"context_file": "Contexto-Nacar.txt", "text": "Hay que revisar Nacar."},
            {
                "meeting_id": "meeting-coral",
                "title": "Equipo Coral",
                "started_at": "2026-01-01",
                "text": "Hay que enviar el informe Coral. El monitor cuesta 1000 pesos.",
            },
        ]
    )
    calls = []
    replies: list[object] = []

    def handle(request):
        calls.append(json.loads(request.content))
        if not replies:
            return httpx.Response(400, json={})
        response = replies.pop(0)
        output: list[dict[str, object]] = []
        if isinstance(response, str) and "tools" in calls[-1]:
            output.append(
                dict(
                    type="web_search_call",
                    status="completed",
                    action={"type": "search", "sources": [{"type": "url", "url": URL}]},
                )
            )
        elif not isinstance(response, str):
            response = json.dumps(response, ensure_ascii=False)
        output.append(
            dict(
                type="message",
                role="assistant",
                status="completed",
                content=[dict(type="output_text", text=response, annotations=[])],
            )
        )
        return httpx.Response(
            200,
            json=dict(
                status="completed",
                output=output,
                usage=dict(input_tokens=100, output_tokens=20, total_tokens=120),
            ),
        )

    monkeypatch.setattr(remote, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(
        remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )

    def turn(phrase, *responses):
        start = len(calls)
        replies.extend(responses)
        assistant.feed(phrase)
        qtbot.waitUntil(
            lambda: not assistant.buffer and not assistant.work and not assistant.pending,
            timeout=4000,
        )
        sent = calls[start:]
        assert len(sent) == len(responses) and not replies
        for payload in sent:
            assert payload["store"] is False
            checked = payload
            if assistant.prefs.project_context:
                data = json.loads(payload["input"])
                assert set(data.pop("open_tasks")) == {"revisar Nacar", "enviar el informe Coral"}
                checked = dict(payload, input=data)
            body = json.dumps(checked, ensure_ascii=False).casefold()
            assert all(word not in body for word in ("nacar", "coral", "1000 pesos", "clave azul"))
        return sent

    return turn


@pytest.mark.parametrize(("level", "wake"), [(0, "Here, "), (2, "Here, "), (0, "")])
def test_turn_respects_wake_boundary_and_independent_eligibility(assistant, speak, level, wake):
    assistant.prefs = replace(assistant.prefs, intensity=level, conversation_context=False)
    (payload,) = speak(f"El cliente es Nacar. {wake}¿qué temperatura hace afuera?", SILENT)
    assert json.loads(payload["input"])["utterance"] == "qué temperatura hace afuera"


@pytest.mark.parametrize("wake", ["", "Here, "])
def test_direct_weather_failure_needs_wake_word(assistant, speak, wake):
    speak(f"{wake}¿Qué clima hay?", "INSUFFICIENT")
    assert assistant.telemetry_snapshot()["web_calls"] == 1
    if wake:
        assert "No pude verificar" in assistant.current.body
    else:
        assert assistant.current is None


@pytest.mark.parametrize("phrase", ["Here, mis obligaciones.", "¿Me mostrás la lista?"])
def test_task_request_preserves_address_and_question_after_cleaning(assistant, speak, phrase):
    decision = dict(
        SILENT, action="local_recall", category="tasks", local_target="tasks", reason="helpful"
    )
    (request,) = speak(phrase, decision)
    assert "directed" not in json.loads(request["input"])
    assert assistant.current and assistant.current.category == "tasks"


def test_single_turn_weather_routes_once(assistant, speak):
    assistant.prefs = replace(assistant.prefs, intensity=2, conversation_context=False)
    phrase = "Oh, qué buen día, la verdad. Me gustaría saber qué temperatura hace afuera"
    first, _ = speak(phrase, weather("clima Montevideo hoy", "Temperatura actual"), "Hoy, 21 °C.")
    assert json.loads(first["input"])["utterance"] == phrase
    snapshot = assistant.telemetry_snapshot()
    assert snapshot["semantic_calls"] == snapshot["web_calls"] == snapshot["cards_shown"] == 1


@pytest.mark.parametrize("phrase", [COMMENT, "¿Qué temperatura hace afuera?"])
def test_unsolicited_weather_failure_is_silent(assistant, speak, monkeypatch, phrase):
    events = []
    monkeypatch.setattr(
        logging_setup, "halo_log", lambda event, **fields: events.append((event, fields))
    )
    speak(
        phrase,
        weather("clima Montevideo hoy", "Temperatura actual"),
        "Hoy, 21 °C " + "soleado " * 200,
        "INSUFFICIENT",
    )
    assert assistant.current is None
    assert any(event == "card_fallback" for event, _ in events)
    assert any(fields.get("reason") == "answer_too_long" for _, fields in events)
    assert any(
        entry["decision"] == "Sin resultado" for entry in assistant.telemetry_snapshot()["trace"]
    )


def test_wake_directed_weather_failure_preserves_recent_success(assistant, speak):
    query = "clima Montevideo hoy"
    speak(COMMENT, weather(query, "Temperatura actual"), "Hoy, 21 °C.")
    speak(
        "Here, ¿qué temperatura hace afuera?", weather(query, "Temperatura de hoy"), "INSUFFICIENT"
    )
    assert assistant.current.body == "Hoy, 21 °C."


@pytest.mark.parametrize("level", [1, 2])
def test_indirect_weather_and_followup(assistant, speak, level):
    assistant.prefs = replace(assistant.prefs, intensity=level)
    today = "Hoy, 21 °C."
    tomorrow = "Mañana, 19 °C."
    speak(COMMENT, weather("clima Montevideo temperatura hoy", "Temperatura actual"), today)
    assert assistant.current.category == "weather" and assistant.current.body == today
    assert assistant.current.consulted_urls == (URL,)
    first, second = speak(
        "¿Y mañana?",
        weather("clima Montevideo temperatura mañana", "Temperatura de mañana"),
        tomorrow,
    )
    assert ["weather", today] in json.loads(first["input"])["recent_cards"]
    assert "mañana" in second["input"]
    assert assistant.current.body == tomorrow
    snapshot = assistant.telemetry_snapshot()
    assert snapshot["semantic_calls"] == snapshot["web_calls"] == snapshot["cards_shown"] == 2
    assert (snapshot["input_tokens"], snapshot["output_tokens"]) == (400, 80)
    assert snapshot["estimated_cost_usd"] == pytest.approx(0.000288)


@pytest.mark.parametrize("consent", [False, True])
def test_walk_and_hat_context_and_disk_privacy(assistant, speak, consent, tmp_path):
    assistant.prefs = replace(assistant.prefs, conversation_context=consent)
    sink = logging_setup._ProductSink(tmp_path)
    sink.directory.mkdir(exist_ok=True)
    sink.lease.parent.mkdir(exist_ok=True)
    sink.lease.touch()
    handler = logger.add(sink, format=lambda _: "")
    try:
        speak("¿Qué pendientes quedan?")
        assert "Nacar" in assistant.current.body and "Coral" in assistant.current.body
        speak("Mi clave azul.")
        speak("1234.")
        speak("5678.")
        assert not any("1234" in line or "5678" in line for _, line in assistant._recent_turns)
        speak(WALK, SILENT)
        query = "clima Montevideo hoy tarde sol indice UV nubosidad"
        goal = "Decidir si conviene llevar gorro hoy en Montevideo" + (
            " a las 17h" if consent else ""
        )
        first, second = speak(HAT, weather(query, goal), ADVICE)
        request = json.loads(first["input"])
        if consent:
            assert WALK in request["recent_turns"]
        else:
            assert "recent_turns" not in request and WALK not in first["input"]
        assert second["input"] == f"{query}\nObjetivo: {goal}"
        assert assistant.current.body == ADVICE and assistant.current.consulted_urls == (URL,)
        assert not assistant.current.url
    finally:
        logger.remove(handler)
    events = [
        json.loads(line) for line in (sink.directory / "here.log").read_text("utf8").splitlines()
    ]
    assert any(e.get("reason") == "sources_only" for e in events)
    for name in ("semantic_evaluated", "lookup_completed"):
        assert any(
            e.get("event") == name and e["input_tokens"] == 100 and e["output_tokens"] == 20
            for e in events
        )
    disk = json.dumps(events, ensure_ascii=False).casefold()
    for private in (
        "caminar",
        "gorro",
        "pendientes",
        "nacar",
        "coral",
        "clave azul",
        "https",
        "synthetic-test-key",
        "sol y el uv",
    ):
        assert private not in disk


def test_cached_weather_after_duplicate_window(assistant, speak, monkeypatch):
    now = monotonic()
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: now)
    speak("¿Qué clima hay?", "Hoy, 21 °C.")
    assert assistant.current.consulted_urls == (URL,)
    assistant._action("close")
    now += 65
    speak("¿Cómo está el clima?")
    assert assistant.current.body == "Hoy, 21 °C."
    stats = assistant.telemetry_snapshot()
    assert stats["cache_hits"] == stats["web_calls"] == stats["requests_used"] == 1
    now += 601
    speak("¿Qué clima hay?", "Hoy, 22 °C.")
    assert assistant.current.body == "Hoy, 22 °C."
    assistant.end()
    assistant.begin()
    stats = assistant.telemetry_snapshot()
    assert stats["requests_used"] == 2
    assert not stats["trace"] and stats["web_calls"] == 0
    now += 65
    speak("¿Qué clima hay?", "Hoy, 23 °C.")
    assert assistant.current.body == "Hoy, 23 °C."


def test_recent_turns_expire_and_clear_on_pause(assistant, speak, monkeypatch):
    now = monotonic()
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: now)
    assistant.prefs = replace(assistant.prefs, conversation_context=True)
    speak(WALK, SILENT)
    now += 91
    (expired,) = speak(HAT, SILENT)
    assert WALK not in expired["input"]
    assistant.pause(True)
    assistant.pause(False)
    (resumed,) = speak("¿Necesito abrigo?", SILENT)
    assert "gorro" not in resumed["input"]


def test_fragment_then_local_price(assistant, speak, qtbot):
    assistant.feed("¿Cuánto es tres por")
    assert assistant.stable.interval() == 1500
    qtbot.wait(200)
    assert assistant.buffer and not assistant.pending
    speak("ochocientos?")
    assert "2400" in assistant.current.body
    speak("El monitor cuesta aproximadamente tres mil cuatrocientos")
    price = assistant.history[-1]
    assert price.category == "prices" and "1000" in price.body and "3400" in price.body
    stats = assistant.telemetry_snapshot()
    assert stats["local_hits"] == 2 and stats["requests_used"] == 0


def test_chatter_and_silent_leave_card_slots_free(assistant, speak):
    for phrase in ("sí", "dale", "todo bien", "ajá"):
        speak(phrase + ".")
    assert not assistant.history and assistant.telemetry_snapshot()["requests_used"] == 0
    speak(WALK, SILENT)
    assert not assistant.history and not assistant.limits["demo"][0]
    snapshot = assistant.telemetry_snapshot()
    assert snapshot["semantic_silent"] == snapshot["semantic_calls"] == 1
    assert snapshot["trace"]
    for row in snapshot["trace"]:
        assert set(row) == {"time", "excerpt", "decision", "detail", "duration"}
        assert all(isinstance(value, str) for value in row.values())
        assert len(row["excerpt"]) <= 60


@pytest.mark.parametrize(
    "first",
    [
        "El cliente es Nacar",
        "El cliente Nacar dijo que sí",
        "El cliente Nacar viajó con",
        "Como el cliente Nacar viajó con",
    ],
)
def test_unpunctuated_turns_stay_separate_without_consent(assistant, speak, first):
    assistant.prefs = replace(assistant.prefs, intensity=1, conversation_context=False)
    assistant.feed(first)
    (payload,) = speak("estoy pensando en salir a caminar", SILENT)
    request = json.loads(payload["input"])
    assert request["utterance"] == "estoy pensando en salir a caminar"
    assert "recent_turns" not in request


@pytest.mark.parametrize(
    "continuation",
    [
        "El cliente es Nacar",
        "ochocientos clientes de Nacar. Gracias.",
        "El cliente es Nacar. ¿Cuánto es tres por ochocientos?",
    ],
)
def test_unrelated_turn_after_math_is_never_sent_merged(assistant, speak, continuation):
    assistant.prefs = replace(assistant.prefs, intensity=1, conversation_context=False)
    assistant.feed("¿Cuánto es tres por")
    (payload,) = speak(continuation, SILENT)
    request = json.loads(payload["input"])
    assert request["utterance"].strip("¿?") == "Cuánto es tres por"
    assert "recent_turns" not in request


def test_split_public_fact_sends_only_canonical_query(assistant, speak):
    assistant.prefs = replace(assistant.prefs, intensity=1, conversation_context=False)
    assistant.feed("Habría que saber cuál es la")
    (payload,) = speak("composición del agua?", "Agua.")
    assert payload["input"] == "composición del agua"
    assert assistant.telemetry_snapshot()["semantic_calls"] == 0


def test_arithmetic_continuation_without_consent(assistant, speak):
    assistant.prefs = replace(assistant.prefs, intensity=1, conversation_context=False)
    assistant.feed("¿Cuánto es tres por")
    speak("ochocientos?")
    assert assistant.current.category == "calculation" and "2400" in assistant.current.body
    assert assistant.telemetry_snapshot()["requests_used"] == 0


@pytest.mark.parametrize(
    ("phrase", "delay"),
    [
        ("habría que saber cuál es la", 1500),
        ("no sé cuál es la", 1500),
        ("qué distancia hay entre", 1500),
        ("¿Cuánto es tres más", 1500),
        ("¿Dijo que sí", 120),
        ("¿Cuál es", 1500),
        ("tres por", 1500),
        ("tres mas", 1500),
        ("cuanto es tres mas", 1500),
        ("¿", 120),
        ("¡", 520),
        ("El cliente viajó por", 520),
    ],
)
def test_fragment_timer_for_lead_ins_and_affirmative(assistant, phrase, delay):
    assistant.prefs = replace(assistant.prefs, intensity=1, ai=True, web=True)
    assistant.feed(phrase)
    assert assistant.stable.isActive() and assistant.stable.interval() == delay


@pytest.mark.parametrize("boundary", ["end", "set_context"])
def test_session_diagnostics_reset_on_revocation(assistant, speak, monkeypatch, tmp_path, boundary):
    monkeypatch.setattr("here.ui.dev_logs.get_data_dir", lambda: tmp_path)
    dialog = HaloLogDialog(assistant.host, assistant.telemetry_snapshot)
    dialog.reading = True
    speak(HAT, SILENT)
    dialog.show()
    assert dialog.trace_table.rowCount() > 0
    dialog.hide()
    if boundary == "end":
        assistant.end()
    else:
        assistant.set_context([])
    dialog.show()
    assert dialog.trace_table.rowCount() == 0
    snapshot = assistant.telemetry_snapshot()
    assert not snapshot["trace"]
    assert snapshot["requests_used"] == 1
    for key in (
        "phrases_received",
        "semantic_calls",
        "semantic_silent",
        "input_tokens",
        "output_tokens",
        "avg_latency_ms",
        "estimated_cost_usd",
    ):
        assert snapshot[key] == 0
    dialog.close()


def _assert_budget_notice(assistant):
    assert assistant.current.title == "Cupo horario alcanzado"


def test_one_notice_when_second_request_and_new_questions_blocked(assistant, speak, monkeypatch):
    now = monotonic()
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: now)
    assistant.prefs = replace(assistant.prefs, requests=1)
    speak(HAT, weather("clima Montevideo UV", "¿Llevar gorro hoy?"))
    _assert_budget_notice(assistant)
    assert assistant.current.urgent and assistant.bubble.isVisible()
    assistant._action("close")
    speak("¿Cómo se dice gracias en italiano?")
    now += 899
    speak("¿A qué hora abre el museo del Prado hoy?")
    assert assistant.current is None
    stats = assistant.telemetry_snapshot()
    assert stats["budget_blocked"] == 3 and stats["requests_used"] == stats["requests_limit"] == 1
    now += 2
    speak("¿Cómo se dice gracias en francés?")
    assert assistant.current is None and not assistant.history
    assert assistant.telemetry_snapshot()["cards_shown"] == 0
    assert not assistant.limits["demo"][0]
    now += 2700
    speak(HAT, SILENT)
    speak("¿Cómo se dice gracias en francés?")
    _assert_budget_notice(assistant)


def test_budget_latch_is_per_project_survives_preferences_and_rearms(assistant, speak):
    prefs = replace(assistant.prefs, requests=1)
    assistant._apply_preferences(prefs)
    speak(HAT, SILENT)
    speak("¿Necesito abrigo?")
    _assert_budget_notice(assistant)
    assert not assistant.history and assistant.telemetry_snapshot()["cards_shown"] == 0
    assistant._apply_preferences(replace(prefs, reading_time="long"))
    speak(HAT)
    assert assistant.current is None
    assistant.set_project("other")
    assistant._apply_preferences(prefs)
    speak(HAT, SILENT)
    speak("¿Necesito abrigo?")
    _assert_budget_notice(assistant)
    assistant.set_project("demo")
    speak(HAT)
    assert assistant.current is None
    assistant._apply_preferences(replace(prefs, requests=2))
    speak(HAT, SILENT)
    speak("¿Necesito abrigo?")
    _assert_budget_notice(assistant)


def test_live_memory_shares_exhaustion_notice(assistant, speak):
    assistant.prefs = replace(assistant.prefs, requests=1, live_memory=True, intensity=0)
    speak(HAT, SILENT)
    speak("Dimos por confirmada la reserva del hotel.")
    assert assistant._batch and assistant.current is None
    assistant._send_changes()
    _assert_budget_notice(assistant)
    assert assistant.telemetry_snapshot()["budget_blocked"] == 1
    assistant._action("close")
    speak("¿Necesito abrigo?")
    assert assistant.current is None and not assistant.history


def test_full_card_quota_prevents_spending_and_context_refresh_preserves_notice(assistant, speak):
    assistant.prefs = replace(assistant.prefs, hourly=1, requests=1)
    speak("¿Cuánto es tres por ocho?")
    speak(HAT)
    assert assistant.telemetry_snapshot()["requests_used"] == 0
    assistant.prefs = replace(assistant.prefs, hourly=3)
    speak(WALK, SILENT)
    speak(HAT)
    _assert_budget_notice(assistant)
    assistant.set_context([])
    speak("¿Qué hora es en París?")
    assert not assistant.history
    assert assistant.current is None
    assert assistant.telemetry_snapshot()["budget_blocked"] == 1


def test_concurrent_routes_share_only_the_same_goal(assistant, monkeypatch):
    from concurrent.futures import Future
    from threading import Event

    from here.intelligence.assistant_semantic import SemanticOutcome
    from here.intelligence.assistant_types import Card

    assistant.prefs = replace(assistant.prefs, ai=True, web=True)
    monkeypatch.setattr(assistant.remote, "submit", lambda *_: Future())
    request = Card("weather", "Clima", "", query="clima Montevideo", goal="Sol hoy", intent="web")
    for i, goal in enumerate(("Sol hoy", " sol HOY ", "Lluvia hoy")):
        marker = Card("questions", "", "", query=str(i), intent="classify", urgent=i == 1)
        assistant._route(
            marker, SemanticOutcome("web_search", replace(request, goal=goal)), Event()
        )
    assert assistant.telemetry_snapshot()["web_calls"] == 2
    assert [c.urgent for _, c, _ in assistant.pending.values()] == [True, False]


def test_listener_preserves_exchange_bank_and_context(assistant, speak):
    assistant.prefs = replace(assistant.prefs, intensity=1, conversation_context=True)
    speak(WALK, SILENT)
    query = "cotización dólar Banco Itaú Uruguay hoy"
    decision = dict(
        SILENT,
        reasoning="Cotización solicitada",
        action="web_search",
        category="exchange",
        reason="needs_web",
        search_query=query,
        user_goal="Cotización compra y venta del dólar en Banco Itaú Uruguay hoy en texto plano",
    )
    listener, web = speak(
        "Me gustaría saber cuánto es el cambio en Itaú del dólar.", decision, "INSUFFICIENT"
    )
    data = json.loads(listener["input"])
    assert "Itaú" in data["utterance"] and WALK in data["recent_turns"]
    assert web["input"].splitlines()[0] == query
    assert assistant.current is None
