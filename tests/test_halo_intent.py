"""Exercise question routing through Qt and a synthetic Responses transport."""

import json
from dataclasses import replace
from threading import Event

import httpx
import pytest
from here.intelligence import assistant_remote as remote
from here.intelligence import assistant_semantic as semantic
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import CATEGORIES, Preferences
from test_assistant_flow import assistant as assistant

CITY = "Montevideo Uruguay"
TEMP = "¿Qué temperatura hay hoy?"
MUSEUM = "¿A qué hora abre el museo del Prado hoy?"
TODO = "¿Qué nos resta resolver del encuentro?"
ITALIAN = "¿Cómo se dice gracias en italiano?"
URL = "https://public.example.org/report"
PREFS = Preferences(enabled=True, ai=True, web=True, city=CITY, hourly=1, requests=2)


def _decision(action, category="questions", **fields):
    return {
        "action": action,
        "category": category,
        "reason": "helpful",
        "answer": "",
        "local_target": "",
        "local_topic": "",
        "search_query": "",
        "user_goal": "",
        **fields,
    }


def _web(category, query, goal):
    return _decision("web_search", category, search_query=query, user_goal=goal)


def _reply(text, *, citation=None):
    output: list[dict[str, object]] = []
    annotations = []
    if citation:
        output.append(
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "sources": [{"type": "url", "url": URL}]},
            }
        )
        annotations.append(
            {"type": "url_citation", "start_index": 0, "end_index": len(text), "url": citation}
        )
    output.append(
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": annotations}],
        }
    )
    return {"status": "completed", "output": output}


@pytest.fixture
def ask(assistant, qtbot, monkeypatch):
    assistant.set_context(
        [
            {"context_file": "Contexto-Nacar.txt", "text": "Hay que revisar el plano Nacar."},
            {
                "meeting_id": "meeting-coral",
                "title": "Equipo Coral",
                "started_at": "2026-01-01",
                "text": "Hay que enviar el informe Coral.",
            },
        ]
    )
    calls = []
    replies: list[object] = []

    def handle(request):
        calls.append(json.loads(request.content))
        if not replies:
            return httpx.Response(400, json={})
        return httpx.Response(200, json=replies.pop(0))

    monkeypatch.setattr(remote, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(
        remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )

    def run(question, classification, *, prefs=PREFS, web_result=None):
        assistant.prefs = prefs
        replies.append(_reply(json.dumps(classification, ensure_ascii=False)))
        if web_result:
            replies.append(web_result)
        assistant.feed("Estuvimos hablando de Amatista.")
        assistant.feed(question)
        qtbot.waitUntil(lambda: not assistant.work and not assistant.pending, timeout=3000)
        for payload in calls:
            assert payload["store"] is False
            content = json.dumps(payload, ensure_ascii=False).casefold()
            assert all(word not in content for word in ("nacar", "coral", "amatista"))
        return calls

    return run


def _assert_semantic(payload, question, prefs=PREFS):
    data = json.loads(payload["input"])
    assert data["utterance"].strip("¿?") == question.strip("¿?")
    assert data["city"] == prefs.city
    assert data["web_enabled"] is prefs.web
    assert data["enabled_categories"] == list(prefs.categories)
    assert "recent_turns" not in data and data["recent_cards"] == []
    assert data["has_project_tasks"] is True
    assert payload["text"]["format"]["name"] == "halo_semantic"
    assert not payload.get("tools") and not payload.get("previous_response_id")
    fmt = payload["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert (
        set(schema["required"])
        == set(schema["properties"])
        == {
            "reasoning",
            "action",
            "category",
            "reason",
            "answer",
            "local_target",
            "local_topic",
            "search_query",
            "user_goal",
        }
    )


@pytest.mark.parametrize(
    ("question", "category", "query", "answer"),
    [
        (TEMP, "weather", f"clima {CITY} temperatura hoy", "Hoy, 21 °C."),
        (MUSEUM, "search", MUSEUM.strip("¿?"), "Hoy abre a las 10."),
    ],
)
def test_routed_web_lookup_spends_two_requests_and_one_card(
    assistant, ask, question, category, query, answer
):
    first, second = ask(
        question, _web(category, query, question), web_result=_reply(answer, citation=URL)
    )
    _assert_semantic(first, question)
    assert second["input"] == f"{query}\nObjetivo: {question}"
    assert second["tools"] == [{"type": "web_search"}]
    assert second["max_tool_calls"] == (1 if category == "weather" else 2)
    assert second["include"] == ["web_search_call.action.sources"]
    shown, requests = assistant.limits["demo"]
    assert len(shown) == 1 and len(requests) == 2
    (card,) = assistant.history
    assert card == assistant.current and card.category == category
    assert card.body == answer and card.url == URL
    assert assistant.bubble.isVisible() and answer in assistant.bubble.content.text()


def test_wake_question_promotes_unverified_office_to_one_verified_lookup(assistant, ask):
    text = "Respuesta verificada."
    first, second = ask(
        "Javier, ¿quién es el presidente de Estados Unidos?",
        _decision("direct_answer", answer="Respuesta desactualizada de 2024."),
        prefs=replace(PREFS, wake="Javier"),
        web_result=_reply(f"{text}\n{text}", citation=URL),
    )
    assert json.loads(first["input"])["today"] in second["instructions"]
    assert "Javier" not in second["input"] and "2024" not in second["input"]
    assert "presidente de Estados Unidos" in second["input"]
    assert assistant.current.body == text and assistant.current.url == URL
    assert assistant.current.source_spans == ((0, len(text)),)


def test_direct_answer_uses_the_classification_response_only(assistant, ask):
    (payload,) = ask(ITALIAN, _decision("direct_answer", answer="Grazie."))
    _assert_semantic(payload, ITALIAN)
    (card,) = assistant.history
    assert card == assistant.current and card.body == "Grazie." and card.category == "questions"
    assert len(assistant.limits["demo"][1]) == 1


def test_task_intent_recalls_local_file_and_meeting_without_a_second_request(assistant, ask):
    (payload,) = ask(TODO, _decision("local_recall", "tasks", local_target="tasks"))
    _assert_semantic(payload, TODO)
    (card,) = assistant.history
    assert card.category == "tasks" and "Nacar" in card.body and "Coral" in card.body
    assert not card.context and not card.query


@pytest.mark.parametrize(
    "prefs",
    [
        replace(PREFS, web=False),
        replace(PREFS, requests=1),
        replace(PREFS, city=""),
        replace(PREFS, categories=tuple(c for c in CATEGORIES if c != "weather")),
    ],
    ids=["web-off", "last-slot", "no-city", "weather-off"],
)
def test_temperature_needs_a_permitted_second_request(assistant, ask, prefs):
    (payload,) = ask(
        TEMP, _web("weather", f"clima {prefs.city} temperatura hoy", TEMP), prefs=prefs
    )
    _assert_semantic(payload, TEMP, prefs)
    assert len(assistant.limits["demo"][1]) == 1
    assert all("°" not in c.body and "intent" not in c.body for c in assistant.history)


@pytest.mark.parametrize(
    "prefs",
    [
        replace(PREFS, ai=False),
        replace(PREFS, requests=0),
        replace(PREFS, categories=tuple(c for c in CATEGORIES if c != "questions")),
    ],
)
def test_no_classification_without_ai_question_permission_and_quota(ask, prefs):
    assert not ask(TEMP, _web("weather", f"clima {prefs.city} temperatura hoy", TEMP), prefs=prefs)


@pytest.mark.parametrize(
    "classification",
    [
        _decision("silent", reason="not_helpful"),
        _decision("invented", answer="Inventada."),
        _decision("direct_answer", answer=42),
        _decision("direct_answer", answer=ITALIAN.strip("¿?")),
        dict(_web("search", "consulta", ITALIAN), query="otra búsqueda"),
        "invalid",
    ],
)
def test_no_raw_json_echo_or_unrecognized_route_reaches_the_capsule(assistant, ask, classification):
    (payload,) = ask(ITALIAN, classification)
    _assert_semantic(payload, ITALIAN)
    assert not assistant.history and not assistant.bubble.isVisible()


def test_routed_web_result_still_requires_matching_search_evidence(assistant, ask):
    unverified = "Hoy abre a las 11."
    calls = ask(
        MUSEUM,
        _web("search", MUSEUM.strip("¿?"), MUSEUM),
        web_result=_reply(unverified, citation="https://other.example.org/unrelated"),
    )
    assert len(calls) == 2
    assert all(unverified not in card.body and not card.url for card in assistant.history)


@pytest.mark.parametrize("category", ["questions", "calculation", "conversion"])
def test_temperature_cannot_be_answered_without_search(assistant, ask, category):
    ask(
        TEMP,
        _decision("direct_answer", category, answer="Hoy hay 27 °C."),
        prefs=replace(PREFS, web=False),
    )
    assert not assistant.history


def test_natural_question_keeps_its_commas_but_not_preceding_speech():
    question = "Si tengo poco tiempo, cómo puedo organizar una visita al museo del Prado en Madrid"
    (request,) = Engine().process(f"Comentario anterior, ¿{question}?", PREFS)
    assert request.query == question and request.intent == "classify"
    assert not Engine().process("¿Dónde anotamos la contraseña de la cuenta?", PREFS)


@pytest.mark.parametrize("action", ["pause", "disable", "stop", "project", "context"])
@pytest.mark.parametrize("route", ["web_search", "local_recall"])
def test_cancel_during_evaluation_prevents_routing(assistant, qtbot, monkeypatch, action, route):
    started, release, sent = Event(), Event(), []

    def blocked(payload, prefs, cancelled):
        sent.append(payload.utterance.strip("¿?"))
        started.set()
        release.wait(3)
        if route == "local_recall":
            return semantic.SemanticOutcome(route, local_target="tasks")
        return semantic.decode_outcome(json.dumps(_web("search", MUSEUM, MUSEUM)), payload, prefs)

    monkeypatch.setattr(semantic, "evaluate", blocked)
    monkeypatch.setattr(remote, "_client", lambda: sent.append("network"))
    monkeypatch.setattr(Engine, "recall_intent", lambda *args: sent.append("recall"))
    assistant.prefs = PREFS
    assistant.feed(MUSEUM)
    qtbot.waitUntil(started.is_set)
    job = next(iter(assistant.pending))
    if action == "pause":
        assistant.pause(True)
    elif action == "disable":
        assistant.set_enabled(False)
    elif action == "context":
        assistant.set_context([])
    elif action == "project":
        assistant.set_project("other")
    else:
        assistant.end()
    release.set()
    qtbot.waitUntil(job.done)
    assistant._poll()
    assert not assistant.pending and not assistant.history and sent == [MUSEUM.strip("¿?")]


def test_new_task_state_invalidates_classified_recall(assistant, qtbot, monkeypatch):
    started, release = Event(), Event()

    def recall(target, topic):
        started.set()
        release.wait(3)
        return Engine().recall_intent(target, topic)

    monkeypatch.setattr(assistant.engine, "recall_intent", recall)
    monkeypatch.setattr(
        semantic,
        "evaluate",
        lambda *args: semantic.SemanticOutcome("local_recall", local_target="tasks"),
    )
    monkeypatch.setattr(remote, "_client", lambda: None)
    assistant.prefs = PREFS
    assistant.feed(TODO)
    try:
        qtbot.waitUntil(started.is_set, timeout=1500)
        assert assistant.pending
        job = next(iter(assistant.pending))
        assistant._cancel_tasks()
        assert not assistant.pending
    finally:
        release.set()
    qtbot.waitUntil(job.done)
    assistant._poll()
    assert not assistant.history


def test_direct_repeat_promotes_the_routed_card_until_skipped(assistant, ask, qtbot):
    calls = ask(
        TEMP,
        _web("weather", f"clima {CITY} temperatura hoy", TEMP),
        web_result=_reply("Hoy, 21 °C.", citation=URL),
    )
    first = assistant.current
    assistant._action("close")
    assistant.feed(TEMP)
    qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
    assert first and assistant.current == first
    assistant._action("skip")
    assistant.feed(TEMP)
    qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
    assert not assistant.current and len(calls) == 2


@pytest.mark.parametrize("topic", ["pronóstico", "temperatura"])
def test_reject_current_conditions_for_tomorrow(assistant, ask, topic):
    goal = "¿Cómo va a estar el tiempo mañana?"
    _, query = ask(
        goal,
        _web("weather", f"clima {CITY} {topic} mañana", goal),
        web_result=_reply("Hoy, 21 °C.", citation=URL),
    )
    assert query["input"] == f"clima {CITY} {topic} mañana\nObjetivo: {goal}"
    assert all("21" not in c.body for c in assistant.history)


def test_unpunctuated_and_known_questions_take_different_paths():
    (card,) = Engine().process(MUSEUM.strip("¿?"), PREFS)
    assert card.intent == "classify"
    for question in ("¿Qué pendientes nos quedan?", "¿Va a llover hoy?", "¿Cuánto es 5 por 3?"):
        (card,) = Engine().process(question, PREFS)
        assert not card.intent
