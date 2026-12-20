"""Exercise question routing through Qt and a synthetic Responses transport."""

import json
from dataclasses import replace
from threading import Event

import httpx
import pytest
from here.intelligence import assistant_remote as remote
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


def _reply(text, *, citation=None):
    output, annotations = [], []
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
    calls, replies = [], []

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


def _assert_classifier(payload, question):
    assert payload["input"] == question.strip("¿?")
    assert CITY not in json.dumps(payload, ensure_ascii=False)
    assert not payload.get("tools") and not payload.get("previous_response_id")
    fmt = payload["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == {"intent", "answer"}


@pytest.mark.parametrize(
    ("question", "intent", "category", "query", "answer"),
    [
        (TEMP, "temperature", "weather", f"clima {CITY} temperatura hoy", "Hoy, 21 °C."),
        (MUSEUM, "search", "search", MUSEUM.strip("¿?"), "Hoy abre a las 10."),
    ],
)
def test_routed_web_lookup_spends_two_requests_and_one_card(
    assistant, ask, question, intent, category, query, answer
):
    first, second = ask(
        question, {"intent": intent, "answer": ""}, web_result=_reply(answer, citation=URL)
    )
    _assert_classifier(first, question)
    assert second["input"] == query
    assert second["tools"] == [{"type": "web_search"}] and second["max_tool_calls"] == 1
    assert second["include"] == ["web_search_call.action.sources"]
    shown, requests = assistant.limits["demo"]
    assert len(shown) == 1 and len(requests) == 2
    (card,) = assistant.history
    assert card == assistant.current and card.category == category
    assert card.body == answer and card.url == URL
    assert assistant.bubble.isVisible() and answer in assistant.bubble.content.text()


def test_direct_answer_uses_the_classification_response_only(assistant, ask):
    (payload,) = ask(ITALIAN, {"intent": "answer", "answer": "Grazie."})
    _assert_classifier(payload, ITALIAN)
    (card,) = assistant.history
    assert card == assistant.current and card.body == "Grazie." and card.category == "questions"
    assert len(assistant.limits["demo"][1]) == 1


def test_task_intent_recalls_local_file_and_meeting_without_a_second_request(assistant, ask):
    (payload,) = ask(TODO, {"intent": "tasks", "answer": ""})
    _assert_classifier(payload, TODO)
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
    (payload,) = ask(TEMP, {"intent": "temperature", "answer": ""}, prefs=prefs)
    _assert_classifier(payload, TEMP)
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
    assert not ask(TEMP, {"intent": "temperature", "answer": ""}, prefs=prefs)


@pytest.mark.parametrize(
    "classification",
    [
        {"intent": "none", "answer": ""},
        {"intent": "invented", "answer": "Inventada."},
        {"intent": "answer", "answer": 42},
        {"intent": "answer", "answer": ITALIAN},
        {"intent": "search", "answer": "", "query": "otra búsqueda"},
        "invalid",
    ],
)
def test_no_raw_json_echo_or_unrecognized_route_reaches_the_capsule(assistant, ask, classification):
    (payload,) = ask(ITALIAN, classification)
    _assert_classifier(payload, ITALIAN)
    assert not assistant.history and not assistant.bubble.isVisible()


def test_routed_web_result_still_requires_matching_search_evidence(assistant, ask):
    unverified = "Hoy abre a las 11."
    calls = ask(
        MUSEUM,
        {"intent": "search", "answer": ""},
        web_result=_reply(unverified, citation="https://other.example.org/unrelated"),
    )
    assert len(calls) == 2
    assert all(unverified not in card.body and not card.url for card in assistant.history)


@pytest.mark.parametrize("intent", ["answer", "calculation", "conversion"])
def test_temperature_cannot_be_answered_without_search(assistant, ask, intent):
    ask(TEMP, {"intent": intent, "answer": "Hoy hay 27 °C."}, prefs=replace(PREFS, web=False))
    assert not assistant.history


def test_natural_question_keeps_its_commas_but_not_preceding_speech():
    question = "Si tengo poco tiempo, cómo puedo organizar una visita al museo del Prado en Madrid"
    (request,) = Engine().process(f"Comentario anterior, ¿{question}?", PREFS)
    assert request.query == question and request.intent == "classify"
    assert not Engine().process("¿Dónde anotamos la contraseña de la cuenta?", PREFS)


@pytest.mark.parametrize("action", ["pause", "disable", "stop"])
def test_cancel_during_classification_prevents_web(assistant, qtbot, monkeypatch, action):
    started, release, sent = Event(), Event(), []

    def blocked(card, prefs, cancelled):
        sent.append(card.category)
        started.set()
        release.wait(3)
        return replace(card, intent="web", category="search")

    monkeypatch.setattr("here.ui.assistant_halo._lookup", blocked)
    assistant.prefs = PREFS
    assistant.feed(MUSEUM)
    qtbot.waitUntil(started.is_set)
    job = next(iter(assistant.pending))
    if action == "pause":
        assistant.pause(True)
    elif action == "disable":
        assistant.set_enabled(False)
    else:
        assistant.end()
    release.set()
    qtbot.waitUntil(job.done)
    assistant._poll()
    assert not assistant.pending and not assistant.history and sent == ["questions"]


def test_new_task_state_invalidates_classified_recall(assistant):
    assistant.prefs = PREFS
    (question,) = Engine().process(TODO, PREFS)
    assistant._route(replace(question, intent="tasks"))
    assert assistant.pending
    assistant._cancel_tasks()
    assert not assistant.pending


def test_direct_repeat_promotes_the_routed_card_until_skipped(assistant, ask, qtbot):
    calls = ask(
        TEMP,
        {"intent": "temperature", "answer": ""},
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


@pytest.mark.parametrize("intent", ["weather", "temperature"])
def test_reject_current_conditions_for_tomorrow(assistant, ask, intent):
    _, query = ask(
        "¿Cómo va a estar el tiempo mañana?",
        {"intent": intent, "answer": ""},
        web_result=_reply("Hoy, 21 °C.", citation=URL),
    )
    assert "mañana" in query["instructions"]
    assert all("21" not in c.body for c in assistant.history)


def test_unpunctuated_and_known_questions_take_different_paths():
    (card,) = Engine().process(MUSEUM.strip("¿?"), PREFS)
    assert card.intent == "classify"
    for question in ("¿Qué pendientes nos quedan?", "¿Va a llover hoy?", "¿Cuánto es 5 por 3?"):
        (card,) = Engine().process(question, PREFS)
        assert not card.intent
