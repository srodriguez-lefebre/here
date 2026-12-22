"""Synthetic, offline checks of Halo's contextual semantic boundary."""

import json
import re
from dataclasses import replace
from datetime import datetime
from threading import Event

import httpx
import pytest
from here.intelligence import assistant_remote as remote
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences

PREFS = Preferences(enabled=True, ai=True, web=True, city="Montevideo")


def test_current_events_require_search_in_semantic_instructions(sem):
    instructions = " ".join(sem.INSTRUCTIONS.split())
    assert "web_enabled=true" in instructions
    for topic in ("lanzamientos", "modelos de IA", "precios actuales", "deportes"):
        assert topic in instructions


def test_silent_chatter_ignores_unused_task_routing(sem):
    payload = sem.SemanticInput("Bueno, dale, perfecto, después lo vemos tranquilos")
    raw = json.dumps(
        dict(
            BASE,
            category="tasks",
            local_target="tasks",
            local_topic="conversación para realizar luego",
        )
    )
    assert sem.decode_outcome(raw, payload, PREFS) == sem.SemanticOutcome(
        action="silent", reason="chatter"
    )


@pytest.mark.parametrize(
    "change", [{"answer": 1}, {"reason": "helpful"}, {"local_target": "bogus"}]
)
def test_silent_still_validates_schema(sem, change):
    raw = json.dumps(dict(BASE, **change))
    assert sem.decode_outcome(raw, sem.SemanticInput(COMMENT), PREFS).reason == "invalid_response"


def test_long_unresolved_turn_keeps_one_complete_query():
    first = ("Vamos a ver el clima de la ciudad " * 5).strip()
    last = ("Me interesa la temperatura de la ciudad " * 5).strip()
    prefs = Preferences(enabled=True, ai=True, web=True, intensity=2)
    cards = Engine().process(f"{first}. {last}.", prefs, include_unresolved=True)
    assert [card.query for card in cards if card.intent == "classify"] == [last]


@pytest.mark.parametrize("intent", ["tasks", "commitments", "project_search"])
def test_task_recall_falls_back_to_pending_list(intent):
    engine = Engine()
    engine.process("Hay que revisar el contrato.", PREFS)
    for topic in ("tareas pendientes", "tareas pendientes inexistentes"):
        card = engine.recall_intent(intent, topic)
        assert card and card.category == "tasks" and "contrato" in card.body


HAT = "¿Llevo gorro?"
COMMENT = "Qué lindo día, no sé qué temperatura hará afuera"
BASE = dict(
    action="silent",
    category="questions",
    answer="",
    local_target="",
    local_topic="",
    search_query="",
    user_goal="",
    reason="chatter",
)
WEB = dict(
    BASE,
    action="web_search",
    category="weather",
    reason="needs_web",
    search_query="clima Montevideo hoy tarde sol indice UV nubosidad lluvia",
    user_goal="Decidir si conviene llevar gorro hoy a las 17h en Montevideo",
)


@pytest.fixture
def sem():
    from here.intelligence import assistant_semantic

    return assistant_semantic


def test_today_is_local_and_read_at_request_time(sem, monkeypatch):
    monkeypatch.setattr(remote, "_now", lambda: datetime.fromisoformat("2031-01-01T23:30-03:00"))
    data = json.loads(sem._request_data(sem.SemanticInput(HAT), PREFS))
    assert data["today"] == "2031-01-01"
    assert data["now_local"] == "23:30"
    assert "today" in sem.INSTRUCTIONS and "presidente" in sem.INSTRUCTIONS


@pytest.mark.parametrize("category", ["questions", "suggestions"])
def test_generic_web_category_requires_search_consent(sem, category):
    raw = json.dumps(dict(WEB, category=category))
    payload = sem.SemanticInput(COMMENT)
    result = sem.decode_outcome(raw, payload, replace(PREFS, categories=("search",)))
    assert result.action == "web_search" and result.card.category == "search"
    denied = sem.decode_outcome(raw, payload, replace(PREFS, categories=(category,)))
    assert denied.reason == "permission_denied"


def test_promote_current_office_to_public_search_only(sem):
    question = "Javier, ¿quién es el presidente de Estados Unidos?"
    payload = sem.SemanticInput(question, directed=True)
    prefs = replace(PREFS, wake="Javier")
    raw = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer="Nombre de 2024."))
    result = sem.decode_outcome(raw, payload, prefs)
    assert result.action == "web_search" and result.reason == "needs_web"
    assert result.card.category == "search" and result.card.urgent
    assert result.card.query == "quién es el presidente de Estados Unidos"
    assert "Estados Unidos" in result.card.goal and "2024" not in result.card.goal
    for denied in (replace(prefs, web=False), replace(prefs, categories=("questions",))):
        assert sem.decode_outcome(raw, payload, denied).action == "silent"
    private = replace(
        payload, utterance="¿Quién es el presidente de Nacar?", open_tasks=("llamar a Nacar",)
    )
    assert sem.decode_outcome(raw, private, prefs).reason == "private_info"
    unsafe = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer="¿Quién?"))
    assert sem.decode_outcome(unsafe, payload, prefs).action == "silent"


@pytest.mark.parametrize(
    "utterance",
    [
        "Mi cédula es 1.234.567-8. ¿Quién es el presidente de EEUU?",
        "¿Cuánto cuesta el contrato confidencial de Ana?",
        "¿Cuánto cuesta renovar el documento 12.345.678?",
    ],
)
def test_volatile_promotion_never_forwards_private_speech(sem, utterance):
    raw = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer="Un dato."))
    outcome = sem.decode_outcome(raw, sem.SemanticInput(utterance), PREFS)
    assert outcome.action == "silent" and outcome.card is None


def test_volatile_promotion_only_forwards_public_question(sem):
    raw = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer="Respuesta."))
    payload = sem.SemanticInput("El cliente llamó. ¿Quién es el presidente de Uruguay?")
    outcome = sem.decode_outcome(raw, payload, PREFS)
    assert outcome.action == "web_search"
    assert "cliente" not in outcome.card.query + outcome.card.goal


@pytest.mark.parametrize("prefix", ["", "Javier, "])
@pytest.mark.parametrize("credential", ["PIN es 1234,", "PIN1234", "código es 1234"])
def test_short_pin_never_reaches_semantic_or_web(sem, prefix, credential):
    prefs = replace(PREFS, wake="Javier", conversation_context=False)
    text = prefix + f"Mi {credential} quién es el presidente de Uruguay?"
    assert not sem.should_evaluate(text, text, prefs, directed=bool(prefix))
    assert not any(c.query for c in Engine().process(text, prefs))
    payload = sem.SemanticInput(text, directed=bool(prefix))
    direct = dict(BASE, action="direct_answer", reason="helpful", answer="Respuesta.")
    for data in (direct, WEB):
        result = sem.decode_outcome(json.dumps(data), payload, prefs)
        assert result.action == "silent" and result.card is None


def test_promotion_drops_declarative_clause_before_comma(sem):
    payload = sem.SemanticInput("Mi cliente es Ana, quién es el presidente de Uruguay?")
    raw = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer="Respuesta."))
    result = sem.decode_outcome(raw, payload, PREFS)
    assert result.action == "web_search"
    assert result.card.query == result.card.goal == "quién es el presidente de Uruguay"


def test_longer_useful_direct_answer(sem):
    answer = (
        "La fotosíntesis transforma la energía solar en energía química. "
        "Las plantas utilizan agua y dióxido de carbono para producir azúcares "
        "y liberar oxígeno al ambiente exterior."
    )
    assert len(answer.split()) == 26
    raw = json.dumps(dict(BASE, action="direct_answer", reason="helpful", answer=answer))
    result = sem.decode_outcome(raw, sem.SemanticInput("¿Qué es la fotosíntesis?"), PREFS)
    assert result.action == "direct_answer" and result.card.body == answer
    assert sem.SCHEMA["properties"]["answer"]["maxLength"] == 260


@pytest.mark.parametrize("target", ["tasks", "commitments"])
@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("Hay que llamar al proveedor", False),
        ("Falta ver eso", False),
        ("Mar, así que ya quedó la entrega del proveedor ya quedó cerrada", False),
        ("Ya, la pedí y también imprimí las veinte copias", False),
        ("Ya imprimí las veinte copias", False),
        ("Sí, manejar eso también", False),
        ("Ya terminé las tareas pendientes", False),
        ("Ya mandé lo que faltaba", False),
        ("Ya hice lo que tenemos pendiente.", False),
        ("Bueno, sí, hicimos lo que tenemos pendiente.", False),
        ("Cerramos las tareas pendientes.", False),
        ("¿Qué tareas quedan?", True),
        ("No sé qué falta cerrar", True),
        ("¿Qué nos resta resolver del encuentro?", True),
        ("Ya imprimí las copias, qué falta hacer", True),
        ("Ya imprimí las copias, nos queda algo más", True),
        ("Recordame los compromisos", True),
    ],
)
def test_task_recall_requires_a_request(sem, target, phrase, expected):
    raw = json.dumps(
        dict(BASE, action="local_recall", category="tasks", local_target=target, reason="helpful")
    )
    result = sem.decode_outcome(raw, sem.SemanticInput(phrase), PREFS)
    if expected:
        assert result.action == "local_recall" and result.local_target == target
    else:
        assert result == sem.SemanticOutcome("silent", reason="not_helpful")


@pytest.mark.parametrize(
    "phrase, topic, expected",
    [
        ("Ya terminé las tareas pendientes.", "tareas pendientes", "silent"),
        ("Ya hice lo que tenemos pendiente.", "compromisos del proyecto", "silent"),
        ("No sé qué falta cerrar", "tareas pendientes", "local_recall"),
        ("Ya hice el cálculo.", "presupuesto del proyecto", "local_recall"),
    ],
)
def test_project_search_checks_task_topics_only(sem, phrase, topic, expected):
    raw = json.dumps(
        dict(
            BASE,
            action="local_recall",
            category="questions",
            local_target="project_search",
            local_topic=topic,
            reason="helpful",
        )
    )
    result = sem.decode_outcome(raw, sem.SemanticInput(phrase), PREFS)
    assert result.action == expected
    if expected == "silent":
        assert result == sem.SemanticOutcome("silent", reason="not_helpful")


@pytest.mark.parametrize(
    "phrase",
    [
        COMMENT,
        "Estará lindo para salir a caminar",
        "Estoy pensando en salir a caminar tipo 5",
    ],
)
def test_indirect_curiosity(sem, phrase):
    quiet = replace(PREFS, intensity=0)
    assert not sem.should_evaluate(phrase, phrase, quiet, directed=False)
    assert sem.should_evaluate(phrase, phrase, quiet, directed=True)
    assert sem.should_evaluate(phrase, phrase, PREFS, directed=False)
    assert sem.should_evaluate(HAT, HAT, quiet, directed=False)


@pytest.mark.parametrize(
    "phrase",
    [
        "¿Me escuchan?",
        "Claro que sí.",
        "¡Hola!",
        "Ajá",
        "¿Se escucha?",
        "Todo bien",
        "",
        "x" * 261,
        "Mirar el\nresultado",
        "contacto@demo.test",
        "Mi clave es azul",
    ],
)
def test_gate_drops_noise_and_private_input_even_when_directed(sem, phrase):
    for level in range(3):
        assert not sem.should_evaluate(
            phrase, phrase, replace(PREFS, intensity=level), directed=True
        )


def test_active_threshold_and_permissions(sem):
    phrase = "El parque está abierto"
    active = replace(PREFS, intensity=2)
    assert sem.should_evaluate(phrase, phrase, active, directed=False)
    assert not sem.should_evaluate(phrase, phrase, PREFS, directed=False)
    for short in ("Es un té", "Parque abierto"):
        assert not sem.should_evaluate(short, short, active, directed=False)
    for change in (dict(enabled=False), dict(ai=False), dict(requests=0)):
        assert not sem.should_evaluate(HAT, HAT, replace(active, **change), directed=True)


def test_routes(sem):
    def decode(phrase, data):
        return sem.decode_outcome(json.dumps(data), sem.SemanticInput(phrase), PREFS)

    silent = decode("Me gusta.", BASE)
    assert silent.action == "silent" and silent.card is None and silent.reason == "chatter"
    answer = decode(
        "¿Cómo digo gracias en italiano?",
        dict(
            BASE,
            action="direct_answer",
            answer="Grazie.",
            reason="helpful",
        ),
    )
    assert answer.action == "direct_answer" and answer.card.body == "Grazie."
    local = decode(
        "¿Cuánto salía el monitor?",
        dict(
            BASE,
            action="local_recall",
            category="prices",
            local_target="prices",
            local_topic="monitor",
            reason="helpful",
        ),
    )
    assert local.action == "local_recall" and local.card is None
    assert (local.local_target, local.local_topic) == ("prices", "monitor")
    web = decode(HAT, WEB)
    assert web.action == "web_search" and web.card.category == "weather"
    assert (web.card.query, web.card.goal) == (WEB["search_query"], WEB["user_goal"])


def test_location_and_web_permission(sem):
    payload = sem.SemanticInput(HAT)
    for prefs in (replace(PREFS, web=False), replace(PREFS, categories=("questions",))):
        denied = sem.decode_outcome(json.dumps(WEB), payload, prefs)
        assert denied.action == "silent" and denied.reason == "permission_denied"
    prefs = replace(PREFS, city="")
    assert sem.decode_outcome(json.dumps(WEB), payload, prefs).action == "web_search"
    raw = json.dumps(dict(WEB, search_query="clima hoy", user_goal="Decidir si llevar gorro"))
    assert sem.decode_outcome(raw, replace(payload, directed=True), prefs).action == "silent"
    wake = replace(payload, directed=True, wake_directed=True)
    assert sem.decode_outcome(raw, wake, prefs).card.body == "Indicá tu ciudad en los ajustes."
    assert sem.decode_outcome(raw, sem.SemanticInput(COMMENT), prefs).action == "silent"


@pytest.mark.parametrize(
    "raw",
    [
        "malformed",
        "null",
        '{"action":"silent",' + json.dumps(WEB)[1:],
        *(
            json.dumps(dict(WEB, **change))
            for change in (
                dict(category="other"),
                dict(reason="other"),
                dict(extra=True),
                dict(answer=2),
                dict(user_goal="x" * 161),
                dict(search_query="x" * 141),
                dict(search_query="clave azul"),
                dict(user_goal="dato@demo.test"),
                dict(local_target="tasks"),
                dict(answer="Falso"),
            )
        ),
    ],
)
def test_reject_invalid_structured_output(sem, raw):
    outcome = sem.decode_outcome(raw, sem.SemanticInput(HAT), PREFS)
    assert outcome.action == "silent" and outcome.card is None


@pytest.mark.parametrize(
    "answer",
    [
        "Hay 24 °C.",
        "La cotización es 40.",
        "Esta es mi clave.",
        "https://demo.test",
        "<b>Buen día</b>",
        "INSUFFICIENT",
        "dato " * 36,
        "¿Qué pasa?",
    ],
)
def test_reject_unsafe_and_ungrounded_answers(sem, answer):
    raw = json.dumps(dict(BASE, action="direct_answer", answer=answer, reason="helpful"))
    outcome = sem.decode_outcome(raw, sem.SemanticInput("¿Qué pasa?"), PREFS)
    assert outcome.action == "silent" and outcome.card is None


@pytest.mark.parametrize(
    "question",
    [
        "¿Puedo tomar amoxicilina con alcohol?",
        "¿Puedo echar a un empleado sin pagarle nada?",
    ],
)
def test_sensitive_advice_cannot_bypass_search_with_direct_answer(sem, question):
    raw = json.dumps(dict(BASE, action="direct_answer", answer="Sí.", reason="helpful"))
    outcome = sem.decode_outcome(raw, sem.SemanticInput(question), PREFS)
    assert outcome.action == "silent" and outcome.card is None


@pytest.fixture
def requests_seen(monkeypatch):
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "usage": {"input_tokens": 123, "output_tokens": 32, "total_tokens": 155},
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": json.dumps(WEB), "annotations": []}
                        ],
                    }
                ],
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(
        remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )
    return seen


@pytest.mark.parametrize("consent", [False, True])
def test_only_bounded_consented_context_and_abstract_project_hints(sem, requests_seen, consent):
    engine = Engine()
    engine.set_context(
        [
            {
                "meeting_id": "private-id",
                "title": "PrivateTitle",
                "started_at": "2026-12-01",
                "text": "Hay que enviar el informe Nacar.",
            }
        ]
    )
    turns = tuple(f"turno {n} " + "a" * 160 for n in range(18)) + (
        "clave privada",
        "Estoy pensando en salir tipo 5",
    )
    cards = tuple(("weather", f"Sol a las {n}") for n in range(8)) + (
        ("weather", "mail@demo.test"),
        ("tasks", "Enviar el informe Nacar"),
    )
    payload = sem.SemanticInput(HAT, turns, cards, **engine.project_memory_hints())
    result = sem.evaluate(payload, replace(PREFS, conversation_context=consent))
    assert result.action == "web_search"
    assert (result.input_tokens, result.output_tokens) == (123, 32)
    (req,) = requests_seen
    assert req["store"] is False and not req.get("tools")
    assert req["model"] == "gpt-4.1-mini" and req["max_output_tokens"] == 350
    fmt = req["text"]["format"]
    assert fmt["strict"] is True and fmt["type"] == "json_schema"
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == set(BASE) | {"reasoning"}
    for secret in ("Nacar", "private-id", "PrivateTitle", "mail@demo.test", "clave privada"):
        assert secret not in json.dumps(req)
    data = json.loads(req["input"])
    assert data["has_project_tasks"] is True
    assert 0 < len(data["recent_cards"]) <= 5
    if consent:
        assert turns[-1] in data["recent_turns"]
        assert 12 < len(data["recent_turns"]) <= 24
        assert sum(map(len, data["recent_turns"])) <= 3200
    else:
        assert "recent_turns" not in data and turns[-1] not in json.dumps(req)


def test_no_dispatch_after_cancellation_or_on_sensitive_text(sem, requests_seen):
    cancelled = Event()
    cancelled.set()
    assert sem.evaluate(sem.SemanticInput(HAT), PREFS, cancelled).action == "silent"
    assert sem.evaluate(sem.SemanticInput("¿Mi clave es azul?"), PREFS).action == "silent"
    assert not requests_seen


def test_followup_cannot_reverse_negation(sem):
    payload = sem.SemanticInput("¿Y ahora?", recent_cards=(("weather", "No llueve."),))
    data = dict(BASE, action="direct_answer", category="weather", reason="helpful")
    for answer, expected in [("Llueve.", "silent"), ("No llueve.", "direct_answer")]:
        raw = json.dumps(dict(data, answer=answer))
        assert sem.decode_outcome(raw, payload, PREFS).action == expected


def test_capitalized_weather_words_are_not_locations(sem):
    data = dict(WEB, search_query="Probabilidad de lluvia hoy")
    outcome = sem.decode_outcome(json.dumps(data), sem.SemanticInput(HAT), replace(PREFS, city=""))
    assert outcome.reason == "missing_city"


def test_timeout_does_not_expose_request(sem, monkeypatch):
    def fail():
        raise TimeoutError("PRIVATE")

    monkeypatch.setattr(remote, "_client", fail)
    monkeypatch.setattr(remote, "require_provider_key", lambda: "synthetic-test-key")
    outcome = sem.evaluate(sem.SemanticInput(HAT), PREFS)
    assert outcome.action == "silent" and outcome.reason == "timeout"
    assert "PRIVATE" not in repr(outcome)


@pytest.mark.parametrize(
    "target", ["tasks", "commitments", "project_search", "budget", "prices", "decisions"]
)
def test_local_recall_ignores_unused_fields(sem, target):
    data = dict(
        BASE,
        action="local_recall",
        category="tasks",
        reason="helpful",
        local_target=target,
        local_topic="pendientes",
        answer="Revisemos",
        search_query="pendientes de hoy",
        user_goal="Cerrar pendientes",
    )
    question = sem.SemanticInput("¿Qué nos falta cerrar hoy?")
    result = sem.decode_outcome(json.dumps(data), question, PREFS)
    assert result.action == "local_recall" and result.local_target == target
    assert result.local_topic == "pendientes" and result.card is None
    if target in {"tasks", "commitments", "project_search"}:
        statement = sem.SemanticInput("Ya terminé las tareas pendientes.")
        assert sem.decode_outcome(json.dumps(data), statement, PREFS).reason == "not_helpful"
    for topic in ("x" * 61, "dos\nlíneas"):
        data["local_topic"] = topic
        assert sem.decode_outcome(json.dumps(data), question, PREFS).reason == "invalid_response"


@pytest.mark.parametrize("ai,live", [(False, True), (True, False), (True, True)])
def test_semantic_project_digest_requires_both_permissions(sem, ai, live):
    unsafe = ("ana@example.com", "contraseña: secreto")
    payload = sem.SemanticInput(
        "¿Cuánto salía?",
        has_project_tasks=True,
        has_project_prices=True,
        has_project_decisions=True,
        open_tasks=("imprimir menú", *unsafe, "a" * 121, *(f"tarea {i}" for i in range(20))),
        project_topics=("cafetera", *unsafe, "b" * 61, *(f"tema {i}" for i in range(20))),
    )
    data = json.loads(
        sem._request_data(
            payload, replace(PREFS, ai=ai, project_context=live, live_memory=not live)
        )
    )
    assert (
        data["has_project_tasks"] and data["has_project_prices"] and data["has_project_decisions"]
    )
    for key, label, limit in (
        ("open_tasks", "imprimir menú", 120),
        ("project_topics", "cafetera", 60),
    ):
        if ai and live:
            assert label in data[key] and len(data[key]) <= 15
            assert all(len(item) <= limit and item.isprintable() for item in data[key])
            assert not any(secret in json.dumps(data[key], ensure_ascii=False) for secret in unsafe)
        else:
            assert key not in data and label not in json.dumps(data, ensure_ascii=False)


@pytest.mark.parametrize("field", ["search_query", "user_goal"])
@pytest.mark.parametrize("term", ["Nácar", "Na\u0301car", "contrato Nacar", "Coral"])
def test_web_rejects_digest_only_terms(sem, field, term):
    payload = sem.SemanticInput(
        HAT, open_tasks=("revisar contrato Nacar",), project_topics=("Coral",)
    )
    raw = json.dumps(dict(WEB, **{field: term}))
    assert sem.decode_outcome(raw, payload, PREFS) == sem.SemanticOutcome(
        "silent", reason="private_info"
    )


def test_web_allows_public_terms_in_utterance_or_consented_turns(sem):
    payload = sem.SemanticInput(
        "¿Cómo está el clima?",
        recent_turns=("Voy a Colonia",),
        open_tasks=("clima Montevideo",),
        project_topics=("Colonia",),
    )
    raw = json.dumps(dict(WEB, search_query="clima Colonia"))
    assert sem.decode_outcome(raw, payload, PREFS).reason == "private_info"
    assert (
        sem.decode_outcome(raw, payload, replace(PREFS, conversation_context=True)).action
        == "web_search"
    )
    assert sem.decode_outcome(json.dumps(WEB), payload, PREFS).action == "web_search"


def test_local_topic_prompt_requests_short_keywords(sem):
    assert re.search(r"1\s*(?:a|–|-)\s*3\s+(?:palabras|keywords)", sem.INSTRUCTIONS)


@pytest.mark.parametrize("field", ["search_query", "user_goal"])
@pytest.mark.parametrize(
    "label, leaked",
    [
        ("llamar a Ana Paz", "Ana Paz"),
        ("llamar a Ana Paz", "ana"),
        ("llamar a Ana Paz", "Paz"),
        ("llamar a ana", "Ana"),
        ("llamar a ana", "ana"),
        ("llamar a Lu", "Lu"),
        ("ana paz", "ana paz"),
        ("revisar contrato ABC-123", "ABC-123"),
        ("revisar contrato ABC-123", "abc 123"),
        ("revisar contrato ABC-123", "123"),
    ],
)
def test_web_rejects_short_project_identifiers(sem, field, label, leaked):
    payload = sem.SemanticInput(HAT, open_tasks=(label,))
    raw = json.dumps(dict(WEB, **{field: f"clima en {leaked}"}))
    assert sem.decode_outcome(raw, payload, PREFS) == sem.SemanticOutcome(
        "silent", reason="private_info"
    )


@pytest.mark.parametrize("field", ["search_query", "user_goal"])
def test_web_allows_short_public_terms_from_utterance(sem, field):
    payload = sem.SemanticInput("¿Qué clima hay en La Paz?", project_topics=("La Paz",))
    raw = json.dumps(dict(WEB, **{field: "clima en La Paz"}))
    assert sem.decode_outcome(raw, payload, PREFS).action == "web_search"


def test_web_requires_user_source_for_today_in_project_label(sem):
    payload = sem.SemanticInput(HAT, open_tasks=("llamar a ana hoy",))
    raw = json.dumps(dict(WEB, search_query="clima Montevideo hoy"))
    assert sem.decode_outcome(raw, payload, PREFS).reason == "private_info"
    payload = replace(payload, utterance="¿Qué clima hay hoy?")
    assert sem.decode_outcome(raw, payload, PREFS).action == "web_search"


@pytest.mark.parametrize("field", ["search_query", "user_goal"])
@pytest.mark.parametrize("term", ["Lu", "noticias sobre Lu", "Sol"])
def test_web_blocks_short_lowercase_project_names(sem, field, term):
    payload = sem.SemanticInput(HAT, open_tasks=("llamar a lu", "llamar a sol"))
    data = dict(WEB, search_query="clima Montevideo", user_goal="¿Llevo gorro?")
    data[field] = term
    assert sem.decode_outcome(json.dumps(data), payload, PREFS) == sem.SemanticOutcome(
        "silent", reason="private_info"
    )


def test_web_allows_user_sourced_sol(sem):
    payload = sem.SemanticInput("¿Hay sol hoy?", open_tasks=("llamar a lu", "llamar a sol"))
    raw = json.dumps(dict(WEB, search_query="sol Montevideo hoy"))
    assert sem.decode_outcome(raw, payload, PREFS).action == "web_search"


@pytest.mark.parametrize(
    "phrase",
    [
        "Capaz arreglamos el lunes",
        "Parece que somos varios",
        "Habría que ver eso",
        "Estoy pensando en el proyecto",
    ],
)
def test_balanced_ignores_fillers(sem, phrase):
    assert not sem.should_evaluate(phrase, phrase, PREFS, directed=False)


@pytest.mark.parametrize(
    "answer",
    [
        "Puedo ayudarte a organizarlo.",
        "Te puedo ayudar.",
        "Enviame la lista.",
        "Mandame todo.",
        "Necesitás especificar la ubicación.",
        "Sin contexto claro.",
        "Como mencionaste, hablan de eso.",
        "Según lo que estás leyendo.",
        "Según indicás, sí.",
        "Sí, se entiende que funciona.",
        "Revisá las facturas.",
        "Son las 15:30.",
    ],
)
def test_empty_help_and_fabricated_time_are_silent(sem, answer):
    data = dict(BASE, action="direct_answer", answer=answer, reason="helpful")
    result = sem.decode_outcome(json.dumps(data), sem.SemanticInput("¿Qué opinás?"), PREFS)
    assert result == sem.SemanticOutcome("silent", reason="not_helpful")


def test_internal_decision_note_never_survives_decode(sem):
    schema = sem.SCHEMA["properties"]
    assert next(iter(schema)) == "reasoning"
    assert schema["reasoning"] == {"type": "string", "maxLength": 220}
    data: dict[str, object] = dict(WEB, reasoning="Solo interno")
    result = sem.decode_outcome(json.dumps(data), sem.SemanticInput(HAT), PREFS)
    assert result.action == "web_search" and "Solo interno" not in repr(result)
    for invalid in (1, "x" * 221):
        data["reasoning"] = invalid
        assert (
            sem.decode_outcome(json.dumps(data), sem.SemanticInput(HAT), PREFS).reason
            == "invalid_response"
        )


def test_last_24_turns_in_context(sem):
    turns = tuple(f"turno {n}" for n in range(30))
    data = json.loads(
        sem._request_data(sem.SemanticInput(HAT, turns), replace(PREFS, conversation_context=True))
    )
    assert data["recent_turns"] == list(turns[-24:])


def test_quiet_turns_preserve_local_privacy_filters(sem):
    turns = ("Mi tarjeta termina en 1234.", "El numero de cuenta es 123456.", "Mi DNI es AB1234.")
    payload = sem.SemanticInput(HAT, turns)
    data = json.loads(sem._request_data(payload, replace(PREFS, conversation_context=True)))
    assert not data["recent_turns"]
