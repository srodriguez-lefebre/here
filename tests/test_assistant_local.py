import json
from dataclasses import asdict
from datetime import date, timedelta

import pytest
from here.intelligence.assistant_local import Engine, is_urgent
from here.intelligence.assistant_settings import read_preferences
from here.intelligence.assistant_types import Preferences

P = Preferences(enabled=True, city="Rosario", web=True)


def test_safe_numbers():
    engine = Engine()
    assert "14" in engine.process("¿Cuánto es 2 + 3 * 4?", P)[0].body
    assert "25" in engine.process("10 por ciento de 250", P)[0].body
    assert "2500" in engine.process("2,5 kilómetros a metros", P)[0].body
    for expr in ("1 / 0", "3**9", "__import__('sys')", "1 + 3 ** 5", "30/02/2027"):
        assert not engine.process(expr, P)


def test_date_and_address():
    assert (
        str((date.today() + timedelta(days=3)).strftime("%d/%m/%Y"))
        in Engine().process("en 3 días", P)[0].body
    )
    assert is_urgent("Che, Jir, ¿qué hora es?", P)
    assert is_urgent("Here, averiguame esto", P)
    assert is_urgent("Cuánto cuesta", P)
    assert not is_urgent("Halo, ayudame", P)
    assert not is_urgent("Here, ayudame", Preferences(wake="Luna"))
    assert is_urgent("Che Luna", Preferences(wake="Luna"))


def test_project_context():
    engine = Engine()
    quote = "El monitor cuesta 150 USD por unidad."
    engine.set_context([dict(meeting_id="m", title="Ventas", text=quote, started_at="2026")])
    for other in (
        "El mouse cuesta 100 USD por unidad",
        "El monitor cuesta 100 EUR por unidad",
        "El monitor cuesta 100 USD por mes",
        "El monitor cuesta 150 USD por unidad",
    ):
        assert not engine.process(other, P)
    card = engine.process("El monitor cuesta 180 USD por unidad", P)[0]
    assert card.quote == quote
    assert card.meeting_id == "m"


@pytest.mark.parametrize("lead", ["Bueno, ahora", "Sí, ahora", "Eh, entonces"])
def test_conversational_price_change_uses_prior_quote_without_a_lookup(lead):
    engine = Engine()
    quote = "La impresora cuesta 140 pesos."
    engine.set_context([dict(meeting_id="q", title="Cotización", text=quote, started_at="2026")])
    for uncertain in (
        "Bueno, antes la impresora estaba a 160 pesos.",
        "Ayer la impresora costaba 160 pesos.",
        "Bueno, quizás la impresora está a 160 pesos.",
        "¿La impresora está a 160 pesos?",
    ):
        assert not any(c.category == "prices" for c in engine.process(uncertain, P))
    cards = engine.process(f"{lead} la impresora está a doscientos pesos.", P)
    assert cards and all(not c.query for c in cards)
    (price,) = [c for c in cards if c.category == "prices"]
    assert price.meeting_id == "q" and price.quote == quote
    assert "140" in price.body and "200" in price.body


@pytest.mark.parametrize(
    ("prompt", "expected", "answer"),
    [
        ("No me acuerdo cuándo era la instalación", "date", "jueves"),
        ("Eh, no recuerdo cuándo, cuánto era el anticipo", "amount", "230"),
        ("No, no me acuerdo cuándo, cuánto era el anticipo.", "amount", "230"),
        ("¿Cuándo es la instalación?", "date", "jueves"),
    ],
)
def test_conversational_project_recall_prefers_decisions_to_later_tasks(prompt, expected, answer):
    engine = Engine()
    evidence = {
        "amount": "Acordamos que el anticipo es de 230 pesos.",
        "date": "Decidimos que la instalación es el jueves.",
        "task": "Queda pendiente preparar el material para la instalación el martes.",
    }
    engine.set_context(
        [
            dict(meeting_id=mid, title="Taller", text=text, started_at=f"2026-06-0{i}")
            for i, (mid, text) in enumerate(evidence.items(), start=1)
        ]
    )
    cards = engine.process(prompt, Preferences(enabled=True, web=True, ai=True))
    assert cards and all(not c.query for c in cards)
    (recall,) = cards
    assert recall.meeting_id == expected and recall.quote == evidence[expected]
    assert answer in recall.body.casefold() and "martes" not in recall.body.casefold()


def test_minimized_web():
    engine = Engine()
    assert engine.process("Qué lindo día, voy a salir", P)[0].query == "clima Rosario"
    assert engine.process("¿Qué es un átomo?", P)[0].query == "átomo"
    assert not any(c.query for c in engine.process("Here, buscá foo@example.com", P))
    assert (
        engine.process("Here, buscá energía solar. Cuenta secreta", P)[0].query == "energía solar"
    )


def test_grouping():
    engine = Engine()
    for i in range(5):
        assert not engine.process(f"Hay que llamar al cliente {i}.", P)
    (card,) = engine.process("¿Qué pendientes quedan?", P)
    assert card.category == "tasks"
    assert card.body.count("cliente") == 5
    assert engine.process("Decidimos cambiar el horario.", P)[0].category == "decisions"


def test_live_evidence_reset_and_questions():
    engine = Engine()
    quote = "Decidimos comprar aluminio."
    engine.set_context([dict(meeting_id="m", title="Metales", text=quote, started_at="2026")])
    first = "El monitor cuesta USD 100."
    changed = "El monitor vale 120 dólares."
    assert engine.process(first, P) == []
    assert engine.process(changed, P)[0].quote == first
    engine.reset()
    assert engine.process(changed, P) == []
    card = engine.process("¿Qué decidimos sobre aluminio?", P)[0]
    assert card.quote == quote
    assert not card.query


@pytest.mark.parametrize("interruption", [None, "forget", "unrelated", "timeout"])
def test_passive_concept_across_adjacent_confirmed_fragments(monkeypatch, interruption):
    clock = 100.0
    monkeypatch.setattr("here.intelligence.assistant_local.monotonic", lambda: clock, raising=False)
    engine = Engine()
    assert not engine.process("Sí, pero para seguir trabajando hay que saber cuál es la", P)
    if interruption == "forget":
        engine.forget_prompt()
    elif interruption == "unrelated":
        assert not engine.process("Ayer pintamos la puerta del taller.", P)
    elif interruption == "timeout":
        clock += 6.0

    cards = engine.process("Composition del agua a nivel químico", P)
    if interruption:
        assert not cards
    else:
        (hint,) = cards
        assert hint.category == "concepts" and not hint.urgent
        assert "composición del agua" in hint.query.casefold()


def test_unanswered_question_does_not_propose_a_pending_task():
    cards = Engine().process("¿En qué cajón guardé las llaves?", P)
    assert all("pendiente" not in card.body.casefold() for card in cards)


def test_follow_up_and_word_numbers():
    engine = Engine()
    engine.process("Hablemos de los planetas.", P)
    assert engine.process("Here, averiguame esto", P)[0].query == "los planetas"
    assert "4" in engine.process("Che Jir, doce dividido por tres", P)[0].body
    engine.reset()
    assert not engine.process("Here, averiguame esto", P)[0].query


@pytest.mark.parametrize(
    "filler",
    ["aproximadamente", "más o menos", "unos", "unas", "casi", "alrededor de", "como", "tipo"],
)
@pytest.mark.parametrize("unit", ["", " pesos"])
def test_approximate_price_preserves_evidence(filler, unit):
    engine = Engine()
    quote = "El monitor cuesta 1000 pesos."
    engine.set_context([dict(meeting_id="m", title="Ventas", text=quote, started_at="2026")])
    cards = engine.process(f"El monitor cuesta {filler} tres mil cuatrocientos{unit}.", P)
    (price,) = [card for card in cards if card.category == "prices"]
    assert price.quote == quote and price.meeting_id == "m"
    assert "1000" in price.body and "3400" in price.body


def test_live_price_requires_unique_product_currency():
    engine = Engine()
    first = "El monitor cuesta 100 USD."
    engine.process(first, P)
    engine.process("El mouse cuesta 15 EUR.", P)
    assert engine.process("El monitor cuesta unos 150.", P)[0].quote == first
    for statement in ("El monitor cuesta unos 200 EUR.", "El monitor cuesta unos 250."):
        assert not any(c.category == "prices" for c in engine.process(statement, P))


@pytest.mark.parametrize("prefix", ["No", "Quizás", "Antes", "Ayer", "Si", "Tal vez"])
def test_uncertain_implicit_price_is_not_a_change(prefix):
    engine = Engine()
    engine.process("El monitor cuesta 100 USD.", P)
    cards = engine.process(f"{prefix} el monitor cuesta aproximadamente 150.", P)
    assert not any(card.category == "prices" for card in cards)


def test_topic_recall_and_private_memory_hints():
    engine = Engine()
    empty = dict(has_project_tasks=False, has_project_decisions=False, has_project_prices=False)
    assert engine.project_memory_hints() == empty
    records = {
        "entrega": "Acordamos que la entrega es el lunes.",
        "instalación": "Decidimos que la instalación es el jueves.",
        "monitor": "El monitor cuesta 1000 pesos.",
        "contrato": "Pendiente: enviar el contrato.",
        "plano": "Pendiente: revisar el plano.",
    }
    engine.set_context(
        [
            dict(meeting_id=topic, title="Taller", text=quote, started_at="2026")
            for topic, quote in records.items()
        ]
    )
    assert engine.project_memory_hints() == dict.fromkeys(empty, True)
    for target, topic in (
        ("decisions", "entrega"),
        ("prices", "monitor"),
        ("project_search", "instalación"),
    ):
        card = engine.recall_intent(target, topic=topic.upper())
        assert card and card.quote == records[topic] and card.meeting_id == topic
        assert not card.query
    assert engine.recall_intent("project_search", topic="cortinas") is None
    specific = engine.recall_intent("tasks", topic="contrato")
    assert specific and "contrato" in specific.body and "plano" not in specific.body
    generic = engine.recall_intent("tasks", topic="trabajo")
    assert generic and "contrato" in generic.body and "plano" in generic.body


@pytest.mark.parametrize("requests", [0, 60, 120, 240, 241, 600, 601, -1])
def test_conversation_permission_and_request_limit(tmp_path, requests):
    path = tmp_path / "settings.json"
    data = asdict(Preferences(enabled=True, ai=True, live_memory=True, requests=requests))
    data.pop("conversation_context", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    legacy = read_preferences(path)
    if not 0 <= requests <= 600:
        assert legacy is None
        return
    assert legacy and legacy.live_memory and legacy.conversation_context is False
    assert legacy.requests == requests
    for value in (True, False, "true", 1, None):
        path.write_text(json.dumps(dict(data, conversation_context=value)), encoding="utf-8")
        prefs = read_preferences(path)
        if type(value) is bool:
            assert prefs and prefs.conversation_context is value
        else:
            assert prefs is None
    data.update(conversation_context=True, unknown=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert read_preferences(path) is None


def test_project_search_prefers_agreements_and_links_specific_tasks():
    engine = Engine()
    agreement = "Decidimos que la instalación es el jueves."
    task = "Pendiente: confirmar la instalación el martes."
    engine.set_context(
        [dict(meeting_id="m", title="Taller", started_at="2026", text=agreement + " " + task)]
    )
    card = engine.recall_intent("project_search", "instalación")
    assert card and card.quote == agreement
    pending = engine.recall_intent("tasks", "instalación")
    assert pending and pending.meeting_id == "m" and pending.quote == task


def test_final_memory_ai_legacy_and_explicit_consent(tmp_path):
    path = tmp_path / "settings.json"
    data = asdict(Preferences(enabled=True, ai=True, live_memory=True, conversation_context=True))
    data.pop("final_memory_ai", None)
    path.write_text(json.dumps(data))
    legacy = read_preferences(path)
    assert legacy and legacy.live_memory and legacy.conversation_context
    assert legacy.final_memory_ai is False
    for flag in (True, False):
        path.write_text(json.dumps(dict(data, final_memory_ai=flag)))
        prefs = read_preferences(path)
        assert prefs and prefs.final_memory_ai is flag
    invalid: object
    for invalid in (1, 0, "true", None, [], {}):
        path.write_text(json.dumps(dict(data, final_memory_ai=invalid)))
        assert read_preferences(path) is None
    for key in ("live_memory", "conversation_context", "meeting_context"):
        incomplete = dict(data, final_memory_ai=True, live_memory=False, conversation_context=False)
        del incomplete[key]
        path.write_text(json.dumps(incomplete))
        assert read_preferences(path) is None


def test_live_project_digest():
    engine = Engine()
    text = (
        "Hay que enviar el contrato. Hay que llamar a ana@example.com. "
        "El monitor cuesta 150 USD por unidad. Decidimos que la instalación es el jueves."
    )
    engine.set_context([dict(meeting_id="m", title="Ventas", text=text, started_at="2026")])
    tasks, topics = engine.live_project_digest()
    assert any("contrato" in task for task in tasks)
    assert any("monitor" in topic for topic in topics)
    assert any("instalaci" in topic for topic in topics)
    assert "@" not in repr((tasks, topics)) and "150" not in repr(topics)
    assert len(tasks) <= 15 and len(topics) <= 15
    assert all(len(task) <= 120 for task in tasks)
    assert all(len(topic) <= 60 for topic in topics)
    engine.set_context([])
    assert engine.live_project_digest() == ((), ())


@pytest.mark.parametrize("phrase", ["¿Qué hora es?", "qué hora tenemos", "me decís la hora"])
def test_listener_local_time(monkeypatch, phrase):
    from datetime import datetime

    monkeypatch.setattr(
        "here.intelligence.assistant_local._now", lambda: datetime(2026, 12, 21, 21, 45)
    )
    (card,) = Engine().process(phrase, P)
    assert card.urgent and "21:45" in card.body and not card.query
    (foreign,) = Engine().process("¿Qué hora es en Madrid?", P)
    assert "Madrid" in foreign.query and foreign.category == "search"


@pytest.mark.parametrize("prefix", ["Hay que", "Tengo que", "Tenemos que", "Habría que", "Falta"])
def test_listener_task_memory(prefix):
    engine = Engine()
    cards, changed = engine.process_update(
        prefix + " enviar el contrato, llamar a Ana.", P, include_unresolved=True
    )
    assert not cards and changed
    (pending,) = engine.process("¿Qué falta hacer?", P)
    assert pending.body == "• enviar el contrato\n• llamar a Ana"


def test_listener_junk_tasks():
    engine = Engine()
    engine.process("Hay que ver cómo, un cerito, o sea, los frascos, decir que voy.", P)
    assert not engine._notes.tasks


@pytest.mark.parametrize(
    "phrase",
    [
        "¿Cuál es el tipo de cambio?",
        "¿Qué es mi clave?",
        "No sabemos si elegir",
        "Estamos atrasados",
    ],
)
def test_listener_no_empty_suggestions(phrase):
    assert not Engine().process(phrase, P)


@pytest.mark.parametrize(
    "phrase",
    [
        "Me gustaría saber cuánto es el cambio en Itaú del dólar",
        "¿Qué es un átomo?",
        "Vamos a almorzar",
        "¿Cuál es la cotización del dólar en Itaú?",
    ],
)
def test_listener_routes_unresolved(phrase):
    prefs = Preferences(enabled=True, ai=True, web=True, city="Montevideo")
    (marker,) = Engine().process(phrase, prefs, include_unresolved=True)
    assert marker.intent == "classify" and marker.query == phrase.strip("¿?")


def test_task_objects_and_fillers_match_on_replay():
    phrase = "Hay que comprar papel, tinta y sobres, o sea, revisar el stock, ver si."
    engine = Engine()
    assert not engine.process(phrase, P)
    live = engine.process("¿Qué pendientes quedan?", P)[0]
    assert live.body == "• comprar papel, tinta y sobres\n• revisar el stock"
    engine.set_context([{"context_file": "Contexto.txt", "text": phrase}])
    assert engine.process("¿Qué pendientes quedan?", P)[0].body.endswith(live.body)


@pytest.mark.parametrize(
    "phrase",
    [
        "Tarea: guardar PIN. Tarea: 1234 del banco.",
        "Tarea: guardar PIN y anotar 1234 en la agenda.",
    ],
)
@pytest.mark.parametrize("file", [True, False])
def test_private_task_siblings_do_not_reappear_in_project_digest(phrase, file):
    engine = Engine()
    text = phrase + " Tarea: llamar al taller."
    entry = (
        dict(context_file="test.txt")
        if file
        else dict(meeting_id="m", title="Demo", started_at="2026")
    )
    engine.set_context([dict(entry, text=text)])
    assert engine.live_project_digest()[0] == ("llamar al taller",)
    assert "1234" not in engine.project_task_snapshot().body


@pytest.mark.parametrize(
    "pause", ["A ver", "Eh", "Mmm", "Esperá", "Pará", "Bueno", "Dejame ver", "Un segundo"]
)
def test_credential_window_replay(pause):
    engine = Engine()
    text = f"Mi PIN es. {pause}. Tarea: guardar 1234 del banco. Tarea: probar Python 3.13."
    engine.set_context([dict(context_file="demo.txt", text=text)])
    assert "1234" not in engine.project_task_snapshot().body
    assert engine.live_project_digest()[0] == ("probar Python 3.13",)


@pytest.mark.parametrize(
    "blocked",
    [
        "Un momento. Tarea: guardar 1234 del banco.",
        "Tarea: guardar doce doce.",
        "12. 3. Tarea: guardar cuatro.",
        "Un momento. 1. 2. 3. Tarea: guardar 4.",
        "Un momento que lo busco. Tarea: guardar 1234.",
        "Esperá. Uno. Dos. Tres. Tarea: guardar cuatro.",
        "1. 2. 3. Tarea: guardar 4.",
        "Uno dos tres. Tarea: anotar cuatro.",
        "Es doce. Tarea: guardar 34.",
    ],
)
def test_credential_window_blocks_replayed_fragments(blocked):
    engine = Engine()
    engine.set_context([dict(context_file="demo.txt", text=f"Mi PIN es. {blocked}")])
    assert not engine.live_project_digest()[0]
    assert not engine.project_task_snapshot().body.startswith("•")


def test_credential_window_replay_expires_after_four_non_numeric_sentences():
    engine = Engine()
    text = "Mi PIN es. Esperá. Eh. A ver. Tarea: guardar 1234. Un momento. Tarea: llamar al 5678."
    engine.set_context([dict(context_file="demo.txt", text=text)])
    assert engine.live_project_digest()[0] == ("llamar al 5678",)


def test_credential_window_replay_partial_spoken_pin():
    engine = Engine()
    text = "Mi PIN es doce. Tarea: guardar treinta y cuatro."
    engine.set_context([dict(context_file="demo.txt", text=text)])
    assert not engine.live_project_digest()[0]
    assert not engine.project_task_snapshot().body.startswith("•")


@pytest.mark.parametrize(
    "prefix",
    [
        "Mi PIN es. 1234.",
        "Mi DNI es. Un momento. 1. 2. 3. 4. 5. 6. 7. Tarea: guardar 8.",
        "Mi PIN es. Cliente nro. 123456. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro.\n12.345.678. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro.\n12 345 678. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro. 12/345678. Tarea: guardar 1234 del banco.",
        "Mi PIN de la cuenta: 1234.",
        "Mi PIN de usuario: 1234.",
        "Mi PIN del usuario: 1234.",
        "Mi PIN del cliente: 1234.",
        "Mi PIN para la cuenta: 202612. Tarea: guardar 1234 del banco.",
        "Mi PIN para el ID de usuario: 202612. Tarea: guardar 1234 del banco.",
        "Mi PIN para el número de cliente: 202612. Tarea: guardar 1234 del banco.",
        "Mi PIN para el número de cuenta: 202612. Tarea: guardar 1234 del banco.",
        "Mi PIN de la cuenta era 1234.",
        "Mi PIN es. Cliente nro. 12-345678. Tarea: guardar 1234 del banco.",
        "Mi PIN de la cuenta es 1234.",
        "Mi PIN de la cuenta sería 1234.",
        "Los dígitos del PIN de la cuenta son 1234.",
        "Mi PIN es. Cliente nro. Un momento, 123456. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro., un momento. 123456, listo. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro. Un momento. 123456. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro. Un momento. 123456, listo. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Cliente nro. Dame 10 segundos. 123456, listo. Tarea: guardar 1234 del banco.",
        "Tarea: revisar el código de autenticación. Tarea: guardar 12345678 del banco.",
        "El código que me mandó el banco es. Tarea: guardar 12345678 del banco.",
        "Mi PIN es. Usuario número 123456. Tarea: guardar 1234 del banco.",
        "Mi PIN para el usuario 2026 es. Tarea: guardar 1234 del banco.",
        "Mi PIN para el usuario: 202612. Tarea: guardar 1234 del banco.",
        "Mi PIN es. Dame 10 segundos. 12. Tarea: guardar 34.",
        "Mi PIN es de cuatro dígitos. 123. Tarea: guardar 4.",
        "Mi OTP es. 1234. Tarea: guardar 56.",
        "Mi DNI es. 1234567. Tarea: guardar 8.",
        "Mi CUIT es. 20. 12345678. Tarea: guardar 9.",
        "Mi PIN es. Cliente 42. Cuenta 5. Paso 2. Tarea: guardar 1234.",
        "Mi PIN es. 1234. Tarea: guardar 56.",
        "Mi PIN es. Es doce doce.",
        "Mi PIN es. 12. 34.",
        "Mi PIN es un momento que lo busco. Tarea: guardar 1234 del banco.",
        "Mi PIN es doce, un momento. Tarea: guardar treinta y cuatro.",
        "Mi PIN es. Un momento. 1. 2. 3. Tarea: guardar 4.",
    ],
)
def test_credential_window_replay_preserves_all_later_tasks(prefix):
    engine = Engine()
    tasks = tuple(f"enviar {i} facturas" for i in range(1, 11))
    text = prefix + "".join(f" Tarea: {task}." for task in tasks)
    engine.set_context([dict(context_file="demo.txt", text=text)])
    assert engine.live_project_digest()[0] == tasks
    assert "1234" not in engine.project_task_snapshot().body


@pytest.mark.parametrize(
    "entity",
    ["el usuario", "la cuenta", "el ID de usuario", "el número de cliente", "el número de cuenta"],
)
def test_credential_user_id_does_not_expose_bare_pin_in_replay(monkeypatch, entity):
    engine = Engine()
    replayed = []
    monkeypatch.setattr(engine, "_replay", lambda sentence, *args: replayed.append(sentence))
    text = f"Mi PIN para {entity}: 202612. 1234. Tarea: revisar el informe."
    engine.set_context([dict(context_file="demo.txt", text=text)])
    assert replayed == ["Tarea: revisar el informe."]


def test_credential_incidental_abbreviation_stays_with_identifier():
    from here.intelligence.assistant_local import _sentences

    assert list(_sentences("Cliente Nro. 123456. Otro tema.")) == [
        "Cliente Nro. 123456.",
        "Otro tema.",
    ]
