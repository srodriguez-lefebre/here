"""Offline contracts for proactive quotas, consent and recorded offsets."""

import json
from dataclasses import replace

import pytest
from here.intelligence import assistant_semantic as semantic
from here.intelligence.assistant_types import MAX_HOURLY_REQUESTS, Card, Preferences
from here.ui import assistant_halo
from PySide6.QtWidgets import QWidget

ANSWER = Card("questions", "Hora", "Son las tres.")
CHAT = ("El jardín tiene rosas.", "La terraza tiene macetas.", "La ventana tiene cortinas.")


@pytest.fixture
def session(qtbot, tmp_path, monkeypatch):
    host = QWidget()
    qtbot.addWidget(host)
    clock = [10000.0]
    calls = []

    def evaluate(payload, prefs, cancel):
        calls.append(payload)
        return semantic.SemanticOutcome("direct_answer", ANSWER, reason="helpful")

    monkeypatch.setattr(semantic, "evaluate", evaluate)
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: clock[0])
    halo = assistant_halo.HaloAssistant(host, host, tmp_path)
    halo.set_project("demo")
    halo.prefs = Preferences(enabled=True, wake="Javier", ai=True, intensity=2)
    halo.begin()
    yield halo, clock, calls
    halo.shutdown()


def drain(halo, qtbot):
    qtbot.waitUntil(lambda: not halo.work and not halo.pending, timeout=2000)


def test_request_range():
    assert MAX_HOURLY_REQUESTS == 600
    assert Preferences().requests == 4


@pytest.mark.parametrize("requests", [4, 0])
def test_wake_after_exhaustion(session, qtbot, requests):
    halo, _, calls = session
    halo.prefs = replace(halo.prefs, hourly=2, requests=requests)
    for _ in range(2):
        assert halo._available(ANSWER, reserve=True)
    for _ in range(requests):
        assert halo._reserve_request()
    halo.feed("Javier, ¿cómo funciona el radar?")
    drain(halo, qtbot)
    assert len(calls) == int(bool(requests))
    if requests:
        assert halo.current and halo.current.body == ANSWER.body
    assert tuple(map(len, halo._limits())) == (2, requests)


def test_card_burst_and_refill(session):
    halo, clock, _ = session
    halo.prefs = replace(halo.prefs, intensity=1, hourly=24)
    for _ in range(3):
        assert halo._available(ANSWER, reserve=True)
        assert not halo._available(ANSWER, reserve=True)
        clock[0] += 45
    assert not halo._available(ANSWER, reserve=True)
    clock[0] += 15
    assert halo._available(ANSWER, reserve=True)
    clock[0] += 149
    assert not halo._available(ANSWER, reserve=True)
    clock[0] += 1
    assert halo._available(ANSWER, reserve=True)


def test_request_burst_silent_and_refill(session):
    halo, clock, _ = session
    halo.prefs = replace(halo.prefs, requests=300)
    for _ in range(50):
        assert halo._reserve_request()
    assert not halo._reserve_request(ANSWER)
    assert not halo.current and not halo.waiting
    clock[0] += 12
    assert halo._reserve_request()
    assert not halo._reserve_request()


@pytest.mark.parametrize("level,name", list(enumerate(("discreta", "equilibrada", "super_activa"))))
def test_initiative(level, name):
    data = semantic._request_data(semantic.SemanticInput(CHAT[0]), Preferences(intensity=level))
    assert json.loads(data)["initiative"] == name


@pytest.mark.parametrize("context", [False, True])
def test_batch_consent(session, qtbot, monkeypatch, context):
    halo, _, calls = session
    assert halo._NON_URGENT_BATCH_MS == 7000
    monkeypatch.setattr(halo, "_NON_URGENT_BATCH_MS", 500)
    halo.prefs = replace(halo.prefs, conversation_context=context)
    for phrase in CHAT:
        halo.feed(phrase)
    drain(halo, qtbot)
    qtbot.wait(600)
    drain(halo, qtbot)
    assert len(calls) == 1
    words = ("rosas", "macetas", "cortinas")
    assert sum(word in calls[0].utterance for word in words) == (3 if context else 1)
    if not context:
        assert not calls[0].recent_turns


@pytest.mark.parametrize(
    "phrase",
    [
        "Javier, ¿cómo funciona el radar?",
        "¿Cómo funciona el radar?",
        "No tengo claro el significado del radar.",
    ],
)
def test_urgent_discards_batch(session, qtbot, phrase):
    halo, _, calls = session
    halo.feed(CHAT[0])
    drain(halo, qtbot)
    assert not calls
    halo.feed(phrase)
    assert not halo._batch_timer.isActive()
    drain(halo, qtbot)
    assert len(calls) == 1
    assert not calls[0].recent_turns and "rosas" not in calls[0].utterance
    assert not halo._non_urgent_batch


def test_session_contributions(session):
    halo, clock, _ = session
    clock[0] += 2.3
    halo.pause(True)
    clock[0] += 90
    halo.pause(False)
    clock[0] += 1
    halo._present(replace(ANSWER, group="demo"))
    halo._present(replace(ANSWER, group="demo", body="Actualizado"))
    halo._present(replace(ANSWER, intent="budget_notice"))
    halo.end()
    assert halo.contributions("other") == ()
    assert halo.contributions("demo") == (
        dict(
            offset_seconds=3.3,
            category="questions",
            title="Hora",
            body="Actualizado",
            url="",
            quote="",
        ),
    )
    halo.begin()
    assert halo.contributions("demo") == ()


def test_timer_sends_one_turn_without_context(session, qtbot, monkeypatch):
    halo, _, calls = session
    monkeypatch.setattr(halo, "_NON_URGENT_BATCH_MS", 400)
    halo.feed(CHAT[0])
    halo.feed(CHAT[1])
    drain(halo, qtbot)
    assert not calls
    qtbot.waitUntil(lambda: bool(calls), timeout=2000)
    drain(halo, qtbot)
    assert len(calls) == 1
    assert ("rosas" in calls[0].utterance) != ("macetas" in calls[0].utterance)
    assert not calls[0].recent_turns


def test_pause_discards_batch(session, qtbot):
    halo, _, calls = session
    halo.feed(CHAT[0])
    drain(halo, qtbot)
    assert halo._non_urgent_batch
    halo.pause(True)
    halo.pause(False)
    assert not calls and not halo._non_urgent_batch


def test_directed_statement_does_not_spend_live_memory_budget(session):
    halo, _, _ = session
    halo.prefs = replace(halo.prefs, live_memory=True)
    halo.feed("Javier, dimos por confirmada la reserva del hotel.")
    assert not halo._batch and not halo._debounce.isActive()


@pytest.mark.parametrize("boundary", ["mute", "end", "project", "reset"])
def test_batch_and_contribution_lifecycle(session, qtbot, boundary):
    halo, _, calls = session
    halo._present(ANSWER)
    halo.feed(CHAT[0])
    drain(halo, qtbot)
    assert halo._batch_timer.isActive()
    if boundary == "mute":
        halo._action("mute")
    elif boundary == "end":
        halo.end()
    elif boundary == "reset":
        halo.reset_library()
    else:
        halo.set_project("other")
    assert not halo._batch_timer.isActive() and not halo._non_urgent_batch and not calls
    assert bool(halo.contributions(halo.project)) == (boundary in ("mute", "end"))


def test_wake_web_route_is_unmetered_even_after_exhaustion(session, qtbot, monkeypatch):
    halo, _, _ = session
    halo.prefs = replace(halo.prefs, hourly=1, requests=1, web=True)
    assert halo._reserve_request() and halo._available(ANSWER, reserve=True)
    weather = Card("weather", "Tiempo", "Soleado", query="clima Montevideo")
    monkeypatch.setattr(
        semantic, "evaluate", lambda *_: semantic.SemanticOutcome("web_search", weather)
    )
    monkeypatch.setattr(assistant_halo, "_lookup", lambda *_: weather)
    halo.feed("Javier, ¿qué temperatura hace afuera?")
    drain(halo, qtbot)
    assert halo.current and halo.current.body == "Soleado"
    assert halo.current.wake_directed and tuple(map(len, halo._limits())) == (1, 1)


@pytest.mark.parametrize(
    "secret",
    [
        "Authorization: Bearer AbCdE12345XYZ",
        "docs.google.com/document/d/AbCdE",
        "PIN 1234",
        "DNI 12.345.678",
        "persona@example.org",
        "https://example.org/private",
    ],
)
def test_private_task_never_enters_session_contributions(session, qtbot, secret):
    halo, _, _ = session
    halo.prefs = replace(halo.prefs, conversation_context=True)
    halo.feed(f"tarea: revisar {secret}.")
    drain(halo, qtbot)
    assert not halo.current and not halo.engine.live_project_digest()[0]
    assert not halo.contributions("demo")
    assert not halo._recent_turns


@pytest.mark.parametrize(
    "phrase",
    [
        "Mi PIN es. 1234.",
        "Mi PIN es. 1234?",
        "Mi PIN es\n4567.",
        "tarea: revisar Authorization: Bearer AbCdE12345XYZ.",
        "tarea: revisar docs.google.com/document/d/AbCdE.",
    ],
)
def test_private_turn_excluded_before_splitting(session, qtbot, phrase):
    halo, _, calls = session
    halo.prefs = replace(halo.prefs, conversation_context=True, intensity=1)
    clean = "Usamos Python 3.13 el 21/12/2026 y costó 41.52."
    halo.feed(clean)
    halo.feed(phrase)
    drain(halo, qtbot)
    assert not calls
    assert [s for _, s in halo._recent_turns] == [clean]
    halo.feed("Javier, ¿cómo funciona el radar?")
    drain(halo, qtbot)
    assert calls[-1].recent_turns == (clean,)


def test_private_fields_filtered_in_session(session):
    halo, _, _ = session
    secret = "Authorization: Bearer AbCdE12345XYZ"
    halo._record_contribution(replace(ANSWER, title=secret))
    halo._record_contribution(replace(ANSWER, body=secret))
    halo._record_contribution(replace(ANSWER, quote=secret, origin=secret))
    halo._record_contribution(Card("tasks", "Lista", "• revisar PIN 1234\n• probar Python"))
    answer, tasks = halo.contributions("demo")
    assert "quote" not in answer and "trigger" not in answer
    assert tasks["body"] == "• probar Python"


def test_private_task_split_across_bullets(session, qtbot):
    halo, _, _ = session
    halo.feed("Tarea: guardar PIN. Tarea: 1234.")
    drain(halo, qtbot)
    assert not halo.contributions("demo")


@pytest.mark.parametrize("suffix", ["1234.", "Tarea: anotar 1234 del banco.", "AbCdEf_XyZ."])
def test_private_followup_excluded_before_context_or_tasks(session, qtbot, suffix):
    halo, clock, calls = session
    halo.prefs = replace(halo.prefs, conversation_context=True)
    halo.feed("Mi PIN es.")
    clock[0] += 1
    halo.feed(suffix)
    halo.feed("Javier, como funciona el radar?")
    drain(halo, qtbot)
    assert len(calls) == 1 and calls[0].recent_turns == ()
    assert not halo.engine.project_task_snapshot().body.startswith("•")
    assert len(halo.contributions("demo")) == 1
    halo.feed("Tarea: probar Python 3.13.")
    drain(halo, qtbot)
    assert "Python 3.13" in halo.contributions("demo")[-1]["body"]


def test_private_window_expires_without_retaining_previous_text(session, qtbot):
    halo, clock, _ = session
    halo.feed("Mi PIN es.")
    clock[0] += 16
    halo.feed("Tarea: verificar Python 3.13 el 21/12/2026 a las 9 a.m.")
    drain(halo, qtbot)
    assert "Python 3.13" in halo.contributions("demo")[0]["body"]


@pytest.mark.parametrize(
    "phrase",
    [
        "Tarea: guardar PIN. Tarea: 1234 del banco.",
        "Tarea: guardar PIN y anotar 1234 en la agenda.",
    ],
)
def test_no_sibling_task_from_private_turn(session, qtbot, phrase):
    halo, _, _ = session
    halo.feed(phrase)
    drain(halo, qtbot)
    assert not halo.contributions("demo")
    assert not halo.engine.live_project_digest()[0]
    assert not halo.engine.process(phrase, halo.prefs)
    assert not halo.engine.live_project_digest()[0]


@pytest.mark.parametrize("suffix", [":443/document/d/AbCdE", "#AbCdE", "/", "?id=abc", ":443"])
def test_schemeless_urls_never_reused(session, qtbot, suffix):
    halo, _, _ = session
    halo.prefs = replace(halo.prefs, conversation_context=True)
    halo.feed(f"Tarea: leer docs.google.com{suffix}")
    halo._flush()
    drain(halo, qtbot)
    assert not halo._recent_turns and not halo.contributions("demo")


@pytest.mark.parametrize(
    "turns",
    [
        ("Mi PIN es.", "A ver.", "1234."),
        ("Mi PIN es.", "Un momento.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "12.", "34."),
        ("Mi PIN para el usuario 2026 es.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN para el usuario: 202612.", "1234."),
        *[
            (f"Mi PIN para el {label}: 202612.", continuation)
            for label in ("ID de usuario", "número de cliente", "número de cuenta")
            for continuation in ("1234.", "Tarea: guardar 1234 del banco.")
        ],
        ("Mi PIN para la cuenta: 202612.", "1234."),
        ("Mi PIN para la cuenta: 202612.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN de la cuenta nro.: 202612.", "1234."),
        ("Mi PIN es. Cuenta: 202612.", "1234."),
        ("Mi PIN para el usuario: 202612.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Dame 10 segundos.", "12.", "34."),
        ("El código que me mandó el banco es.", "Tarea: guardar 1234 del banco."),
        ("El código es.", "123456."),
        ("Mi código.", "123456."),
        ("Mi código de seguridad es.", "123456."),
        ("Mi PIN es.", "Cliente nro.", "123456.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro.", "12.345.678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro.", "12 345 678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro. 12/345678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro. 12 / 345678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN para el cliente nro.: 12 345 678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro. 12-345678.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cliente nro.", "Un momento.", "123456.", "Tarea: guardar 1234 del banco."),
        (
            "Mi PIN es.",
            "Cliente nro.",
            "Un momento.",
            "123456, listo.",
            "Tarea: guardar 1234 del banco.",
        ),
        ("Mi PIN es.", "Cliente nro.", "123456, listo.", "Tarea: guardar 1234 del banco."),
        (
            "Mi PIN es.",
            "Cliente nro.",
            "Dame 10 segundos.",
            "123456, listo.",
            "Tarea: guardar 1234 del banco.",
        ),
        ("Tarea: revisar el código de autenticación.", "123456."),
        ("Tarea: revisar el código de recuperación.", "123456."),
        ("Tarea: revisar el código de verificación.", "123456."),
        ("Tarea: revisar el código de acceso.", "123456."),
        ("Tarea: depurar el código de autenticación.", "123456."),
        ("Tarea: compilar el código bancario.", "123456."),
        ("Tarea: depurar el código es.", "123456."),
        ("Mi PIN es.", "Cliente nro. Un momento, 123456.", "Tarea: guardar 1234 del banco."),
        (
            "Mi PIN es.",
            "Cliente nro., un momento.",
            "123456, listo.",
            "Tarea: guardar 1234 del banco.",
        ),
        ("Mi PIN para el cliente nro.", "123456.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Usuario número", "123456.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Cuenta #", "123456.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Ticket id", "123456.", "Tarea: guardar 1234 del banco."),
        ("Mi PIN es.", "Usuario número 123456.", "Tarea: guardar 1234 del banco."),
        ("Mi DNI es.", "Un momento.", *[f"{n}." for n in range(1, 9)]),
        ("Mi PIN es.", "Usuario: 123456.", "Tarea: guardar 34."),
        ("Mi PIN es.", "1234.", "Tarea: guardar 56 restantes."),
        ("Mi PIN es.", "Tarea: esperar 10 segundos.", "Tarea: guardar 1234."),
        ("Mi PIN es de cuatro dígitos.", "123.", "4."),
        ("Mi OTP es.", "1234.", "56."),
        ("Mi DNI es.", "1234567.", "8."),
        ("Mi CUIT es.", "20.", "12345678.", "9."),
        ("Mi PIN es.", "1234.", "56."),
        ("Mi código de acceso es.", "123456.", "78."),
        ("Mi cédula es.", "1234567.", "8."),
        ("Mi tarjeta es.", "12345678.", "1234567.", "8."),
        ("Mi PIN es.", "Un momento que lo busco.", "Tarea: guardar 1234."),
        ("Mi PIN es doce.", "Tarea: guardar treinta y cuatro."),
        ("Mi PIN es doce, un momento.", "Tarea: guardar treinta y cuatro."),
        ("Mi PIN es un momento que lo busco.", "Tarea: guardar 1234 del banco."),
        ("Mi DNI es doce.", "34.", "Tarea: guardar 567."),
        ("Mi PIN es treinta y cuatro.", "Tarea: guardar doce."),
        ("Mi PIN es.", "¿Dónde lo anoté?", "Tarea: guardar 1234."),
        ("Mi PIN es, a ver.", "Tarea: guardar 34."),
        ("Mi PIN es 12.", "Tarea: guardar 34."),
        ("Mi PIN es uno dos.", "Tarea: guardar 34."),
        ("Mi PIN es.", "¿Un momento?", "Tarea: guardar 34."),
        ("Mi PIN es.", "1.", "2.", "3.", "4."),
        ("Mi PIN es.", "Uno dos tres.", "Cuatro."),
        ("Mi PIN es.", "Es doce doce."),
        ("La clave es azul.", "Tarea: guardar 1234."),
        ("Mi PIN es.", "Tarea: guardar doce doce."),
        ("Mi PIN es.", "Ya te digo.", "Tarea: guardar el número cuatro en la agenda."),
        ("Mi PIN es.", "Tarea: guardar veintidós.", "Tarea: anotar el resto 32."),
        ("Mi PIN es.", "A ver, bueno.", "Tarea: guardar 1234."),
        ("Mi PIN es.", "Tarea: guardar uno dos, eh, tres cuatro."),
        ("Mi PIN es.", "Uno dos.", "Tres cuatro."),
        ("Mi PIN es. A ver.", "1234."),
        ("Mi PIN es.", "Tarea: guardar 12.34 del banco."),
        ("Mi PIN es.", "Uno dos tres cuatro."),
        ("Mi PIN es uno dos tres cuatro.",),
        ("Mi DNI es.", "Esperá.", "Veinte treinta cuarenta."),
        ("Mi CUIT es.", "Un segundo.", "Tarea: guardar 1234 del banco."),
    ],
)
def test_credential_window_privacy(session, qtbot, turns):
    halo, _, calls = session
    halo.prefs = replace(halo.prefs, conversation_context=True, intensity=1)
    for turn in turns:
        halo.feed(turn)
    halo.feed("Javier, como funciona el radar?")
    drain(halo, qtbot)
    assert len(calls) == 1 and not calls[0].recent_turns
    assert not halo.engine.live_project_digest()[0]
    assert len(halo.contributions("demo")) == 1


@pytest.mark.parametrize(
    "first,task",
    [
        ("Tarea: revisar PIN 1234.", "probar Python 3.13"),
        ("Revisá docs.google.com/.", "probar Python 3.13"),
        ("Revisá docs.google.com/pin.", "llamar al 1234"),
        ("Mi PIN es.", "probar Python 3.13"),
        ("Mi PIN es.", "probar v2.0"),
        ("Mi PIN es, 1234.", "llamar al 1234"),
        ("Mi PIN es.", "revisar el 21/12/2026"),
        ("La clave es azul.", "llamar al taller"),
        ("Mi PIN es uno dos tres cuatro.", "llamar al 1234"),
        ("Mi PIN es doce treinta y cuatro.", "llamar al 1234"),
        ("Correo a alguien@example.org.", "llamar al 1234"),
        ("Hay uno o dos días.", "llamar al 1234"),
    ],
)
def test_credential_window_independent_task(session, qtbot, first, task):
    halo, _, _ = session
    halo.feed(first)
    halo.feed(f"Tarea: {task}.")
    drain(halo, qtbot)
    assert task in halo.engine.project_task_snapshot().body
    assert task in halo.contributions("demo")[-1]["body"]


def test_credential_fragments_do_not_extend_deadline(session, qtbot):
    halo, clock, _ = session
    halo.feed("Mi PIN es.")
    clock[0] += 14
    halo.feed("12.")
    clock[0] += 2
    halo.feed("Tarea: llamar al 1234.")
    drain(halo, qtbot)
    assert "llamar al 1234" in halo.contributions("demo")[0]["body"]


@pytest.mark.parametrize(
    "parts",
    [
        ("Mi PIN de la cuenta es 1234.",),
        ("Mi PIN es.", "1234."),
        ("Mi PIN es.", "12.", "34."),
        ("Mi PIN es.", "Un momento.", "1.", "2.", "3.", "Tarea: guardar 4."),
        ("Mi PIN es doce, un momento.", "Tarea: guardar treinta y cuatro."),
        ("Mi PIN es un momento que lo busco.", "Tarea: guardar 1234 del banco."),
        ("Mi DNI es doce.", "34.", "567.", "8."),
    ],
)
def test_credential_last_fragment_is_blocked_then_window_closes(session, qtbot, parts):
    halo, _, calls = session
    halo.prefs = replace(halo.prefs, conversation_context=True)
    for part in parts:
        halo.feed(part)
    drain(halo, qtbot)
    assert not halo._recent_turns and not halo.contributions("demo") and not calls
    assert not halo.engine.live_project_digest()[0]
    halo.feed("Tarea: enviar 1 facturas.")
    drain(halo, qtbot)
    assert halo.engine.live_project_digest()[0] == ("enviar 1 facturas",)
    assert halo.contributions("demo")[0]["body"] == "• enviar 1 facturas"


@pytest.mark.parametrize(
    "announcement",
    ["de usuario:", "del usuario:", "del cliente:"]
    + [f"de la cuenta{end}" for end in (":", " era", " eran", " fue", " será", " queda", " quedó")],
)
def test_credential_account_pin_preserves_numbered_tasks(session, qtbot, announcement):
    halo, _, _ = session
    halo.feed(f"Mi PIN {announcement} 1234.")
    tasks = tuple(f"enviar {i} facturas" for i in range(1, 11))
    for task in tasks:
        halo.feed(f"Tarea: {task}.")
    drain(halo, qtbot)
    assert halo.engine.live_project_digest()[0] == tasks
    assert "1234" not in str(halo.contributions("demo"))


@pytest.mark.parametrize(
    "label,minimum,maximum",
    [
        ("PIN CVV CVC", 4, 6),
        ("OTP passcode código clave contraseña", 6, 8),
        ("DNI CI cédula", 8, 8),
        ("CUIT CUIL RUT", 11, 12),
        ("tarjeta", 16, 16),
        ("CBU IBAN", 22, 22),
    ],
)
def test_credential_length_boundaries(label, minimum, maximum):
    from here.intelligence.assistant_remote import CredentialWindow

    for kind in label.split():
        window = CredentialWindow()
        assert window.blocks(f"Mi {kind} es.")
        assert window.blocks("1" * (minimum - 1))
        assert window.blocks("Tarea: enviar 1 facturas.")
        assert not window.blocks("Tarea: enviar 2 facturas.")
        assert window.blocks(f"Mi {kind} es " + "1" * minimum)
        for _ in range(maximum - minimum):
            assert window.blocks("2.")
        assert not window.blocks("3.")


@pytest.mark.parametrize(
    "pause",
    [
        "Usuario: 2026",
        "Usuario número 123456",
        "Cliente nro. 123",
        "Cuenta nro 5",
        "Paso ID 2",
        "Ticket #123",
        "Orden n° 23",
        "Pedido nº 45",
        "Caso # 78",
        "Factura número 42",
        "cliente 42",
        "cuenta 5",
        "paso 2",
        "10 segundos",
        "2 minutos",
        "un segundo",
        "un minuto",
        "de cuatro dígitos",
        "de 6 cifras",
        "4 números",
        "8 caracteres",
        "referencia 1234:",
        "para el usuario 2026 es",
    ],
)
def test_credential_incidental_numbers_leave_all_digits_pending(pause):
    from here.intelligence.assistant_remote import CredentialWindow

    window = CredentialWindow()
    assert window.blocks("Mi PIN es.")
    assert window.blocks(pause)
    assert window.remaining_digits == 6


@pytest.mark.parametrize("label", ["Cliente nro.", "Usuario", "Cuenta #", "Ticket id"])
def test_credential_incidental_pause_preserves_pin_capacity(label):
    from here.intelligence.assistant_remote import CredentialWindow

    window = CredentialWindow()
    assert window.blocks("Mi PIN es.")
    assert window.blocks(f"{label} Un momento, 123456.")
    assert not window.awaiting_incidental and window.remaining_digits == 6
    assert window.blocks(f"{label}, un momento.")
    assert window.awaiting_incidental and window.remaining_digits == 6
    assert window.blocks("123456, listo.")
    assert not window.awaiting_incidental and window.remaining_digits == 6


@pytest.mark.parametrize(
    "topic",
    [
        "revisar el código de Python",
        "arreglar el código fuente",
        "revisar el Código Civil",
        "depurar el código de Rust",
        "depurar el código",
        "compilar este código",
        "refactorizar nuestro código",
    ],
)
def test_credential_technical_code_is_a_normal_task(session, qtbot, topic):
    halo, _, _ = session
    halo.feed(f"Tarea: {topic}.")
    drain(halo, qtbot)
    assert halo.engine.live_project_digest()[0] == (topic,)
    assert topic in halo.contributions("demo")[0]["body"]


@pytest.mark.parametrize(
    "suffix",
    [
        "de seguridad",
        "de verificación",
        "de acceso",
        "de confirmación",
        "OTP",
        "PIN",
        "SMS",
        "2FA",
        "bancario",
        "secreto",
    ],
)
def test_credential_qualified_code_is_protected(suffix):
    from here.intelligence.assistant_remote import CredentialWindow

    window = CredentialWindow()
    assert window.blocks(f"El código {suffix} es.")
    assert window.blocks("Tarea: guardar 1234.")


@pytest.mark.parametrize("label,size", [("DNI", 8), ("CUIT", 12), ("tarjeta", 16), ("CBU", 22)])
def test_credential_pauses_do_not_consume_numeric_capacity(label, size):
    from here.intelligence.assistant_remote import CredentialWindow

    window = CredentialWindow()
    assert window.blocks(f"Mi {label} es.")
    for text in ("Un momento.", "Esperá.", "Ya te digo."):
        assert window.blocks(text)
    for _ in range(size):
        assert window.blocks("1.")
    assert not window.blocks("2.")
