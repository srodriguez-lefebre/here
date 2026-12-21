"""Offline Responses contract and final-transcript replay."""

import json
from threading import Event

import httpx
import pytest
from here.intelligence import assistant_remote, memory_review
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_notes import Notes
from here.intelligence.assistant_types import Preferences
from here.intelligence.memory_state import Memory

FIRST = "Lo de la máquina de café ya quedó encaminado."
SECOND = "Perfecto, entonces acordamos que la inauguración pasa al lunes 28."
TEXT = f"Speaker A: {FIRST}\nSpeaker B: {SECOND}"
TASK = "pedir la garantía de la cafetera por escrito"
OTHER = "imprimir veinte copias del menú"
DONE = dict(kind="done", subject="máquina de café", value="", quote=FIRST, matched_task=TASK)
DECISION = dict(
    kind="decision", subject="inauguración", value="lunes 28", quote=SECOND, matched_task=""
)


@pytest.fixture
def api(monkeypatch):
    calls = []
    reply = [json.dumps(dict(changes=[DECISION, DONE]))]

    def handle(request):
        calls.append(json.loads(request.content))
        if isinstance(reply[0], Exception):
            raise reply[0]
        return httpx.Response(
            200,
            json=dict(
                status="completed",
                usage=dict(input_tokens=123, output_tokens=42, total_tokens=165),
                output=[
                    dict(
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[dict(type="output_text", text=reply[0], annotations=[])],
                    )
                ],
            ),
        )

    monkeypatch.setattr(assistant_remote, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(
        assistant_remote, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )
    from here.intelligence import memory_consolidator

    return memory_consolidator, calls, reply


def preferences(**overrides):
    return Preferences(**(dict(enabled=True, ai=True, final_memory_ai=True) | overrides))


@pytest.mark.parametrize("gate", ["enabled", "ai", "final_memory_ai"])
def test_consent(api, gate):
    module, calls, _ = api
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences(**{gate: False}))
    assert result.error == "permission_denied"
    assert not calls


def test_zero_requests_disables_final_network_call(api):
    module, calls, _ = api
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences(requests=0))
    assert result.error == "permission_denied"
    assert not calls


def test_cancel_before_dispatch(api):
    module, calls, _ = api
    cancelled = Event()
    cancelled.set()
    assert not module.consolidate(module.ConsolidationInput(TEXT), preferences(), cancelled).changes
    assert not calls


def test_grounded_changes_replay_in_order(api):
    module, calls, _ = api
    result = module.consolidate(module.ConsolidationInput(TEXT, (TASK, OTHER)), preferences())
    assert not result.error and len(calls) == 1
    assert (result.input_tokens, result.output_tokens) == (123, 42)
    assert result.elapsed_seconds >= 0
    done, decision = result.changes
    assert (done.kind, done.quote, done.target) == ("done", FIRST, TASK)
    assert (decision.kind, decision.quote, decision.value) == ("decision", SECOND, "lunes 28")
    text = memory_review.spoken(TEXT)
    index = json.loads(json.dumps(memory_review.review(text, "r", result.changes)))
    assert index["version"] == 2
    records = memory_review.recall(text, "r", index)
    assert records == [(FIRST, (done,)), (SECOND, (decision,))]
    engine = Engine()
    engine.set_context(
        [
            dict(context_file="Tasks.txt", text=f"Hay que {TASK}. Hay que {OTHER}."),
            dict(meeting_id="a", title="Test", text=text, started_at="", memory=records),
        ]
    )
    pending = engine.process("¿Qué tareas nos quedan?", Preferences(enabled=True))[0].body
    assert OTHER in pending and TASK not in pending
    damaged = json.loads(json.dumps(index).replace(json.dumps(TASK), json.dumps(OTHER)))
    assert not any(hints for _, hints in memory_review.recall(text, "r", damaged))


@pytest.mark.parametrize("title", ["Nueva fecha de inauguración", "Plan de obras 2026-2027"])
def test_meeting_title_and_changes_share_one_request(api, title):
    module, calls, reply = api
    reply[0] = json.dumps(dict(changes=[DECISION], title=title))
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences())
    (request,) = calls
    assert result.title == title
    assert not result.error and [change.quote for change in result.changes] == [SECOND]
    schema = request["text"]["format"]["schema"]
    assert schema["required"] == ["changes", "title"]
    assert schema["properties"]["title"] == {"type": "string", "maxLength": 90}


@pytest.mark.parametrize(
    "title",
    [
        None,
        42,
        "",
        "AB",
        "x" * 91,
        "Contacto con nombre@example.org",
        "DNI 12345678",
        "DNI 12.345.678",
        "DNI12.345.678",
        "DNI 12.345.678Z",
        "Documento 1.234.567",
        "Identificación 1234567",
        "Registro 12 345 678",
        "Cédula 1.234.567-8",
        "A: Nueva fecha de inauguración",
        "“Nueva fecha de inauguración”",
        '"Nueva fecha de inauguración"',
        "Nueva fecha\nde inauguración",
        "Nueva fecha\x00 de inauguración",
    ],
)
def test_invalid_meeting_title_preserves_changes(api, title):
    module, calls, reply = api
    reply[0] = json.dumps(dict(changes=[DECISION], title=title))
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences())
    assert len(calls) == 1
    assert result.title == ""
    assert not result.error and [change.quote for change in result.changes] == [SECOND]


def test_invalid_items_do_not_discard_grounded_sibling(api):
    module, _, reply = api
    question = "¿Lo de la máquina de café ya quedó encaminado?"
    reply[0] = json.dumps(
        dict(
            changes=[
                dict(DONE, quote=question),
                dict(DONE, quote="Lo de la"),
                dict(DONE, quote="Ya terminó la máquina de café."),
                dict(DONE, matched_task="Otra tarea"),
                dict(DONE, subject="máqui", matched_task=""),
                dict(DONE, value=12),
                dict(DONE, extra=""),
                dict(DECISION, value="martes"),
                dict(DECISION, matched_task=TASK),
                None,
                DECISION,
            ]
        )
    )
    payload = module.ConsolidationInput(TEXT + "\n" + question, (TASK,))
    result = module.consolidate(payload, preferences())
    assert [change.quote for change in result.changes] == [SECOND]


def test_sensitive_data_removed_before_dispatch(api):
    module, calls, _ = api
    secrets = ("nombre@example.org", "API_KEY=sk-synthetic", "password: abc")
    text = "\n".join((TEXT, *secrets, *["Hola."] * 9000))
    labels = tuple(f"tema {i}" for i in range(60))
    module.consolidate(
        module.ConsolidationInput(text, secrets + labels, secrets + labels), preferences()
    )
    (request,) = calls
    assert request["store"] is False and request["model"] == "gpt-4.1-mini"
    assert request["max_output_tokens"] == 1200
    schema = request["text"]["format"]
    assert schema["strict"] and schema["schema"]["additionalProperties"] is False
    assert all(secret not in json.dumps(request) for secret in secrets)
    data = json.loads(request["input"])
    assert TEXT in data["transcript"] and len(data["transcript"]) <= 48000
    assert 0 < len(data["open_tasks"]) <= 40 and 0 < len(data["known_facts"]) <= 25


@pytest.mark.parametrize(
    "response,error",
    [
        ('{"changes":[],"changes":[]}', "invalid_response"),
        ("not json", "invalid_response"),
        (httpx.ReadTimeout("private"), "timeout"),
        (httpx.ConnectError("private"), "api_error"),
    ],
)
def test_failure_codes_and_no_retries(api, response, error):
    module, calls, reply = api
    reply[0] = response
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences())
    assert result.error == error and not result.changes and len(calls) == 1


def test_truncation_cannot_turn_question_into_evidence(api):
    module, _, reply = api
    partial = FIRST.rstrip(".")
    transcript = "x" * (47999 - len(partial)) + "\n" + partial + "?"
    reply[0] = json.dumps(dict(changes=[dict(DONE, quote=partial)]))
    result = module.consolidate(module.ConsolidationInput(transcript, (TASK,)), preferences())
    assert not result.changes


def test_exact_target_excludes_competing_heuristic(api):
    from here.intelligence.memory_changes import Change

    module, _, _ = api
    other = "reparar la máquina de café"
    text = memory_review.spoken(TEXT)
    result = module.consolidate(module.ConsolidationInput(TEXT, (TASK, other)), preferences())
    hints = (Change("done", "máquina de café", "", FIRST), *result.changes)
    records = memory_review.recall(text, "r", memory_review.review(text, "r", hints))
    engine = Engine()
    engine.set_context(
        [
            dict(context_file="Tasks.txt", text=f"Hay que {TASK}. Hay que {other}."),
            dict(meeting_id="a", title="Test", text=text, started_at="", memory=records),
        ]
    )
    assert engine.live_project_digest()[0] == (other,)


def test_no_credential(api, monkeypatch):
    module, calls, _ = api

    def missing():
        raise assistant_remote.ProviderConfigurationError("private")

    monkeypatch.setattr(assistant_remote, "require_provider_key", missing)
    result = module.consolidate(module.ConsolidationInput(TEXT), preferences())
    assert result.error == "missing_credential" and not calls


@pytest.fixture(
    params=[
        ("No envié el contrato.", "contrato"),
        ("Capaz ya envié el contrato.", "contrato"),
        ("Ya imprimí el menú.", "menú"),
        ("Ya terminé de revisar el contrato.", "contrato"),
        ("Ya terminé de firmar el contrato.", "contrato"),
        ("Ya envié el presupuesto.", "presupuesto"),
        ("El contrato es verde.", "contrato"),
        ("Hay que enviar el contrato.", "contrato"),
        ("Ya tengo que enviar el contrato.", "contrato"),
        ("El contrato ya es verde.", "contrato"),
        ("Ya envié el contrato de Ana.", "contrato", "enviar el contrato de Luis"),
        ("Ya envié el contrato.", "contrato", "enviar el control"),
        ("El pago del contrato es verde.", "contrato", "pagar el contrato"),
        ("Ya envié el contrato de la empresa.", "contrato", "enviar el contrato de la universidad"),
        ("Mañana enviamos el contrato.", "contrato"),
        ("Mañana por la mañana enviamos el contrato.", "contrato"),
        ("El lunes que viene a la mañana enviamos el contrato.", "contrato"),
        ("El lunes enviamos el contrato.", "contrato"),
        ("El contrato firmado es verde.", "contrato", "firmar el contrato"),
        ("Luego enviamos el contrato.", "contrato"),
        ("El pedido de materiales es urgente.", "materiales", "pedir materiales"),
        ("Ya envié el contrato 123.", "contrato", "enviar el contrato 456"),
        ("Ya envié el contrato azul.", "contrato", "enviar el contrato rojo"),
        ("Envié el contrato azul.", "contrato", "enviar el contrato rojo"),
        ("El contrato azul fue enviado.", "contrato", "enviar el contrato rojo"),
        ("Ya envié el contrato A123.", "contrato", "enviar el contrato B123"),
        ("Ya envié el contrato a123.", "contrato", "enviar el contrato a456"),
        ("El contrato 2026-123 fue enviado.", "contrato", "enviar el contrato 2026-123-1"),
        ("El contrato 2026-123 fue enviado.", "contrato", "enviar el contrato 123-2026"),
        ("El contrato 2026-123 fue enviado.", "contrato", "enviar el contrato 2026-123-B"),
        ("El contrato 2026/123 fue enviado.", "contrato", "enviar el contrato 123/2026"),
        ("El contrato 2026-123 y 456 fue enviado.", "contrato", "enviar el contrato 2026-123"),
        ("El contrato 2026‑123 fue enviado.", "contrato", "enviar el contrato 123‑2026"),
        ("El contrato 2026‑123 fue enviado.", "contrato", "enviar el contrato 2026‑123‑B"),
        (
            "El contrato 2026-123 y 456 fue enviado a las 10.",
            "contrato",
            "enviar el contrato 2026-123",
        ),
        ("Enviamos el contrato el lunes que viene.", "contrato"),
        ("La semana entrante enviamos el contrato.", "contrato"),
        (
            "Ya confirmé la reunión del 15 de mayo.",
            "reunión",
            "Confirmar la reunión del 16 de mayo",
        ),
        (
            "Ya confirmé la reunión de las 10:30.",
            "reunión",
            "Confirmar la reunión de las 15:30",
        ),
        ("Ayer acordamos que mañana enviamos el contrato.", "contrato"),
        ("Ya decidimos que el lunes que viene enviamos el contrato.", "contrato"),
        ("El lunes que viene enviamos el contrato que preparamos ayer.", "contrato"),
        ("Ya decidimos que enviamos el contrato.", "contrato"),
        ("Para el lunes que viene enviamos el contrato que firmé.", "contrato"),
        ("Para mañana enviamos el contrato que firmaron.", "contrato"),
        ("Para mañana enviamos el contrato que preparé.", "contrato"),
        ("Enviamos el contrato que firmé para mañana.", "contrato"),
        ("Mañana ya enviamos el contrato.", "contrato"),
        ("Pasado mañana ya enviamos el contrato.", "contrato"),
    ]
)
def invalid_closure(request):
    quote, subject, *override = request.param
    target = override[0] if override else "enviar el contrato"
    return memory_review.TargetedChange("done", subject, "", quote, target)


@pytest.mark.parametrize("kind", ["decision", "date", "budget", "commitment"])
def test_shortened_quote_cannot_hide_negation(api, kind):
    module, _, reply = api
    quote = "acordamos que la entrega sea el lunes."
    item = dict(DECISION, kind=kind, quote=quote, subject="entrega", value="lunes")
    reply[0] = json.dumps(dict(changes=[item]))
    result = module.consolidate(module.ConsolidationInput("No " + quote), preferences())
    assert not result.changes


def test_consolidator_rejects_contradictory_target(api, invalid_closure):
    module, _, reply = api
    change = invalid_closure
    item = dict(DONE, quote=change.quote, subject=change.subject, matched_task=change.target)
    reply[0] = json.dumps(dict(changes=[item]))
    payload = module.ConsolidationInput(change.quote, (change.target,))
    assert not module.consolidate(payload, preferences()).changes


def test_historical_v2_index_cannot_close_contradictory_target(invalid_closure):
    change = invalid_closure
    line = change.quote
    start = line.index(change.subject)
    # Construct the original wire format independently of today's stricter writer.
    rows = [[0, len(line), [[1, start, start + len(change.subject), 0, 0, change.target]]]]
    index = dict(version=2, revision="r", rows=rows, digest=memory_review._digest(line, "r", rows))
    notes = Notes()
    notes.prior[change.target] = "Proyecto"
    memory = Memory()
    for _, hints in memory_review.recall(line, "r", index):
        for hint in hints:
            memory.apply(hint, notes)
    assert change.target in notes.prior
    assert not memory.apply(change, notes)
    assert change.target in notes.prior


def test_prompt_models_synonym_target_and_multiple_changes(api):
    module, calls, _ = api
    module.consolidate(module.ConsolidationInput(TEXT, (TASK,)), preferences())
    prompt = calls[0]["instructions"]
    assert FIRST in prompt and TASK in prompt and "matched_task" in prompt
    assert "multiple" in prompt.casefold() and "sentence" in prompt.casefold()


def test_rejected_target_preserves_local_closure():
    quote = "Ya envié el contrato."
    wrong = memory_review.TargetedChange("done", "contrato", "", quote, "firmar el contrato")
    engine = Engine()
    engine.set_context(
        [
            dict(
                context_file="Tasks.txt",
                text="Hay que enviar el contrato. Hay que firmar el contrato.",
            ),
            dict(
                meeting_id="a", title="Test", text=quote, started_at="", memory=[(quote, (wrong,))]
            ),
        ]
    )
    assert engine.live_project_digest()[0] == ("firmar el contrato",)


def test_target_titles_and_shortened_quotes_round_trip(api):
    module, _, reply = api
    first = "Lo de la máquina de café ya quedó resuelto por escrito."
    second = "Genial, y las copias del menú ya salieron de la imprenta."
    text = f"Speaker A: {first}\nSpeaker B: {second}"
    reply[0] = json.dumps(
        dict(
            changes=[
                dict(DONE, subject=TASK, quote=first),
                dict(
                    DONE, subject=OTHER, matched_task=OTHER, quote=second.removeprefix("Genial, ")
                ),
            ]
        )
    )
    result = module.consolidate(module.ConsolidationInput(text, (TASK, OTHER)), preferences())
    assert [(c.quote, c.subject) for c in result.changes] == [
        (first, first[:-1]),
        (second, second[:-1]),
    ]
    spoken = memory_review.spoken(text)
    index = json.loads(json.dumps(memory_review.review(spoken, "r", result.changes)))
    assert index["version"] == 2
    records = memory_review.recall(spoken, "r", index)
    assert records == [(first, result.changes[:1]), (second, result.changes[1:])]
    engine = Engine()
    engine.set_context(
        [
            dict(context_file="Tasks.txt", text=f"Hay que {TASK}. Hay que {OTHER}."),
            dict(meeting_id="a", title="Test", text=spoken, started_at="", memory=records),
        ]
    )
    assert engine.live_project_digest()[0] == ()


@pytest.mark.parametrize(
    "text", ["No, ya envié el contrato.", "Ayer ya envié el contrato. Sí, ya envié el contrato."]
)
def test_partial_evidence_requires_unique_affirmative_sentence(api, text):
    module, _, reply = api
    target = "enviar el contrato"
    change = dict(DONE, quote="ya envié el contrato.", subject=target, matched_task=target)
    reply[0] = json.dumps(dict(changes=[change]))
    assert not module.consolidate(module.ConsolidationInput(text, (target,)), preferences()).changes


@pytest.mark.parametrize(
    "quote,target",
    [
        ("La máquina de café es verde.", TASK),
        ("La lista de clientes es verde.", "enviar la lista de clientes"),
    ],
)
def test_noun_is_not_a_completion_cue(api, quote, target):
    module, _, reply = api
    reply[0] = json.dumps(
        dict(changes=[dict(DONE, quote=quote, subject=target, matched_task=target)])
    )
    payload = module.ConsolidationInput(quote, (target,))
    assert not module.consolidate(payload, preferences()).changes


@pytest.mark.parametrize(
    "quote",
    [
        "El contrato fue enviado.",
        "El contrato está enviado.",
        "Ya envié el contrato para mañana.",
        "Ya envié el contrato para el lunes que viene.",
        "El contrato fue enviado para la semana entrante.",
        "Ayer enviamos el contrato azul.",
        "Esta mañana envié el contrato.",
        "El contrato fue enviado esta mañana.",
        "El lunes pasado enviamos el contrato.",
        "Ayer enviamos el contrato para mañana.",
        "Esta mañana enviamos el contrato para mañana.",
        "Ya enviamos el contrato para mañana.",
        "Ayer envié el contrato dos horas después.",
        "Acordamos que el contrato fue enviado.",
        "Ayer envié el contrato 2 horas después.",
        "Decidimos que hemos enviado el contrato.",
        "Acordamos que el contrato está enviado.",
    ],
)
def test_completed_contract_has_affirmative_evidence(api, quote):
    _assert_completed_contract(api, quote, "enviar el contrato")


@pytest.mark.parametrize("identifier", ["2026-123", "2026-123-B", "2026/123"])
def test_exact_contract_id_closes_target(api, identifier):
    _assert_completed_contract(
        api, f"El contrato {identifier} fue enviado.", f"enviar el contrato {identifier}"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "El contrato 2026-123 fue enviado a las 10.",
        "El contrato 2026-123 fue enviado el 15 de mayo.",
        "El contrato 2026‑123 fue enviado.",
    ],
)
def test_contract_id_preserved_across_times_and_hyphens(api, quote):
    _assert_completed_contract(api, quote, "enviar el contrato 2026-123")


@pytest.mark.parametrize("when", ["mañana", "pasado mañana"])
@pytest.mark.parametrize("confirmed", ["mañana", "pasado mañana"])
@pytest.mark.parametrize("path", ["consolidate", "apply"])
def test_targeted_meeting_confirmation_requires_matching_day(api, when, confirmed, path):
    target = f"confirmar la reunión de {when}"
    quote = f"Ya confirmé la reunión de {confirmed}."
    change = memory_review.TargetedChange("done", "reunión", "", quote, target)
    matches = when == confirmed
    if path == "consolidate":
        module, _, reply = api
        item = dict(DONE, subject="reunión", quote=quote, matched_task=target)
        reply[0] = json.dumps(dict(changes=[item]))
        result = module.consolidate(module.ConsolidationInput(quote, (target,)), preferences())
        assert result.changes == ((change,) if matches else ())
    else:
        notes = Notes()
        notes.prior[target] = "Proyecto"
        assert Memory().apply(change, notes) == matches
        assert (target in notes.prior) != matches


def _assert_completed_contract(api, quote, target):
    module, _, reply = api
    item = dict(DONE, subject="contrato", quote=quote, matched_task=target)
    reply[0] = json.dumps(dict(changes=[item]))
    result = module.consolidate(module.ConsolidationInput(quote, (target,)), preferences())
    assert result.changes == (memory_review.TargetedChange("done", "contrato", "", quote, target),)
    index = memory_review.review(quote, "r", result.changes)
    [(line, (change,))] = memory_review.recall(quote, "r", index)
    assert line == quote
    notes = Notes()
    notes.prior[target] = "Proyecto"
    assert Memory().apply(change, notes)
    assert target not in notes.prior
