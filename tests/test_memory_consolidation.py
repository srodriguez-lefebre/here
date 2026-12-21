"""Exercise the actual worker, project save and reload without audio or network."""

import json

import pytest
from here.application import ApplicationSnapshot, ApplicationState
from here.intelligence import memory_semantic
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_notes import Notes
from here.intelligence.assistant_types import Preferences
from here.intelligence.memory_changes import Change
from here.intelligence.memory_signals import parse
from here.intelligence.memory_state import Memory
from here.memory.service import MemoryService
from here.ui.assistant_session import _context
from memory_fixtures import MEETING_ID, make_session
from test_assistant_flow import assistant as assistant
from test_projects_flow import home as home

LOCAL = Preferences(enabled=True)


@pytest.fixture(
    params=[
        "De mañana ya enviamos el contrato.",
        "Del próximo lunes ya enviamos el contrato.",
        "Para el lunes que viene enviamos el contrato que firmé.",
        "Para mañana enviamos el contrato que firmaron.",
        "Para mañana enviamos el contrato que preparé.",
        "Enviamos el contrato que firmé para mañana.",
        "Mañana ya enviamos el contrato.",
        "Pasado mañana ya enviamos el contrato.",
    ]
)
def future_delivery(request):
    return request.param


@pytest.mark.parametrize("reload", [False, True])
def test_future_delivery_keeps_task_open(future_delivery, reload):
    engine = Engine()
    opening = "Hay que enviar el contrato."
    if reload:
        engine.set_context(
            [
                dict(
                    meeting_id="a",
                    started_at="",
                    title="Sesión",
                    text=f"{opening} {future_delivery}",
                )
            ]
        )
    else:
        engine.process(opening, LOCAL)
        engine.process(future_delivery, LOCAL)
    assert "enviar el contrato" in engine.live_project_digest()[0]


def test_ordinary_change_cannot_close_future_delivery(future_delivery):
    notes = Notes()
    notes.prior["enviar el contrato"] = "Proyecto"
    assert not Memory().apply(Change("done", "contrato", "", future_delivery), notes)
    assert "enviar el contrato" in notes.prior


@pytest.mark.parametrize("when", ["Mañana", "Pasado mañana"])
def test_future_time_is_not_a_person(when):
    assert not parse(f"{when} ya enviamos el contrato.")


@pytest.mark.parametrize("mode", ["live", "live_prior", "replay"])
@pytest.mark.parametrize(
    "when,confirmed",
    [
        ("de mañana", "de mañana"),
        ("de mañana", "de pasado mañana"),
        ("de pasado mañana", "de mañana"),
        ("de pasado mañana", "de pasado mañana"),
        ("del lunes que viene", "del lunes que viene"),
        ("de la próxima semana", "de la próxima semana"),
        ("del próximo lunes", "del próximo lunes"),
    ],
)
def test_confirmed_future_meeting_closes_task(when, confirmed, mode):
    from here.intelligence import memory_review

    engine = Engine()
    task = f"confirmar la reunión {when}"
    opening = f"Hay que {task}."
    confirmation = f"Ya confirmé la reunión {confirmed}."
    if mode == "replay":

        def entry(text, mid):
            index = json.loads(json.dumps(memory_review.review(text, mid)))
            records = memory_review.recall(text, mid, index)
            return dict(meeting_id=mid, started_at=mid, title="Sesión", text=text, memory=records)

        prior = entry(opening, "a")
        engine.set_context([prior])
        assert task in engine.live_project_digest()[0]
        engine.set_context([prior, entry(confirmation, "b")])
    else:
        if mode == "live_prior":
            engine.set_context([dict(context_file="Tareas.txt", text=opening)])
        else:
            engine.process(opening, LOCAL)
        assert task in engine.live_project_digest()[0]
        engine.process(confirmation, LOCAL)
    assert engine.live_project_digest()[0] == (() if when == confirmed else (task,))


def test_automatic_enrichment_keeps_project_items_out_of_unsolicited_cards():
    engine = Engine()
    engine.set_context([dict(context_file="Otro.txt", text="Hay que reservar el salón.")])
    engine.process("Hay que revisar el plano.", LOCAL)
    done = Change("done", "el plano", "", "Dimos por terminado el plano.")
    (update,), changed = engine.enrich([done], refresh=True)
    assert changed and "salón" not in update.body and "Otro" not in update.body
    assert "salón" in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body


def test_remote_update_survives_save_only_as_final_grounded_evidence(
    assistant, home, tmp_path, qtbot, monkeypatch
):
    phrase = "La responsable del diseño quedó definida, es Julia."
    other = "Después seguimos con lo personal"
    calls = []

    def interpret(fragments, prefs, cancelled):
        calls.append(fragments)
        return [Change("owner", "diseño", "Julia", phrase)]

    monkeypatch.setattr(memory_semantic, "interpret", interpret)
    project = home._projects.create("Equipo")
    home._load_project(project)
    assistant.set_project(project)
    assistant._apply_preferences(Preferences(enabled=True, ai=True, live_memory=True))
    assistant.begin()
    assistant.feed(other)
    assistant.feed(phrase)
    qtbot.waitUntil(lambda: bool(calls) and not assistant._memory_job and not assistant.work)
    assert calls == [(phrase,)]
    question = "¿Quién se encarga del diseño?"
    assistant.feed(question)
    qtbot.waitUntil(lambda: bool(assistant.current and "Julia" in assistant.current.body))
    assistant.end()
    home.memory_hints = assistant.take_hints
    home._capturing = {"project_id": project, "mode": "live"}
    text = f"{other}.\n{phrase}\nHay que confirmar la reserva.\nLa reserva ya quedó confirmada."
    source = make_session(tmp_path / "test", meeting_id=MEETING_ID, transcript_text=text)
    memory = MemoryService(home._projects.root)
    assert memory.ingest_session(source.directory).status == "inserted"
    home.set_snapshot(
        ApplicationSnapshot(state=ApplicationState.COMPLETED, session_dir=source.directory)
    )
    home.memory_ingested(MEETING_ID)
    qtbot.waitUntil(lambda: not home._jobs.busy, timeout=10000)
    assert not assistant.take_hints(project)
    data = home._projects.get(MEETING_ID)
    assert "Julia" not in json.dumps(data["memory_review"])
    engine = Engine()
    engine.set_context(_context(home._controller, project))
    (answer,) = engine.process(question, LOCAL)
    assert "Julia" in answer.body and answer.meeting_id == MEETING_ID
    assert "reserva" not in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body
    home._projects.update(MEETING_ID, highlights=[dict(private=True, start=0, end=1)])
    assert not _context(home._controller, project)
    assert calls == [(phrase,)]


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("verb", ["revisé", "firmé"])
def test_completion_requires_matching_action_and_expires_commitment(reload, verb):
    lines = [
        "Hay que enviar el contrato.",
        f"Ya {verb} el contrato.",
        "Lucía se compromete a enviar el informe.",
        "Lucía ya envió el informe.",
    ]
    engine = Engine()
    if reload:
        engine.set_context(
            [dict(meeting_id="a", started_at="", title="Sesión", text=" ".join(lines))]
        )
    else:
        for line in lines:
            engine.process(line, LOCAL)
    pending = engine.process("¿Qué tareas nos quedan?", LOCAL)[0].body
    assert "enviar el contrato" in pending
    assert not any(
        "informe" in card.body for card in engine.process("¿Qué compromisos asumimos?", LOCAL)
    )


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("verb,pending", [("revisar", True), ("firmar", True), ("enviar", False)])
def test_specific_action_after_auxiliary(reload, verb, pending):
    from here.intelligence import memory_review

    engine = Engine()
    lines = ["Hay que enviar el contrato.", f"Ya terminé de {verb} el contrato."]
    if reload:
        text = " ".join(lines)
        index = memory_review.review(text, "r")
        records = memory_review.recall(text, "r", index)
        assert [line for line, _ in records] == lines
        engine.set_context(
            [dict(meeting_id="a", started_at="", title="Sesión", text=text, memory=records)]
        )
    else:
        for line in lines:
            engine.process(line, LOCAL)
    answer = engine.process("¿Qué tareas nos quedan?", LOCAL)[0].body
    assert ("enviar el contrato" in answer) is pending


@pytest.mark.parametrize("identifier", ["123-2026", "2026-123-B", "2026/123"])
def test_local_closure_keeps_compound_identifiers_atomic(identifier):
    engine = Engine()
    engine.process(f"Hay que enviar el contrato {identifier}.", LOCAL)
    engine.process("Ya envié el contrato 2026-123.", LOCAL)
    assert identifier in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body


@pytest.mark.parametrize("when", ["a las 10:30 hs", "el 15 de mayo del 2026", "a las 10 pm"])
def test_local_contract_id_ignores_incidental_time(when):
    engine = Engine()
    engine.process("Hay que enviar el contrato 2026-123.", LOCAL)
    engine.process(f"Ya envié el contrato 2026‑123 {when}.", LOCAL)
    assert "2026-123" not in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body


@pytest.mark.parametrize(
    "scheduled,reported",
    [
        ("del 16 de mayo", "del 15 de mayo"),
        ("de las 15:30", "de las 10:30"),
        ("de las 15:10", "de las 10:15"),
    ],
)
def test_local_meeting_completion_preserves_schedule(scheduled, reported):
    engine = Engine()
    task = f"confirmar la reunión {scheduled}"
    engine.process(f"Hay que {task}.", LOCAL)
    engine.process(f"Ya confirmé la reunión {reported}.", LOCAL)
    assert task in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body
    engine.process(f"Ya confirmé la reunión {scheduled}.", LOCAL)
    assert task not in engine.process("¿Qué pendientes quedan?", LOCAL)[0].body
