"""Here Dev's live memory consent and background dispatch with synthetic speech."""

import json
from dataclasses import asdict, replace
from threading import Event, get_ident

import pytest
from here.intelligence import assistant_remote, memory_semantic
from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_preferences import load, project_file, save
from test_assistant_flow import assistant as assistant

PREFS = Preferences(enabled=True, ai=True, live_memory=True)
DONE = "Dimos por confirmada la reserva del hotel."
BUDGET = "Para el presupuesto acordamos un tope de mil pesos."


def test_live_memory_requires_separate_consent_and_ai_revocation_clears_it(
    assistant, qtbot, tmp_path
):
    previous = Preferences(enabled=True, ai=True, meeting_context=True, web=True)
    assert not previous.live_memory
    old = asdict(previous)
    old.pop("live_memory")
    path = project_file(tmp_path, "earlier")
    path.write_text(json.dumps(old), encoding="utf-8")
    assert load(path) == previous
    dialog = AssistantDialog(assistant.host, load(path), [], assistant._source, assistant._vote)
    qtbot.addWidget(dialog)
    dialog.show()
    control = dialog.live_memory
    assert "memoria" in control.text().casefold() and not control.isChecked()
    control.click()
    assert save(path, dialog.preferences())
    assert load(path) == replace(previous, live_memory=True)
    dialog.ai.click()
    assert not control.isEnabled() and not control.isChecked()
    dialog.ai.click()
    assert control.isEnabled() and not dialog.preferences().live_memory
    path.write_text(json.dumps(old | {"live_memory": 1}), encoding="utf-8")
    assert not load(path).live_memory


@pytest.fixture
def dispatch(monkeypatch):
    calls = []
    entered, release = Event(), Event()
    gui = get_ident()

    def interpret(fragments, prefs, cancelled):
        thread = get_ident()
        calls.append((fragments, prefs, cancelled, thread))
        entered.set()
        if thread != gui:
            release.wait(5)
        return []

    monkeypatch.setattr(memory_semantic, "interpret", interpret)
    monkeypatch.setattr(assistant_remote, "lookup", lambda *args, **kwargs: None)
    try:
        yield calls, entered
    finally:
        release.set()


def test_only_confirmed_live_changes_share_one_worker_call_and_pause_cancels(
    assistant, qtbot, dispatch
):
    calls, entered = dispatch
    assistant._apply_preferences(PREFS)
    assistant.set_context(
        [
            {"context_file": "Contexto-Test.txt", "text": "Hay que preparar el informe."},
            {
                "meeting_id": "prior",
                "title": "Proyecto",
                "started_at": "2026-01-01",
                "text": "La fecha de entrega se pasó al viernes.",
            },
        ]
    )
    assistant.feed("Hay que firmar la orden.", final=False)
    assistant.feed("La reserva ya quedó confirmada.")
    assistant.feed("El presupuesto pasó de 1000 a 1500 pesos.")
    assistant.feed(DONE)
    assistant.feed("Estuvo lindo el fin de semana.")
    qtbot.wait(100)
    assert not entered.is_set()
    assistant.feed(BUDGET)
    assistant.feed("¿Qué pendientes nos quedan?")
    qtbot.waitUntil(entered.is_set, timeout=3500)
    [(fragments, prefs, cancelled, thread)] = calls
    assert fragments == (DONE, BUDGET)
    assert prefs == PREFS and thread != get_ident()
    assert not cancelled.is_set()
    assistant.pause(True)
    qtbot.waitUntil(cancelled.is_set, timeout=1000)


@pytest.mark.parametrize(
    "prefs",
    [
        replace(PREFS, enabled=False),
        replace(PREFS, live_memory=False, meeting_context=True),
        replace(PREFS, ai=False),
        replace(PREFS, requests=0),
    ],
    ids=["disabled", "recall-only", "no-ai", "no-quota"],
)
def test_live_memory_permission_and_quota_before_dispatch(assistant, qtbot, dispatch, prefs):
    calls, _ = dispatch
    assistant._apply_preferences(prefs)
    assistant.feed(DONE)
    qtbot.wait(1700)
    assert not calls


def test_pause_discards_unsent_batch_even_after_resume(assistant, qtbot, dispatch):
    calls, _ = dispatch
    assistant._apply_preferences(PREFS)
    assistant.feed(DONE)
    qtbot.waitUntil(lambda: not assistant.work)
    assistant.pause(True)
    assistant.feed(BUDGET)
    assistant.pause(False)
    qtbot.wait(1700)
    assert not calls
