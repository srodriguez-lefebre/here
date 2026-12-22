"""Offline checks across the recording, project and library boundaries."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from here.application.models import ApplicationEvent, ApplicationState, EventKind
from here.intelligence.assistant_types import Card, Preferences
from here.memory.service import MemoryService
from here.ui import assistant_halo
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID
from PySide6.QtCore import QSettings
from test_dual_realtime_integration import _final_consent, _ingest_final
from test_memory_consolidator_ai import DONE, TASK, TEXT
from test_memory_consolidator_ai import api as api
from test_projects_flow import home as home


def test_desktop_saves_last_halo_contribution_after_recording_ends(
    owned_desktops, qapp, qtbot, tmp_path, monkeypatch
):
    now = 10000.0
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: now)
    memory = MemoryService(tmp_path)
    core = FakeApplicationController()
    adapter = ApplicationUiAdapter(
        core,
        tmp_path,
        memory_service=memory,
        diagnostics_service=SimpleNamespace(devices=lambda: ()),
    )
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    desktop = HereDesktop(qapp, adapter, settings=settings)
    window = desktop.main_window
    halo = desktop.assistant
    assert halo is not None
    try:
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
        window.capture.load({"mode": "realtime"})
        window._capturing = window.capture_options()
        project = window.current_project_id
        halo.prefs = Preferences(enabled=True)
        mid = str(uuid4())
        memory.begin_capture(mid)
        core.set_state(ApplicationState.PREPARING)
        core.set_state(ApplicationState.RECORDING)
        qtbot.waitUntil(lambda: halo.active and not desktop.jobs.busy)
        now += 60
        core.set_state(ApplicationState.PAUSED)
        qtbot.waitUntil(lambda: halo.paused)
        now += 90
        core.set_state(ApplicationState.RECORDING)
        qtbot.waitUntil(lambda: not halo.paused)
        now += 15
        halo._present(Card("questions", "Hora", "Son las tres.", origin="¿Qué hora es?"))
        halo._present(
            Card("questions", "Cupo horario alcanzado", "Solo local.", intent="budget_notice")
        )

        core.set_state(ApplicationState.STOPPING)
        qtbot.waitUntil(lambda: not halo.active)
        cards = halo.contributions(project)
        assert len(cards) == 1 and cards[0]["offset_seconds"] == 75
        memory.finish_capture(mid)
        core.publish(
            ApplicationEvent(
                EventKind.MEMORY_INGESTED, ApplicationState.STOPPING, details={"meeting_id": mid}
            )
        )
        core.set_state(ApplicationState.COMPLETED)
        qtbot.waitUntil(lambda: not desktop.jobs.busy and not window._capturing)
        view = window.library
        window.tabs.setCurrentWidget(view)
        window.show()
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
        view._open_detail(mid)
        qtbot.waitUntil(lambda: view._detail is not None)
        assert view._halo_toggle.text() == "Aportaciones de Halo (1)"
        view._halo_toggle.click()
        assert view._halo_list.isVisible() and view._halo_list.count() == 1
        assert view._halo_list.item(0).text() == (
            "01:15 · Preguntas · Hora\nReconoció: «¿Qué hora es?»\nSon las tres."
        )

        # Without a live session there is no Halo.begin() to reset the previous cards.
        assert window._projects is not None
        for mode in ("audio_only", "deferred"):
            other = str(uuid4())
            memory.begin_capture(other)
            memory.finish_capture(other)
            window._capturing = dict(project_id=project, mode=mode)
            window.memory_ingested(other)
            qtbot.waitUntil(lambda: not desktop.jobs.busy)
            saved = window._projects.get(other)
            assert saved["project_id"] == project
            assert not saved.get("halo_contributions")
    finally:
        halo.shutdown()


@pytest.mark.parametrize("manual", [False, True])
def test_library_title_and_memory_from_one_consolidation(home, tmp_path, api, qtbot, manual):
    _, calls, reply = api
    title = "Revisión de presupuesto del local"
    reply[0] = json.dumps(dict(changes=[DONE], title=title))
    store = home._projects
    project = store.create("Local")
    _final_consent(store, project, True)
    _ingest_final(tmp_path, store, MEETING_ID, f"Hay que {TASK}.")
    store.update(MEETING_ID, project_id=project)
    mid = OTHER_MEETING_ID
    _ingest_final(tmp_path, store, mid, TEXT)
    original = MemoryService(store.root).get_meeting(mid).meeting.title
    store.update(mid, project_id=project, manual_title=manual)

    store.finish(home._controller, mid, project=project, folder=original)

    assert len(calls) == 1
    assert store.get(mid)["memory_review"]["version"] == 2
    view = home.library
    view._open_detail(mid)
    qtbot.waitUntil(lambda: view._detail is not None)
    assert view._title.text() == (original if manual else title)
