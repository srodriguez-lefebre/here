"""Home, Library and the real local catalog share project scope."""

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.memory.service import MemoryService
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.main_window import MainWindow
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog


@pytest.fixture
def home(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    adapter = ApplicationUiAdapter(
        FakeApplicationController(), tmp_path, memory_service=MemoryService(tmp_path / "catalog")
    )
    window = MainWindow(adapter, VisualPreferences(settings))
    qtbot.addWidget(window)
    window.show()
    yield window
    qtbot.waitUntil(lambda: not window._jobs.busy, timeout=10000)


def test_project_switch_keeps_capture_and_library_together(home, qtbot):
    project = home._projects.create("Órbita", glossary="Vía = Ruta")
    home._load_project(project)
    assert home.capture_options()["glossary"] == "Vía = Ruta"
    assert home.project_bar.selector.currentData() == project
    assert home.library.project_selector.currentData() == project
    home.tabs.setCurrentWidget(home.library)
    selector = home.library.project_selector
    selector.setCurrentIndex(selector.findData("general"))
    assert home.capture_options()["project_id"] == "general"
    assert home.capture_options()["glossary"] == ""
    assert home.project_bar.selector.currentData() == "general"
    home.tabs.setCurrentIndex(0)
    selector = home.project_bar.selector
    selector.setCurrentIndex(selector.findData(project))
    assert home.library.project_selector.currentData() == project


def test_import_into_active_project_and_filter_library(home, qtbot, tmp_path, monkeypatch):
    path = tmp_path / "sintetico.wav"
    sf.write(path, np.sin(np.arange(16000) / 9) * 0.5, 8000)
    project = home._projects.create("Órbita")
    home._load_project(project)
    library = home.library
    home.tabs.setCurrentWidget(library)
    qtbot.waitUntil(lambda: not home._jobs.busy, timeout=10000)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(path), ""))
    with qtbot.waitSignal(library._clips.imported, timeout=10000) as imported:
        library._audio_import.click()
    (meeting_id,) = imported.args
    qtbot.waitUntil(lambda: library._clips.wave.source is not None, timeout=10000)
    assert home.project_meeting_ids() == (meeting_id,)
    assert library._clips.wave.source.duration == 2
    assert library._clips.isVisible()
    assert library._detail.meeting.id == meeting_id
    library.close_detail()
    selector = library.project_selector
    selector.setCurrentIndex(selector.findData("general"))
    qtbot.waitUntil(lambda: not home._jobs.busy, timeout=10000)
    assert not home.project_meeting_ids()
    assert library._results.rowCount() == 0
    selector.setCurrentIndex(selector.findData(project))
    qtbot.waitUntil(lambda: library._results.rowCount() == 1, timeout=10000)
    assert library._meeting_id(library._items[0]) == meeting_id


def test_audio_only_can_be_transcribed_from_the_reader(home, qtbot, tmp_path, monkeypatch):
    from uuid import uuid4

    from here.memory.artifacts import file_hash
    from here.memory.models import AudioAsset, Meeting, MeetingStatus
    from here.transcription.client import TranscriptionResult
    from PySide6.QtWidgets import QMessageBox

    mid = str(uuid4())
    root = tmp_path / "catalog"
    path = root / "meetings" / mid / "audio.wav"
    path.parent.mkdir(parents=True)
    sf.write(path, np.zeros(8000), 8000)
    service = MemoryService(root)
    with service._operation() as repo, repo.transaction():
        repo.insert_meeting(Meeting(mid, status=MeetingStatus.COMPLETED))
        repo.insert_audio_asset(
            AudioAsset(
                str(uuid4()),
                mid,
                path.relative_to(root).as_posix(),
                path.stat().st_size,
                file_hash(path),
                "PCM_16",
                8000,
                1,
                1000,
            )
        )
    text = "Buenas tardes. Acordamos revisar el plan."
    monkeypatch.setattr(
        "here.memory.clips.transcribe_recording_session",
        lambda *a, **kw: TranscriptionResult(text, text),
    )
    monkeypatch.setattr(
        "here.memory.clips.resolve_transcription_models", lambda **kw: ("fake", "", False)
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    home.tabs.setCurrentWidget(home.library)
    qtbot.waitUntil(lambda: not home._jobs.busy, timeout=10000)
    home.library._open_detail(mid)
    panel = home.library._clips
    qtbot.waitUntil(lambda: panel.wave.source is not None, timeout=10000)
    assert not panel.wave.source.meeting.active_revision_id
    panel._process(False)
    qtbot.waitUntil(lambda: not home._jobs.busy, timeout=10000)
    detail = service.get_meeting(mid)
    assert detail.meeting.active_revision_id
    assert detail.meeting.title == "Acordamos revisar el plan"
    assert home._projects.get(mid)["summary"] == "Acordamos revisar el plan."
    assert path.is_file()


def test_capture_ingest_uses_start_scope_and_preserves_manual_title(home, qtbot, tmp_path):
    from here.application import ApplicationSnapshot, ApplicationState
    from here.memory.models import MeetingPatch
    from memory_fixtures import MEETING_ID, make_session

    project = home._projects.create("Mercurio", capture={"mode": "live", "interval_seconds": 120})
    home._load_project(project)
    assert home.capture_options()["interval_seconds"] == 120
    home.start_new_recording()
    home.set_snapshot(home._controller.snapshot)
    home.mark_moment()
    home.accept_live_text("Hola. Revisemos los pendientes.")
    source = make_session(tmp_path / "fuente", meeting_id=MEETING_ID)
    memory = MemoryService(home._projects.root)
    assert memory.ingest_session(source.directory).status == "inserted"
    home.set_snapshot(
        ApplicationSnapshot(state=ApplicationState.COMPLETED, session_dir=source.directory)
    )
    home.memory_ingested(MEETING_ID)
    qtbot.waitUntil(lambda: not home._jobs.busy)
    fields = home._projects.get(MEETING_ID)
    assert fields["project_id"] == project and fields["summary"] and fields["tags"]
    assert len(fields["highlights"]) == 1
    assert home._projects.budget(project)[1] > 0
    current = memory.get_meeting(MEETING_ID).meeting
    memory.update_meeting(MEETING_ID, MeetingPatch(title="Manual"), current.row_version)
    home.memory_ingested(MEETING_ID)
    qtbot.waitUntil(lambda: not home._jobs.busy)
    assert memory.get_meeting(MEETING_ID).meeting.title == "Manual"
    assert home._projects.get(MEETING_ID)["highlights"] == fields["highlights"]


def test_project_budget_stops_remote_start_but_keeps_audio_available(home):
    project = home._projects.create("Cupo", rate=1.0, limit=0.001, capture={"mode": "deferred"})
    home._load_project(project)
    assert home.capture_options()["remaining_seconds"] == 0
    home.start_new_recording()
    assert not home._controller.snapshot.has_active_work
    home.capture.mode.setCurrentIndex(home.capture.mode.findData("audio_only"))
    assert home.capture_options()["remaining_seconds"] is None
    home.start_new_recording()
    assert home._controller.snapshot.has_active_work
