"""Home integration contracts against an isolated, synthetic library."""

from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.main_window import MainWindow
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings


def test_new_home_is_private_by_default(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    core = FakeApplicationController()
    home = MainWindow(ApplicationUiAdapter(core, tmp_path), VisualPreferences(settings))
    qtbot.addWidget(home)
    options = home.capture_options()
    assert options["project_id"] == "general"
    assert options["mode"] == "audio_only"
    assert options["interval_seconds"] > 0
    assert options["glossary"] == ""
    assert home.project_meeting_ids() == ()
    home.mark_moment()
    home.accept_live_text("Buenas. Hoy acordamos revisar la propuesta.")
    with qtbot.waitSignal(home.assistantRequested):
        home.assistantRequested.emit()
    assert core.command_log == []


def test_home_meeting_workspace_is_removed_with_the_meeting(tmp_path):
    from contextlib import closing

    from here.memory.database import open_library
    from here.memory.projects import ProjectStore
    from here.memory.service import MemoryService
    from memory_fixtures import MEETING_ID, make_session

    service = MemoryService(tmp_path / "catalog", sessions_root=tmp_path / "sessions")
    meeting_id = MEETING_ID
    source = make_session(tmp_path / "synthetic", meeting_id=meeting_id)
    assert service.ingest_session(source.directory).status == "inserted"
    store = ProjectStore(service.data_dir)
    project = store.create("Prueba")
    store.update(
        meeting_id,
        project_id=project,
        notes="Nota de prueba",
        highlights=[dict(start=0, end=10, private=True)],
    )
    store.charge(meeting_id, 60)
    assert store.budget(project)[1] > 0
    assert service.delete_meeting(meeting_id).status == "completed"
    assert store.ids(project) == ()
    assert store.budget(project)[1] == 0
    with closing(open_library(service.data_dir)) as db:
        assert not db.execute("SELECT * FROM project_meetings").fetchall()
