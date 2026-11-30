"""Exercise moving and deleting library data through the production Settings UI."""

import re

import pytest
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config.paths import configuration_paths, get_preferences_path
from here.config.preferences import PreferencesService
from here.memory.models import MeetingPatch
from here.memory.service import MemoryService
from here.ui.gui import create_production_desktop
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QLabel,
    QMessageBox,
)
from test_ui_settings import _activate, _isolate_settings

pytestmark = pytest.mark.usefixtures("owned_desktops")

MOVE = r"^(mover( la)? biblioteca|cambiar carpeta|move library)(…|\.\.\.)?$"
DELETE = r"^(eliminar( la)? reuni[oó]n( seleccionada)?|delete meeting)(…|\.\.\.)?$"
CANCEL = r"^(cancelar|cancel|no)$"
CONFIRM = r"^(confirmar|eliminar|borrar|delete|yes|s[ií])$"
SELECTED = "Reunión sintética para borrar"
OTHER = "Reunión sintética para conservar"


@pytest.fixture
def library_roots(monkeypatch, tmp_path):
    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    start = tmp_path / "starting cwd"
    start.mkdir()
    monkeypatch.chdir(start)
    source, intermediate, target = (tmp_path / f"library {name}" for name in "ABC")
    PreferencesService().update(data_dir=source)
    memory = MemoryService(source)
    for meeting_id, folder, title in (
        (MEETING_ID, "selected", SELECTED),
        (OTHER_MEETING_ID, "unrelated", OTHER),
    ):
        session = make_session(source / "sessions" / folder, meeting_id=meeting_id)
        assert memory.ingest_session(session.directory).status == "inserted"
        meeting = memory.get_meeting(meeting_id).meeting
        memory.update_meeting(meeting_id, MeetingPatch(title=title), meeting.row_version)

    (source / ".env").write_bytes(b"OPENAI_API_KEY=synthetic-retained-value\n")
    external = tmp_path / "external-sentinel.txt"
    external.write_bytes(b"unrelated external data")
    return source, intermediate, target, external


def _open_desktop_settings(qtbot, action):
    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^(ajustes|settings)(…|\.\.\.)?$")
    assert any(
        isinstance(widget, QAbstractButton)
        and widget.isVisible()
        and re.search(action, widget.text(), re.I)
        for widget in QApplication.allWidgets()
    ), f"Settings must expose the library action matching {action!r}"

    # Opening Settings queues the first meeting page on the next Qt event turn.
    # Idle alone can be true before that queued worker has even started.
    qtbot.waitUntil(
        lambda: not desktop.jobs.busy
        and any(
            isinstance(widget, QComboBox)
            and widget.isVisible()
            and widget.isEnabled()
            and widget.findText(SELECTED) >= 0
            for widget in QApplication.allWidgets()
        )
    )
    return desktop


def test_settings_move_cancel_then_accept_and_restart_on_verified_library(
    library_roots, tmp_path, monkeypatch, qtbot
):
    source, target, _, external = library_roots
    fixed = get_preferences_path()
    original_settings = fixed.read_bytes()
    original_audio = (source / "sessions" / "selected" / "audio.wav").read_bytes()
    original_env = (source / ".env").read_bytes()
    chosen = iter(("", str(target)))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_kw: next(chosen))
    quit_calls = []
    monkeypatch.setattr(QApplication, "quit", lambda _app: quit_calls.append(True))
    desktop = _open_desktop_settings(qtbot, MOVE)

    _activate(qtbot, MOVE)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert configuration_paths().data_dir == source
    assert fixed.read_bytes() == original_settings
    assert not target.exists()

    _activate(qtbot, MOVE)
    qtbot.waitUntil(lambda: configuration_paths().data_dir == target)
    assert PreferencesService().load().data_dir == target
    assert not (target / "settings.json").exists()

    if not quit_calls:
        desktop.request_exit()
    qtbot.waitUntil(lambda: bool(quit_calls) and not desktop.jobs.busy)
    desktop.main_window.hide()
    new_cwd = tmp_path / "restart cwd"
    new_cwd.mkdir()
    monkeypatch.chdir(new_cwd)
    restarted = create_production_desktop()
    restarted.show()
    qtbot.waitUntil(lambda: not restarted.jobs.busy)
    assert restarted.controller.output_dir == target / "sessions"
    assert MemoryService(target).get_meeting(MEETING_ID).segments
    assert MemoryService(target).get_meeting(OTHER_MEETING_ID).segments

    for root in (source, target):
        assert (root / "sessions" / "selected" / "audio.wav").read_bytes() == original_audio
    assert (source / ".env").read_bytes() == original_env
    assert not (target / ".env").exists()
    assert external.read_bytes() == b"unrelated external data"


def _select_meeting(title):
    for widget in QApplication.allWidgets():
        if not widget.isVisible() or not widget.isEnabled():
            continue
        if isinstance(widget, QComboBox):
            row = widget.findText(title)
            if row >= 0:
                widget.setCurrentIndex(row)
                return
        if isinstance(widget, QAbstractItemView):
            model = widget.model()
            if model is None:
                continue
            for row in range(model.rowCount()):
                index = model.index(row, 0)
                if index.data() == title:
                    widget.setCurrentIndex(index)
                    return
    pytest.fail("Settings must allow choosing the named meeting to delete")


def _confirmation_text(dialog) -> str:
    if isinstance(dialog, QMessageBox):
        return "\n".join((dialog.text(), dialog.informativeText(), dialog.detailedText()))
    return "\n".join(label.text() for label in dialog.findChildren(QLabel) if label.isVisible())


def test_settings_delete_confirms_selected_meeting_and_all_verified_copies(library_roots, qtbot):
    source, intermediate, target, external = library_roots
    for old, new in ((source, intermediate), (intermediate, target)):
        result = MigrateDataRoot(MemoryService(old), admission=RootAdmission().relocation).run(new)
        assert result.status == "completed", result
    roots = (source, intermediate, target)
    original_env = (source / ".env").read_bytes()
    for root in roots:
        assert MemoryService(root).show(MEETING_ID) is not None

    desktop = _open_desktop_settings(qtbot, DELETE)

    settings = QApplication.activeModalWidget()

    def confirmation_open():
        dialog = QApplication.activeModalWidget()
        return dialog is not None and dialog is not settings

    def ask_to_delete():
        _select_meeting(SELECTED)
        _activate(qtbot, DELETE)
        qtbot.waitUntil(confirmation_open)
        confirmation = _confirmation_text(QApplication.activeModalWidget())
        assert SELECTED in confirmation
        assert OTHER not in confirmation
        assert all(str(root) in confirmation for root in roots) or (
            re.search(r"biblioteca activa|active library", confirmation, re.I)
            and re.search(r"(dos|two|2) .*copias|(dos|two|2) .*copies", confirmation, re.I)
        ), f"Confirmation must identify the active library and two verified copies: {confirmation}"

    ask_to_delete()
    _activate(qtbot, CANCEL)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy)
    for root in roots:
        assert MemoryService(root).show(MEETING_ID) is not None
        assert (root / "sessions" / "selected" / "audio.wav").is_file()

    ask_to_delete()
    _activate(qtbot, CONFIRM)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy)
    for root in roots:
        assert root.is_dir()
        assert MemoryService(root).show(MEETING_ID) is None
        assert not (root / "sessions" / "selected" / "audio.wav").exists()
        assert MemoryService(root).show(OTHER_MEETING_ID) is not None
        assert (root / "sessions" / "unrelated" / "audio.wav").is_file()
    assert (source / ".env").read_bytes() == original_env
    assert external.read_bytes() == b"unrelated external data"
