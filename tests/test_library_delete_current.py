"""Delete only the open recording through the managed desktop deletion path."""

from datetime import datetime

import pytest
import test_ui_library_settings_actions as settings
from here.memory.models import MeetingSummary
from here.memory.service import MemoryService
from here.ui.contract import ApplicationUiAdapter
from here.ui.gui import create_production_desktop
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QToolButton

library_roots = settings.library_roots


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize("library_roots", ["duplicate-title"], indirect=True)
def test_delete_open_recording_cancel_then_confirm_by_id(library_roots, qtbot, monkeypatch):
    root, _, _, external = library_roots
    memory = MemoryService(root)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    calls: list[str] = []
    delete = ApplicationUiAdapter.delete_selected_meeting

    def observe(adapter, meeting_id):
        calls.append(meeting_id)
        return delete(adapter, meeting_id)

    monkeypatch.setattr(ApplicationUiAdapter, "delete_selected_meeting", observe)
    desktop = create_production_desktop()
    desktop.show()
    view = desktop.main_window.library
    desktop.main_window.tabs.setCurrentWidget(view)
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._results.rowCount() == 2)
    other, selected = (item.meeting for item in view._items if isinstance(item, MeetingSummary))
    assert other.title == selected.title and other.started_at != selected.started_at
    removed = settings._published_files(root, selected.id)
    kept = settings._published_files(root, other.id)

    view._results.selectRow(1)
    open_button = view.findChild(QPushButton, "openMeeting")
    assert open_button is not None
    open_button.click()
    qtbot.waitUntil(lambda: view._detail is not None and not desktop.jobs.busy)
    assert view._detail is not None and view._detail.meeting.id == selected.id
    action = view.findChild(QPushButton, "deleteRecordingButton") or view.findChild(
        QToolButton, "deleteRecordingButton"
    )
    assert action is not None and action.isVisible() and action.isEnabled()
    assert "Eliminar grabación" in (action.text(), action.accessibleName())

    def confirm_dialog():
        action.click()
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), QDialog))
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QDialog)
        assert dialog.windowTitle() == "Confirmar eliminación"
        text = settings._confirmation_text(dialog)
        assert selected.started_at
        date = datetime.fromisoformat(selected.started_at).astimezone()
        assert selected.title in text and other.id not in text
        assert any(
            value in text for value in (selected.id, date.isoformat()[:10], f"{date:%d/%m/%Y}")
        )
        assert "audio" in text.casefold() and "transcripción" in text.casefold()
        buttons = {b.text(): b for b in dialog.findChildren(QPushButton) if b.isVisible()}
        assert buttons["Cancelar"].isDefault() and not buttons["Eliminar"].isDefault()
        assert not calls
        return dialog, buttons["Eliminar"]

    dialog, _ = confirm_dialog()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None and not desktop.jobs.busy)
    assert not calls and view._detail.meeting.id == selected.id
    assert all(memory.show(mid) is not None for mid in (selected.id, other.id))
    assert all(path.read_bytes() == data for path, data in (removed | kept).items())

    _, confirm = confirm_dialog()
    confirm.click()
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._results.rowCount() == 1, timeout=10000)
    assert calls == [selected.id]
    assert view._detail is None and view._results.isVisible()
    assert isinstance(view._items[0], MeetingSummary) and view._items[0].meeting.id == other.id
    assert memory.show(selected.id) is None and memory.show(other.id) is not None
    assert all(not path.exists() for path in removed)
    assert all(path.read_bytes() == data for path, data in kept.items())
    assert external.read_bytes() == b"unrelated external data"


@pytest.mark.usefixtures("owned_desktops")
def test_audio_only_confirmation_rejects_stale_target_and_keeps_import_source(
    library_roots, qtbot, tmp_path
):
    from shutil import copyfile

    from here.memory.clips import import_audio

    root, *_ = library_roots
    original = tmp_path / "Prueba.wav"
    copyfile(root / "sessions" / "selected" / "audio.wav", original)
    saved = original.read_bytes()
    mid = import_audio(root, original)
    memory = MemoryService(root)
    assert not memory.get_meeting(mid).segments
    desktop = create_production_desktop()
    desktop.show()
    view = desktop.main_window.library
    desktop.main_window.tabs.setCurrentWidget(view)
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._results.rowCount() == 3)

    def choose_audio():
        view._open_detail(mid)
        qtbot.waitUntil(lambda: not desktop.jobs.busy and view._delete.isEnabled())
        view._delete.click()
        qtbot.waitUntil(lambda: view._delete_dialog is not None)

    choose_audio()
    view._open_detail(settings.OTHER_MEETING_ID)
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._delete_dialog is None)
    assert memory.show(mid) and memory.show(settings.OTHER_MEETING_ID)
    choose_audio()
    dialog = view._delete_dialog
    assert isinstance(dialog, QDialog)
    next(b for b in dialog.findChildren(QPushButton) if b.text() == "Eliminar").click()
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._results.rowCount() == 2)
    assert memory.show(mid) is None and memory.show(settings.OTHER_MEETING_ID)
    assert original.read_bytes() == saved
