"""Show only the library locations whose confirmed cleanup remains pending."""

from types import SimpleNamespace

from here.memory.models import MeetingPage
from here.ui.bridge import BackgroundJobs
from here.ui.settings import LibrarySettingsActions, SettingsDialog
from memory_fixtures import MEETING_ID
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidget
from test_ui_settings import _isolate_settings


def test_settings_identifies_pending_locations_in_the_local_status(qtbot, tmp_path, monkeypatch):
    _isolate_settings(monkeypatch, tmp_path)
    active, pending_copy, cleaned_copy = (tmp_path / name for name in ("C", "A & copy", "B"))
    parent = QWidget()
    qtbot.addWidget(parent)
    jobs = BackgroundJobs()
    actions = LibrarySettingsActions(
        prepare_move=lambda: False,
        move=lambda *_args: None,
        usage=lambda: None,
        list_meetings=lambda _query: MeetingPage(items=()),
        deletion_state=lambda: ({}, ()),
        delete=lambda _meeting: None,
        restart=lambda: None,
    )
    dialog = SettingsDialog(
        active, jobs, device_names=tuple, parent=parent, library_actions=actions
    )
    qtbot.addWidget(dialog)

    # Send the operation result through the same presentation method as the worker.
    dialog._finish_delete(
        SimpleNamespace(
            status="pending",
            meeting_id=MEETING_ID,
            pending_roots=(active, pending_copy),
        )
    )

    statuses = [
        label for label in dialog.findChildren(QLabel) if "volver a intentar" in label.text()
    ]
    assert len(statuses) == 1
    status = statuses[0]
    assert str(active) in status.text()
    assert str(pending_copy) in status.text()
    assert str(cleaned_copy) not in status.text()
    assert status.textFormat() == Qt.TextFormat.PlainText
    assert dialog._meetings.findData(MEETING_ID) >= 0
