from __future__ import annotations

import sys
from pathlib import Path

import pytest
from here.application.migration import MigrationResult
from here.memory.models import MeetingPage
from here.ui.bridge import BackgroundJobs
from here.ui.settings import LibrarySettingsActions, SettingsDialog
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton, QWidget

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows path selection")

_UNC = r"\\here-test.invalid\library\destination"


@pytest.fixture
def move_picker(qtbot, monkeypatch, tmp_path):
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(name, raising=False)

    # Keep the parent alive while the test inspects its child dialog.
    parent = QWidget()

    def open_picker(selected, *, decision=QMessageBox.StandardButton.Cancel, close=False):
        events = []
        warnings = []
        jobs = BackgroundJobs()
        initial_meetings_loaded = False

        def drain(_):
            jobs.close()
            qtbot.waitUntil(lambda: not jobs.busy)

        qtbot.addWidget(parent, before_close_func=drain)

        def list_meetings(_query):
            nonlocal initial_meetings_loaded
            initial_meetings_loaded = True
            return MeetingPage()

        def prepare():
            events.append(("prepare", None))
            return True

        def move(destination, _progress, _cancellation):
            events.append(("move", destination))
            return MigrationResult("blocked")

        actions = LibrarySettingsActions(
            prepare_move=prepare,
            move=move,
            usage=lambda: pytest.fail("Unexpected usage request"),
            list_meetings=list_meetings,
            deletion_state=lambda: ({}, ()),
            delete=lambda _: pytest.fail("Unexpected deletion"),
            restart=lambda: pytest.fail("A rejected move cannot restart the app"),
        )
        dialog = SettingsDialog(
            tmp_path / "active", jobs, device_names=tuple, parent=parent, library_actions=actions
        )
        dialog.show()
        qtbot.waitUntil(lambda: initial_meetings_loaded and not jobs.busy)

        def select(*_args):
            events.append(("pick", None))
            return selected

        def warn(widget, _title, message, buttons, default_button):
            assert widget is dialog
            assert buttons & QMessageBox.StandardButton.Yes
            assert buttons & QMessageBox.StandardButton.Cancel
            assert default_button == QMessageBox.StandardButton.Cancel
            events.append(("warning", None))
            warnings.append(message.casefold())
            if close:
                dialog.reject()
            return decision

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", select)
        monkeypatch.setattr(QMessageBox, "warning", warn)
        button = next(
            child
            for child in dialog.findChildren(QPushButton)
            if child.text() == "Mover biblioteca…"
        )
        button.click()
        qtbot.waitUntil(lambda: not jobs.busy)
        return dialog, events, warnings

    return open_picker


def test_unc_warning_can_cancel_before_preparing_move(move_picker):
    _, events, warnings = move_picker(_UNC)

    assert events == [("pick", None), ("warning", None)]
    assert "unc" in warnings[0] or "red" in warnings[0]


def test_unc_warning_continuation_preserves_normal_destination_refusal(move_picker):
    dialog, events, warnings = move_picker(_UNC, decision=QMessageBox.StandardButton.Yes)

    assert events == [("pick", None), ("warning", None), ("prepare", None), ("move", Path(_UNC))]
    assert len(warnings) == 1
    assert any("traslado está bloqueado" in label.text() for label in dialog.findChildren(QLabel))


def test_unc_confirmation_after_settings_closed_does_not_prepare_move(move_picker):
    _, events, _ = move_picker(_UNC, decision=QMessageBox.StandardButton.Yes, close=True)

    assert events == [("pick", None), ("warning", None)]


@pytest.mark.parametrize("variable", ["OneDrive", "OneDriveConsumer", "OneDriveCommercial"])
def test_sync_root_warns_for_nested_path_case_insensitively(move_picker, monkeypatch, variable):
    monkeypatch.setenv(variable, r"C:\HereSynthetic\OneDrive")

    _, events, warnings = move_picker("c:/heresynthetic/ONEDRIVE/Documents/Library")

    assert events == [("pick", None), ("warning", None)]
    assert "sincroniz" in warnings[0] or "onedrive" in warnings[0]


@pytest.mark.parametrize(
    "selected",
    [r"C:\HereSynthetic\Local\Library", r"C:\HereSynthetic\OneDrive-Old\Library"],
)
def test_local_and_similar_prefix_paths_proceed_without_warning(move_picker, monkeypatch, selected):
    monkeypatch.setenv("OneDrive", r"C:\HereSynthetic\OneDrive")

    _, events, warnings = move_picker(selected)

    assert events == [("pick", None), ("prepare", None), ("move", Path(selected))]
    assert warnings == []
