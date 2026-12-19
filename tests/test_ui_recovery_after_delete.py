"""Accepted deletion results invalidate the desktop's list of recoverable captures."""

import pytest
from here.application import ApplicationState
from here.application.migration import LibraryDeletionResult, LibraryRootDeletionResult
from here.application.recovery import RecoveryCandidate
from here.memory.models import SettingsDeletionResult
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from memory_fixtures import MEETING_ID
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QAbstractButton, QComboBox


@pytest.mark.parametrize("keep_current", [False, True])
@pytest.mark.parametrize("kind", ["library-delete", "settings-delete", "settings-erase-library"])
@pytest.mark.parametrize("status", ["completed", "pending"])
def test_desktop_refreshes_recoverable_captures_after_deletion(
    owned_desktops, qapp, qtbot, tmp_path, kind, status, keep_current
):
    failed = RecoveryCandidate(
        tmp_path / "failed", "Failed", 12, "failed", None, True, expected_meeting_id=MEETING_ID
    )
    other = RecoveryCandidate(tmp_path / "other", "Other", 10, "failed", None, True)
    current = other if keep_current else failed
    available = [failed, other] if keep_current else [failed]
    discoveries = []

    class Recovery:
        def discover(self):
            discoveries.append(tuple(available))
            return available.copy()

    core = FakeApplicationController()
    core.set_state(ApplicationState.FAILED, recoverable=True, session_dir=current.session_dir)
    adapter = ApplicationUiAdapter(core, tmp_path, recovery_service=Recovery())
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
    desktop = HereDesktop(qapp, adapter, settings=settings)
    desktop.show()
    library = desktop.main_window.library
    desktop.main_window.tabs.setCurrentWidget(library)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    selector = library.findChild(QComboBox, "recoverySelector")
    retry = library.findChild(QAbstractButton, "recoverButton")
    assert selector is not None and retry is not None
    capture_retry = desktop.main_window.findChild(QAbstractButton, "retryButton")
    assert capture_retry is not None and not capture_retry.isHidden()
    assert selector.isVisible() and selector.currentData() == failed
    assert retry.isVisible() and retry.isEnabled()

    def delete():
        available.remove(failed)
        if kind == "settings-erase-library":
            return LibraryDeletionResult(status, (LibraryRootDeletionResult(tmp_path, status),))
        return SettingsDeletionResult(status, MEETING_ID)

    desktop.jobs.submit(kind, delete)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert discoveries[-1] == tuple(available)
    assert selector.count() == len(available)
    assert selector.isVisible() == retry.isVisible() == keep_current
    if keep_current:
        assert selector.currentData() == other
    desktop.main_window.set_snapshot(core.snapshot)
    assert capture_retry.isHidden() != keep_current
    assert desktop.main_window._detail_label.isHidden() != keep_current
    assert core.command_log == []
