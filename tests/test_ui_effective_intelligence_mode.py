"""Effective mode and explicit provider consent in the desktop intelligence views."""

from __future__ import annotations

import pytest
from here.config.preferences import PreferencesService
from here.config.settings import get_settings
from here.intelligence.models import Answer
from here.intelligence.store import ProductResult
from here.memory.service import MemoryService
from here.ui import preview
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController, FakeLibraryBackend
from here.ui.gui import create_production_desktop
from memory_fixtures import MEETING_ID
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QTabBar,
)

pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def isolated_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "visual.ini"))
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    monkeypatch.delenv("INTELLIGENCE_MODE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    dotenv = tmp_path / "synthetic.env"
    dotenv.write_text("", encoding="utf-8")
    monkeypatch.setenv("HERE_ENV_FILE", str(dotenv))

    def forbidden(*_args, **_kwargs):
        pytest.fail("Intelligence view attempted a real provider or network request")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.intelligence.providers.OpenAIProvider.generate", forbidden)
    return PreferencesService(), dotenv


@pytest.fixture
def requests(monkeypatch):
    calls = []

    def observe(_adapter, request, _cancellation, *, progress=None):
        calls.append(request)
        return ProductResult(answer=Answer(mode=request.mode, status="insufficient_evidence"))

    monkeypatch.setattr(ApplicationUiAdapter, "ask", observe)
    monkeypatch.setattr(ApplicationUiAdapter, "extract", observe)
    return calls


def _open(desktop, action):
    window = desktop.main_window
    if action == "Preguntar":
        window.library.ask_requested.emit((MEETING_ID,))
    else:
        window.library.extraction_requested.emit(MEETING_ID)
    assert window.tabs.tabText(window.tabs.currentIndex()) == action
    return window.tabs.currentWidget()


def _mode(view):
    (selector,) = [
        combo for combo in view.findChildren(QComboBox) if combo.accessibleName() == "Modo"
    ]
    return selector


def _close(desktop, qtbot):
    tabs = desktop.main_window.tabs
    closing = tabs.currentWidget()
    button = tabs.tabBar().tabButton(tabs.currentIndex(), QTabBar.ButtonPosition.RightSide)
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert tabs.indexOf(closing) == -1


@pytest.mark.parametrize(
    ("fixed", "dotenv", "process", "effective"),
    [
        (None, None, None, "local"),
        ("provider", None, None, "provider"),
        ("local", "provider", None, "provider"),
        ("provider", "local", "provider", "provider"),
        ("provider", "provider", "local", "local"),
    ],
    ids=["factory", "fixed-json", "dotenv", "process-provider", "process-local"],
)
def test_desktop_views_start_in_effective_mode(
    isolated_mode, requests, monkeypatch, fixed, dotenv, process, effective
):
    preferences, dotenv_path = isolated_mode
    if fixed is not None:
        preferences.update(intelligence_mode=fixed)
    if dotenv is not None:
        dotenv_path.write_text(f"INTELLIGENCE_MODE={dotenv}\n", encoding="utf-8")
    if process is not None:
        monkeypatch.setenv("INTELLIGENCE_MODE", process)

    assert get_settings().INTELLIGENCE_MODE == effective
    desktop = create_production_desktop()
    selected = [_mode(_open(desktop, action)).currentText() for action in ("Preguntar", "Extraer")]

    assert requests == []
    expected = "Proveedor" if effective == "provider" else "Local"
    assert selected == [expected, expected]


def test_fresh_views_pick_up_save_without_replacing_an_explicit_selection(
    isolated_mode, requests, qtbot
):
    preferences, _ = isolated_mode
    preferences.update(intelligence_mode="local")
    desktop = create_production_desktop()
    desktop.show()
    ask = _open(desktop, "Preguntar")
    extract = _open(desktop, "Extraer")
    assert [_mode(view).currentText() for view in (ask, extract)] == ["Local", "Local"]
    _mode(ask).setCurrentText("Proveedor")
    _mode(extract).setCurrentText("Local")

    preferences.update(intelligence_mode="provider")
    assert _open(desktop, "Preguntar") is ask
    assert _mode(ask).currentText() == "Proveedor"
    desktop.main_window.tabs.setCurrentWidget(extract)
    assert _mode(extract).currentText() == "Local"
    _close(desktop, qtbot)
    new_extract = _open(desktop, "Extraer")
    assert new_extract is not extract

    assert _open(desktop, "Preguntar") is ask
    _mode(ask).setCurrentText("Local")
    assert _open(desktop, "Preguntar") is ask
    assert _mode(ask).currentText() == "Local"
    _close(desktop, qtbot)
    new_ask = _open(desktop, "Preguntar")
    assert new_ask is not ask
    assert requests == []
    assert [_mode(view).currentText() for view in (new_ask, new_extract)] == [
        "Proveedor",
        "Proveedor",
    ]


@pytest.mark.parametrize("entry", ["injected", "preview"])
def test_nonproduction_views_keep_local_mode(
    isolated_mode, requests, monkeypatch, tmp_path, qapp, entry
):
    preferences, _ = isolated_mode
    preferences.update(intelligence_mode="provider")
    assert get_settings().INTELLIGENCE_MODE == "provider"
    settings = QSettings(str(tmp_path / "visual.ini"), QSettings.Format.IniFormat)
    if entry == "preview":
        desktops = []

        def create_preview(application, controller):
            desktop = HereDesktop(application, controller, settings=settings)
            desktops.append(desktop)
            return desktop

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(preview, "HereDesktop", create_preview)
        monkeypatch.setattr(QApplication, "exec", lambda _application: 0)
        assert preview.main() == 0
        (desktop,) = desktops
    else:
        library = FakeLibraryBackend()
        sessions = tmp_path / "injected-library" / "sessions"
        adapter = ApplicationUiAdapter(
            FakeApplicationController(),
            sessions,
            memory_service=MemoryService(sessions.parent, sessions_root=sessions),
            search_service=library,
        )
        assert adapter.intelligence_available
        desktop = HereDesktop(qapp, adapter, settings=settings)

    assert isinstance(desktop.controller, ApplicationUiAdapter)
    assert [_mode(_open(desktop, action)).currentText() for action in ("Preguntar", "Extraer")] == [
        "Local",
        "Local",
    ]
    assert requests == []


def _submit(qtbot, view, action):
    if action == "Preguntar":
        (question,) = view.findChildren(QLineEdit)
        question.setText("¿Qué acordamos en la reunión sintética?")
    (submit,) = [button for button in view.findChildren(QAbstractButton) if button.text() == action]
    qtbot.mouseClick(submit, Qt.MouseButton.LeftButton)


def test_preferred_provider_mode_still_requires_explicit_consent_per_session(
    isolated_mode, requests, qtbot
):
    preferences, _ = isolated_mode
    preferences.update(intelligence_mode="provider")
    notices = []

    def submit_with_response(view, action, role, expected_requests):
        def close_modal():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                notices.append((dialog.text(), len(requests), expected_requests))
                for button in dialog.buttons():
                    if dialog.buttonRole(button) == role:
                        button.click()
                        return
                dialog.reject()

        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(close_modal)
        timer.start(0)
        try:
            _submit(qtbot, view, action)
        finally:
            timer.stop()

    desktop = create_production_desktop()
    desktop.show()
    ask = _open(desktop, "Preguntar")
    assert requests == [] and not desktop.preferences.provider_notice_accepted
    # Exercise the consent contract even on the baseline that always starts in Local.
    _mode(ask).setCurrentText("Proveedor")
    submit_with_response(ask, "Preguntar", QMessageBox.ButtonRole.RejectRole, 0)
    assert len(notices) == 1
    assert requests == [] and not desktop.preferences.provider_notice_accepted

    submit_with_response(ask, "Preguntar", QMessageBox.ButtonRole.AcceptRole, 0)
    qtbot.waitUntil(lambda: len(requests) == 1 and not desktop.jobs.busy)
    assert desktop.preferences.provider_notice_accepted

    extract = _open(desktop, "Extraer")
    _mode(extract).setCurrentText("Proveedor")
    # Close an unexpected modal too, so a disclosure regression fails instead of hanging.
    submit_with_response(extract, "Extraer", QMessageBox.ButtonRole.RejectRole, 1)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert [request.mode for request in requests] == ["provider", "provider"]
    assert len(notices) == 2

    fresh = create_production_desktop()
    fresh.show()
    another = _open(fresh, "Extraer")
    _mode(another).setCurrentText("Proveedor")
    assert not fresh.preferences.provider_notice_accepted and len(requests) == 2
    submit_with_response(another, "Extraer", QMessageBox.ButtonRole.RejectRole, 2)
    assert len(notices) == 3 and len(requests) == 2
    assert not fresh.preferences.provider_notice_accepted
    assert all(
        "fragmentos" in message and count == expected for message, count, expected in notices
    )
