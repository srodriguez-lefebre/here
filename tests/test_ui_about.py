"""Exercise Acerca de through the normal desktop composition."""

import importlib.metadata
import json
import sys

import pytest
from fixtures.m5_windows_version_cases import BUILD_CHECKOUT_SHA, SYNTHETIC_VERSION
from here.config.preferences import PreferencesService
from here.ui.gui import create_production_desktop
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAccessible, QAction, QColor, QDesktopServices, QPalette
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel
from test_ui_library import _luminance

BUILD_DATE = "2026-12-01T17:20:00Z"


def _about_action(desktop):
    (action,) = [
        action
        for action in desktop.main_window.findChildren(QAction)
        if action.text().replace("&", "").strip(" .…").casefold() == "acerca de"
        and action.isVisible()
        and action.isEnabled()
    ]
    return action


def test_production_about_shows_bundled_build_and_manual_channel(
    tmp_path, monkeypatch, qtbot, owned_desktops
):
    # Supply bundle data through the same internal path that PyInstaller uses.
    runtime = tmp_path / "_internal"
    notice_root = runtime / "notices"
    notice_root.mkdir(parents=True)
    (notice_root / "build-provenance.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "version": SYNTHETIC_VERSION,
                "source_commit": BUILD_CHECKOUT_SHA,
                "build_date_utc": BUILD_DATE,
                "python": "3.13.15 synthetic build",
                "installed_distributions": {"PyInstaller": "6.22.3", "PySide6": "6.11.2"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "_MEIPASS", str(runtime), raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    current_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: SYNTHETIC_VERSION if name == "here" else current_version(name),
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    opened_urls = []

    def track_open(url):
        opened_urls.append(url)
        return False

    monkeypatch.setattr(QDesktopServices, "openUrl", track_open)
    PreferencesService().complete_first_run("#0000ff")
    desktop = create_production_desktop()
    desktop.show()
    known_widgets = set(QApplication.topLevelWidgets())

    seen = []

    def read_dialog():
        # Covers both an application-modal exec() and a window-modal open().
        for widget in QApplication.topLevelWidgets():
            if widget in known_widgets or not isinstance(widget, QDialog) or not widget.isVisible():
                continue
            seen.append(
                "\n".join(
                    [widget.windowTitle()]
                    + [label.text() for label in widget.findChildren(QLabel) if label.isVisible()]
                )
            )
            widget.reject()

    QTimer.singleShot(0, read_dialog)
    _about_action(desktop).trigger()
    qtbot.waitUntil(lambda: bool(seen))
    text = "\n".join(seen)
    assert SYNTHETIC_VERSION in text
    assert BUILD_CHECKOUT_SHA in text
    assert BUILD_DATE[:10] in text
    assert "3.13.15" in text and "6.22.3" in text
    assert "manual" in text.casefold()
    assert opened_urls == []
    assert not desktop.controller.snapshot.has_active_work


@pytest.fixture
def desktop_theme(request, qapp):
    # Set the system palette before creating the desktop. Widgets inherit it.
    previous = qapp.palette()
    palette = QPalette(previous)
    foreground, background = map(QColor, request.param)
    roles = QPalette.ColorRole
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(role, foreground)
    for role in (roles.Window, roles.Base, roles.Button):
        palette.setColor(role, background)
    qapp.setPalette(palette)
    yield background
    qapp.setPalette(previous)


def _spoken_name(widget):
    interface = QAccessible.queryAccessibleInterface(widget)
    assert interface is not None
    return interface.text(QAccessible.Text.Name).strip()


def _assert_contrast(widget, text_role, background_role):
    palette = widget.palette()
    low, high = sorted(_luminance(palette.color(role)) for role in (text_role, background_role))
    assert (high + 0.05) / (low + 0.05) >= 4.5, f"Low contrast in {type(widget).__name__}"


@pytest.mark.parametrize(
    "desktop_theme",
    (("#212121", "#f0f0f0"), ("#f0f0f0", "#212121")),
    indirect=True,
    ids=("light", "dark"),
)
@pytest.mark.parametrize("key", (Qt.Key.Key_Space, Qt.Key.Key_Return), ids=("space", "enter"))
def test_production_about_supports_keyboard_and_theme(
    desktop_theme, key, monkeypatch, qtbot, owned_desktops
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    PreferencesService().complete_first_run("#0000ff")
    desktop = create_production_desktop()
    desktop.show()
    known_widgets = set(QApplication.topLevelWidgets())
    _about_action(desktop).trigger()
    (dialog,) = [
        widget
        for widget in QApplication.topLevelWidgets()
        if widget not in known_widgets and isinstance(widget, QDialog) and widget.isVisible()
    ]
    qtbot.addWidget(dialog)
    assert "acerca de" in _spoken_name(dialog).casefold()

    (buttons,) = dialog.findChildren(QDialogButtonBox)
    close = buttons.button(QDialogButtonBox.StandardButton.Close)
    assert close is not None and close.isVisible() and close.isEnabled()
    assert _spoken_name(close).replace("&", "").casefold() in {"close", "cerrar"}
    QApplication.setActiveWindow(dialog)
    qtbot.waitUntil(dialog.isActiveWindow)
    roles = QPalette.ColorRole
    assert dialog.palette().color(roles.Window) == desktop_theme
    _assert_contrast(close, roles.ButtonText, roles.Button)
    labels = [label for label in dialog.findChildren(QLabel) if label.isVisibleTo(dialog)]
    for label in labels:
        if label.text().strip():
            _assert_contrast(label, label.foregroundRole(), label.backgroundRole())

    close.clearFocus()
    assert not close.hasFocus()
    blurred = close.grab().toImage()
    for _ in range(1 + len(labels)):
        qtbot.keyClick(dialog.focusWidget() or dialog, Qt.Key.Key_Tab)
        if close.hasFocus():
            break
    assert close.hasFocus(), "Tab did not reach the About close button"
    focused = close.grab().toImage()
    assert not focused.isNull() and not blurred.isNull()
    assert focused != blurred, "The About close button has no rendered keyboard focus cue"

    with qtbot.waitSignal(dialog.finished):
        qtbot.keyClick(close, key)
