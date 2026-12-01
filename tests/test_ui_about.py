"""Exercise Acerca de through the normal desktop composition."""

import importlib.metadata
import json
import sys

from fixtures.m5_windows_version_cases import BUILD_CHECKOUT_SHA, SYNTHETIC_VERSION
from here.config.preferences import PreferencesService
from here.ui.gui import create_production_desktop
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QApplication, QDialog, QLabel

BUILD_DATE = "2026-12-01T17:20:00Z"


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
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url) or False)
    PreferencesService().complete_first_run("#0000ff")
    desktop = create_production_desktop()
    desktop.show()
    known_widgets = set(QApplication.topLevelWidgets())

    about_actions = [
        action
        for action in desktop.main_window.findChildren(QAction)
        if action.text().replace("&", "").strip(" .…").casefold() == "acerca de"
        and action.isVisible()
        and action.isEnabled()
    ]
    assert about_actions, "The production desktop has no visible Acerca de action"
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
    about_actions[0].trigger()
    qtbot.waitUntil(lambda: bool(seen))
    text = "\n".join(seen)
    assert SYNTHETIC_VERSION in text
    assert BUILD_CHECKOUT_SHA in text
    assert BUILD_DATE[:10] in text
    assert "3.13.15" in text and "6.22.3" in text
    assert "manual" in text.casefold()
    assert opened_urls == []
    assert not desktop.controller.snapshot.has_active_work
