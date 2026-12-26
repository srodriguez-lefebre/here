from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"


class _CallbackFlags:
    def __bool__(self) -> bool:
        return False


class _InputStream:
    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def __enter__(self) -> "_InputStream":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> Literal[False]:
        del exc_type, exc, traceback
        return False


if "sounddevice" not in sys.modules:
    sounddevice_stub = types.ModuleType("sounddevice")
    vars(sounddevice_stub).update(CallbackFlags=_CallbackFlags, InputStream=_InputStream)
    sys.modules["sounddevice"] = sounddevice_stub

here_package = types.ModuleType("here")
here_package.__file__ = str(SRC_DIR / "__init__.py")
here_package.__path__ = [str(SRC_DIR)]
sys.modules["here"] = here_package


@pytest.fixture(autouse=True)
def _reset_settings_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))

    import here.config.settings as settings_module
    from here.config import paths

    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "project")

    settings_module._settings_instance = None
    yield
    settings_module._settings_instance = None


@pytest.fixture
def owned_desktops(qtbot, monkeypatch):
    """Retain each composition root and drain it before Qtbot deletes its widgets."""
    from here.application.diagnostics import AudioDiagnosticsService
    from here.ui.app import HereDesktop
    from PySide6.QtCore import QCoreApplication, QEvent, QObject
    from shiboken6 import isValid

    # A real hardware probe can outlive both the idle wait and pytest-qt's close
    # hook, leaving a visible desktop in the next test. Keep the devices-list job
    # and its Qt delivery, but use an empty inventory unless the test injects one.
    monkeypatch.setattr(AudioDiagnosticsService, "available_devices", lambda self, **kw: ())
    original = HereDesktop.__init__
    windows: list[QObject] = []

    def initialize(desktop, *args, **kwargs):
        original(desktop, *args, **kwargs)

        def before_close(widget):
            desktop.jobs.close()
            desktop.bridge.close()
            qtbot.waitUntil(lambda: not desktop.jobs.busy)

        # Pytest-qt closes widgets before fixture teardown. Its before-close hook
        # owns the whole desktop, not just weak references to the two widgets.
        qtbot.addWidget(desktop.main_window, before_close_func=before_close)
        qtbot.addWidget(desktop.overlay)
        windows.extend((desktop.main_window, desktop.overlay))

    monkeypatch.setattr(HereDesktop, "__init__", initialize)
    yield
    # pytest-qt calls deleteLater() before fixture teardown. processEvents() alone
    # can leave those windows alive until the next test enters a nested event loop.
    for window in windows:
        if isValid(window):
            QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
