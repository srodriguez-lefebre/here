"""Editable Windows desktop entry point. Never used by the packaged app."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import dotenv_values
from here.config.paths import installed_env_file, use_development_root
from here.config.preferences import PreferencesService
from here.output.paths import session_artifact_path, validate_session_directory


def prepare_profile() -> Path:
    """Pin all write locations before loading product settings or electing the instance."""
    local = Path(os.environ["LOCALAPPDATA"])
    if not local.is_absolute() or getattr(sys, "frozen", False):
        raise ValueError("Here Dev needs an absolute per-user profile and editable Python")
    root = local / "Here Dev"
    validate_session_directory(root)
    # A library the user manually moved to this location is not a scratch profile.
    stable = PreferencesService().load()
    paths = [stable.data_dir]
    for move in stable.retained_moves:
        paths.extend((move.source.path, *move.sessions_roots))
    if "TRANSCRIPTIONS_DIR" not in os.environ:
        file = installed_env_file(stable)
        if file.is_file():
            for name, location in dotenv_values(file).items():
                if name.upper() == "TRANSCRIPTIONS_DIR" and location:
                    paths.append(Path(location))
    for key in ("HERE_DATA_DIR", "TRANSCRIPTIONS_DIR", "HERE_SETTINGS_FILE", "HERE_ENV_FILE"):
        if value := os.environ.get(key):
            paths.append(Path(value).expanduser())
    for path in paths:
        if path is None:
            continue
        target = path.resolve()
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError("Overlapping Here libraries")
    root.mkdir(exist_ok=True, parents=True)
    validate_session_directory(root)
    for name in ("visual.ini", ".env"):
        session_artifact_path(root, name)
    use_development_root(root)
    profile = PreferencesService().load()
    if profile.retained_moves or profile.data_dir not in (None, root):
        raise ValueError("Here Dev must use its own library")
    for key in (
        "CLEANUP_ENABLED",
        "CLEANUP_MODEL",
        "INTELLIGENCE_MODE",
        "INTELLIGENCE_MODEL",
        "TRANSCRIPTION_MODEL",
        "ALT_TRANSCRIPTION_MODEL",
        "HERE_PROVIDER_SMOKE_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        HERE_DATA_DIR=str(root),
        HERE_SETTINGS_FILE=str(root / "visual.ini"),
        HERE_ENV_FILE=str(root / ".env"),
        TRANSCRIPTIONS_DIR=str(root / "sessions"),
    )
    return root


def main() -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    try:
        prepare_profile()
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Here.Dev.Desktop")
        from here.entrypoints import gui_main

        return gui_main()
    except Exception:
        # pythonw does not have a console. Keep exception payloads out of the dialog.
        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(
            None,
            "Here Dev",
            "No se pudo iniciar. Revisá la carpeta de pruebas y la instalación de desarrollo.",
        )
        del app
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
