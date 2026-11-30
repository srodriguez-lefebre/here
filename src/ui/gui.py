"""Production Windows GUI entry point."""

from __future__ import annotations

import os
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import TypedDict

from here.application import create_default_controller
from here.application.composition import RootAdmission, RootAdmissionError, fresh_data_dir
from here.config.preferences import SettingsUnreadable
from here.config.settings import Settings, get_settings, settings_operation
from here.output.paths import validate_session_directory
from here.ui.app import HereDesktop, application_instance, create_desktop
from here.ui.single_instance import SingleInstance
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

_logged_startup_root: ContextVar[Path | None] = ContextVar(
    "here_gui_logged_startup_root", default=None
)
_startup_instance: ContextVar[SingleInstance | None] = ContextVar(
    "here_gui_startup_instance", default=None
)


class _DesktopOptions(TypedDict, total=False):
    active_root: Path


def create_production_desktop() -> HereDesktop:
    """Compose Qt with the real application controller, never the CLI or preview."""

    application = application_instance(sys.argv)
    root = _logged_startup_root.get() or fresh_data_dir()
    with RootAdmission().active_work(root):
        return _compose_production_desktop(application, root)


@settings_operation
def _compose_production_desktop(application: QApplication, root: Path) -> HereDesktop:
    settings = get_settings()
    output_dir = settings.TRANSCRIPTIONS_DIR
    paths = settings._configuration_paths if isinstance(settings, Settings) else None
    if paths is not None:
        if paths.data_dir.absolute() != root:
            raise RootAdmissionError("La ubicación de la biblioteca cambió. Volvé a abrir Here.")
        try:
            validate_session_directory(paths.data_dir)
            validate_session_directory(output_dir)
        except (OSError, ValueError):
            raise SettingsUnreadable(
                "No se puede usar la carpeta de la biblioteca o de las sesiones."
            ) from None

    controller = create_default_controller()
    options: _DesktopOptions = {"active_root": root} if paths is not None else {}
    if settings_file := os.environ.get("HERE_SETTINGS_FILE"):
        legacy = QSettings(settings_file, QSettings.Format.IniFormat)
        desktop = create_desktop(
            application, controller, output_dir=output_dir, settings=legacy, **options
        )
    else:
        desktop = create_desktop(application, controller, output_dir=output_dir, **options)
    if isinstance(settings, Settings) and isinstance(desktop, HereDesktop):
        secret = settings.OPENAI_API_KEY
        desktop.configure_startup(
            settings._configuration_paths,
            output_dir,
            credential_available=bool(secret and secret.get_secret_value().strip()),
        )
    return desktop


def show_startup_error(error: SettingsUnreadable | RootAdmissionError) -> int:
    application_instance(sys.argv)
    QMessageBox.warning(None, "Ajustes de Here", str(error))
    return 1


def main() -> int:
    application = application_instance(sys.argv)
    try:
        desktop = create_production_desktop()
    except (SettingsUnreadable, RootAdmissionError) as error:
        return show_startup_error(error)
    instance = _startup_instance.get()
    if instance is not None and isinstance(desktop, HereDesktop):
        desktop.on_exit_started(instance.stop_accepting_restore)
    if "--minimized" in sys.argv[1:]:
        desktop.show(minimized=True)
    else:
        desktop.show()
    if instance is not None:
        instance.on_restore(desktop.restore_main_window)
    return int(application.exec())


if __name__ == "__main__":
    from here.entrypoints import gui_main

    raise SystemExit(gui_main())
