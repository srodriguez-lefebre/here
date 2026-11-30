"""Production Windows GUI entry point."""

from __future__ import annotations

import os
import sys

from here.application import create_default_controller
from here.config.preferences import SettingsUnreadable
from here.config.settings import Settings, get_settings, settings_operation
from here.output.paths import validate_session_directory
from here.ui.app import HereDesktop, application_instance, create_desktop
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox


@settings_operation
def create_production_desktop() -> HereDesktop:
    """Compose Qt with the real application controller, never the CLI or preview."""

    application = application_instance(sys.argv)
    settings = get_settings()
    output_dir = settings.TRANSCRIPTIONS_DIR
    paths = settings._configuration_paths if isinstance(settings, Settings) else None
    if paths is not None:
        try:
            validate_session_directory(paths.data_dir)
            validate_session_directory(output_dir)
        except (OSError, ValueError):
            raise SettingsUnreadable(
                "No se puede usar la carpeta de la biblioteca o de las sesiones."
            ) from None

    controller = create_default_controller()
    if settings_file := os.environ.get("HERE_SETTINGS_FILE"):
        legacy = QSettings(settings_file, QSettings.Format.IniFormat)
        desktop = create_desktop(application, controller, output_dir=output_dir, settings=legacy)
    else:
        desktop = create_desktop(application, controller, output_dir=output_dir)
    if isinstance(settings, Settings) and isinstance(desktop, HereDesktop):
        secret = settings.OPENAI_API_KEY
        desktop.configure_startup(
            settings._configuration_paths,
            output_dir,
            credential_available=bool(secret and secret.get_secret_value().strip()),
        )
    return desktop


def main() -> int:
    application = application_instance(sys.argv)
    try:
        desktop = create_production_desktop()
    except SettingsUnreadable as error:
        QMessageBox.warning(None, "Ajustes de Here", str(error))
        return 1
    desktop.show()
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
