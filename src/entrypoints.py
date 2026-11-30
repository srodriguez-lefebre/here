"""Console/frozen entry seam: dispatch trusted helpers before product bootstrap."""

from here.audio_helper import dispatch_internal_helper


def _configure_product_logging() -> None:
    from here.config.paths import configuration_paths
    from here.config.preferences import SettingsUnreadable
    from here.logging_setup import configure_logging

    try:
        paths = configuration_paths()
    except SettingsUnreadable:
        # Let the selected application entry point report its startup error.
        return
    configure_logging(paths.data_dir, paths.preferences.log_level)


def gui_main() -> int:
    result = dispatch_internal_helper()
    if result is not None:
        return result
    from here.distribution import ApplicationMutex, dispatch_smoke_check

    result = dispatch_smoke_check()
    if result is not None:
        return result
    from here.ui.gui import main

    with ApplicationMutex():
        _configure_product_logging()
        return main()


def cli_main() -> None:
    result = dispatch_internal_helper()
    if result is not None:
        raise SystemExit(result)
    from here.distribution import ApplicationMutex, dispatch_smoke_check

    result = dispatch_smoke_check()
    if result is not None:
        raise SystemExit(result)
    from here.cli import app

    with ApplicationMutex():
        _configure_product_logging()
        app()


def record_main() -> None:
    result = dispatch_internal_helper()
    if result is not None:
        raise SystemExit(result)
    from here.cli import record_app

    _configure_product_logging()
    record_app()
