"""Console/frozen entry seam: dispatch trusted helpers before product bootstrap."""

import sys
from collections.abc import Callable
from contextlib import ExitStack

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


def _run_console_job(callback: Callable[[], None]) -> None:
    from here.application.composition import RootAdmission
    from here.config.paths import _operation_paths, configuration_paths, get_data_dir
    from here.config.preferences import SettingsUnreadable
    from here.logging_setup import configure_logging
    from here.output.ownership import LeaseBusy

    with ExitStack() as job:
        try:
            root = get_data_dir()
            try:
                job.enter_context(RootAdmission().work(root))
            except LeaseBusy:
                sys.stderr.write("The library is busy. Retry after the current operation completes.\n")
                raise SystemExit(1) from None

            # A relocation may have committed before we enrolled on the old root.
            # Recheck without looking for dotenv under that root.
            if get_data_dir() != root:
                sys.stderr.write("The library location changed. Retry the command.\n")
                raise SystemExit(1)
            paths = configuration_paths()
        except SettingsUnreadable:
            sys.stderr.write("Cannot read Here settings safely.\n")
            raise SystemExit(1) from None

        token = _operation_paths.set(paths)
        job.callback(_operation_paths.reset, token)
        configure_logging(paths.data_dir, paths.preferences.log_level)
        callback()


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
        _run_console_job(app)


def record_main() -> None:
    result = dispatch_internal_helper()
    if result is not None:
        raise SystemExit(result)
    from here.cli import record_app

    _run_console_job(record_app)
