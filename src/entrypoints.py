"""Console/frozen entry seam: dispatch trusted helpers before product bootstrap."""

import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from here.audio_helper import dispatch_internal_helper


def _configure_product_logging() -> Path:
    from here.application.composition import RootAdmission, fresh_data_dir
    from here.config.paths import configuration_paths
    from here.logging_setup import configure_logging

    root = fresh_data_dir()
    with RootAdmission().active_work(root):
        paths = configuration_paths()
        configure_logging(paths.data_dir, paths.preferences.log_level)
    return root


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
                sys.stderr.write(
                    "The library is busy. Retry after the current operation completes.\n"
                )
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
        if paths.preferences_error is not None:
            sys.stderr.write(f"{paths.preferences_error}\n")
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
    from here.application.composition import RootAdmissionError
    from here.config.preferences import SettingsUnreadable
    from here.ui import gui
    from here.ui.single_instance import SingleInstance, SingleInstanceError

    with ApplicationMutex(), ExitStack() as startup:
        # Hold the application through the entire election and desktop lifetime.
        _application = gui.application_instance(sys.argv)
        instance = SingleInstance()
        startup.callback(instance.close)
        try:
            if not instance.try_claim():
                return 0
        except SingleInstanceError as error:
            sys.stderr.write(f"{error}\n")
            return 1
        except (OSError, ValueError):
            sys.stderr.write("No se pudo verificar la instancia local de Here.\n")
            return 1

        try:
            root = _configure_product_logging()
        except (RootAdmissionError, SettingsUnreadable) as error:
            return gui.show_startup_error(error)
        token = gui._logged_startup_root.set(root)
        startup.callback(gui._logged_startup_root.reset, token)
        instance_token = gui._startup_instance.set(instance)
        startup.callback(gui._startup_instance.reset, instance_token)
        return gui.main()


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
