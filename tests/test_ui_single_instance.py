from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
DEADLINE_SECONDS = 20

_CHILD = r"""
import sys
import time
import types
from pathlib import Path

from PySide6.QtCore import QThread, QTimer
from PySide6.QtWidgets import QApplication

source, sandbox, root, name, mode = sys.argv[1:]
sys.argv = ["here-gui"]
sandbox, root = Path(sandbox), Path(root)
package = types.ModuleType("here")
package.__path__ = [source]
package.__file__ = str(Path(source) / "__init__.py")
sys.modules["here"] = package

from here import distribution, entrypoints
from here.ui import gui


def event(label):
    (sandbox / f"{name}.{label}").touch()


def bootstrap():
    event("bootstrapped")
    return root


class Desktop:
    def show(self, *args, **kwargs):
        event("shown")

    def restore_main_window(self):
        assert QThread.currentThread() == QApplication.instance().thread()
        event("restored")


def compose():
    event("composed")
    if mode == "exit-draining":
        from here.ui.app import HereDesktop
        from here.ui.contract import ApplicationUiAdapter
        from here.ui.fake_controller import FakeApplicationController
        from PySide6.QtCore import QSettings

        app = QApplication.instance()
        desktop = HereDesktop(
            app,
            ApplicationUiAdapter(FakeApplicationController(), root),
            settings=QSettings(str(sandbox / "desktop.ini"), QSettings.Format.IniFormat),
        )
        timer = QTimer(app)

        def await_exit():
            if not (sandbox / "begin-exit").exists() or desktop.jobs.busy:
                return
            timer.stop()

            def drain():
                deadline = time.monotonic() + 20
                while not (sandbox / "finish-exit").exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Desktop exit drain barrier")
                    time.sleep(0.01)

            desktop.jobs.submit("synthetic-exit-drain", drain)
            desktop.request_exit()
            assert desktop.jobs.busy
            event("draining")

        timer.timeout.connect(await_exit)
        timer.start(20)
        return desktop

    if mode == "slow-compose":
        deadline = time.monotonic() + 20
        while not (sandbox / "release-compose").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Desktop composition barrier")
            time.sleep(0.01)
    timer = QTimer(QApplication.instance())
    timer.timeout.connect(
        lambda: QApplication.instance().quit() if (sandbox / "stop").exists() else None
    )
    timer.start(20)
    return Desktop()


entrypoints._configure_product_logging = bootstrap
gui.create_production_desktop = compose

if mode == "helper":
    def helper():
        assert QApplication.instance() is None
        event("helper")
        return 27

    entrypoints.dispatch_internal_helper = helper
elif mode == "smoke":
    def smoke():
        assert QApplication.instance() is None
        event("smoke")
        return 28

    distribution.dispatch_smoke_check = smoke

if mode == "query":
    from here import cli

    def console_job(callback):
        assert callback is cli.app
        event("query")

    entrypoints._run_console_job = console_job
    entrypoints.cli_main()
    raise SystemExit(0)

if mode in {"gui", "exit-contender"}:
    # Synchronize outside Qt. Both processes have imported the same production entrypoint.
    event("ready")
    deadline = time.monotonic() + 20
    gate = "go" if mode == "gui" else "allow-contender"
    while not (sandbox / gate).exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("GUI launch barrier")
        time.sleep(0.01)

raise SystemExit(entrypoints.gui_main())
"""


class Launches:
    def __init__(self, sandbox: Path, stack: ExitStack) -> None:
        self.sandbox = sandbox
        self.stack = stack
        self.processes: dict[str, subprocess.Popen[bytes]] = {}

    def event(self, name: str, label: str) -> bool:
        return (self.sandbox / f"{name}.{label}").exists()

    def start(self, name: str, mode: str = "gui") -> subprocess.Popen[bytes]:
        root = self.sandbox / f"{name}-data"
        # Simulate independent invocations with different library overrides but one
        # per-user settings anchor. Drop inherited Here preferences and smoke keys.
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERE_") and key != "OPENAI_API_KEY"
        }
        env.update(
            LOCALAPPDATA=str(self.sandbox / "local-app-data"),
            XDG_DATA_HOME=str(self.sandbox / "xdg-data"),
            HERE_DATA_DIR=str(root),
            HERE_ENV_FILE=str(self.sandbox / "absent.env"),
            HERE_SETTINGS_FILE=str(self.sandbox / "synthetic.ini"),
            OPENAI_API_KEY="synthetic-test-key",
            QT_QPA_PLATFORM="offscreen",
        )
        log = self.stack.enter_context((self.sandbox / f"{name}.log").open("wb"))
        process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                _CHILD,
                str(SOURCE),
                str(self.sandbox),
                str(root),
                name,
                mode,
            ],
            cwd=self.sandbox,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        self.stack.callback(self.reap, process)
        self.processes[name] = process
        return process

    @staticmethod
    def reap(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=DEADLINE_SECONDS)

    def wait_for(self, predicate, condition: str) -> None:
        deadline = time.monotonic() + DEADLINE_SECONDS
        while not predicate():
            if time.monotonic() >= deadline:
                statuses = {name: process.poll() for name, process in self.processes.items()}
                pytest.fail(f"Timed out waiting for {condition}. Process statuses: {statuses}")
            time.sleep(0.01)

    def release(self) -> None:
        (self.sandbox / "go").touch()

    def stop(self) -> None:
        (self.sandbox / "stop").touch()


@pytest.fixture
def launches(tmp_path: Path):
    with ExitStack() as stack:
        yield Launches(tmp_path, stack)


def test_concurrent_gui_claims_once_before_root_bound_bootstrap(launches: Launches):
    names = ("first", "second")
    first, second = (launches.start(name) for name in names)
    launches.wait_for(lambda: all(launches.event(name, "ready") for name in names), "two children")
    launches.release()
    launches.wait_for(
        lambda: (
            (
                (first.poll() is not None or second.poll() is not None)
                and any(launches.event(name, "shown") for name in names)
            )
            or all(launches.event(name, "shown") for name in names)
        ),
        "a secondary exit or duplicate desktop composition",
    )

    owners = [name for name in names if launches.event(name, "composed")]
    assert len(owners) == 1, "Simultaneous GUI entries must compose exactly one desktop"
    owner = owners[0]
    secondary = next(name for name in names if name != owner)
    assert not launches.event(secondary, "bootstrapped")
    assert launches.processes[secondary].wait(timeout=DEADLINE_SECONDS) == 0
    launches.wait_for(lambda: launches.event(owner, "restored"), "primary restore intent")
    assert launches.processes[owner].poll() is None
    launches.stop()
    assert launches.processes[owner].wait(timeout=DEADLINE_SECONDS) == 0


def test_gui_claim_recovers_after_primary_dies(launches: Launches):
    launches.release()
    original = launches.start("original")
    launches.wait_for(lambda: launches.event("original", "shown"), "original GUI")
    original.kill()
    original.wait(timeout=DEADLINE_SECONDS)

    replacement = launches.start("replacement")
    launches.wait_for(lambda: launches.event("replacement", "shown"), "replacement GUI")
    assert replacement.poll() is None

    secondary = launches.start("secondary")
    launches.wait_for(
        lambda: secondary.poll() is not None or launches.event("secondary", "shown"),
        "secondary exit after replacement or duplicate desktop composition",
    )
    assert not launches.event("secondary", "bootstrapped")
    assert secondary.wait(timeout=DEADLINE_SECONDS) == 0
    launches.wait_for(
        lambda: launches.event("replacement", "restored"), "replacement restore intent"
    )
    launches.stop()
    assert replacement.wait(timeout=DEADLINE_SECONDS) == 0


def test_secondary_exits_with_restore_queued_during_primary_composition(launches: Launches):
    launches.release()
    primary = launches.start("primary", "slow-compose")
    launches.wait_for(lambda: launches.event("primary", "composed"), "gated primary composition")
    secondary = launches.start("secondary")
    assert secondary.wait(timeout=DEADLINE_SECONDS) == 0
    assert primary.poll() is None
    assert not launches.event("primary", "shown")
    assert not launches.event("primary", "restored")
    assert not launches.event("secondary", "bootstrapped")
    assert not launches.event("secondary", "composed")

    (launches.sandbox / "release-compose").touch()
    launches.wait_for(lambda: launches.event("primary", "restored"), "queued restore on Qt thread")
    assert launches.event("primary", "shown")
    launches.stop()
    assert primary.wait(timeout=DEADLINE_SECONDS) == 0


def test_gui_launch_during_explicit_exit_takes_over_after_drain(launches: Launches):
    primary = launches.start("primary", "exit-draining")
    successor = launches.start("successor", "exit-contender")
    launches.wait_for(lambda: launches.event("successor", "ready"), "successor launch barrier")
    (launches.sandbox / "begin-exit").touch()
    launches.wait_for(lambda: launches.event("primary", "draining"), "explicit exit with work")
    assert primary.poll() is None

    try:
        (launches.sandbox / "allow-contender").touch()
        with pytest.raises(subprocess.TimeoutExpired):
            # A successful early exit falsely acknowledges a restore that will be dropped.
            successor.wait(timeout=1)
        assert not launches.event("successor", "bootstrapped")
        assert primary.poll() is None
    finally:
        (launches.sandbox / "finish-exit").touch()

    assert primary.wait(timeout=DEADLINE_SECONDS) == 0
    launches.wait_for(
        lambda: launches.event("successor", "shown") or successor.poll() is not None,
        "usable successor after primary exit",
    )
    assert launches.event("successor", "shown")
    assert successor.poll() is None
    launches.stop()
    assert successor.wait(timeout=DEADLINE_SECONDS) == 0


@pytest.mark.parametrize(("mode", "expected"), [("helper", 27), ("smoke", 28), ("query", 0)])
def test_noninteractive_entry_dispatch_coexists_with_live_gui(
    launches: Launches, mode: str, expected: int
):
    launches.release()
    primary = launches.start("primary")
    launches.wait_for(lambda: launches.event("primary", "shown"), "primary GUI")
    child = launches.start("control", mode)
    assert child.wait(timeout=DEADLINE_SECONDS) == expected
    assert launches.event("control", mode)
    assert not launches.event("control", "bootstrapped")
    assert not launches.event("control", "composed")
    assert not launches.event("primary", "restored")
    launches.stop()
    assert primary.wait(timeout=DEADLINE_SECONDS) == 0
