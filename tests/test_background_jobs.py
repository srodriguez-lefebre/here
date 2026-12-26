import gc
import threading
import weakref
from types import SimpleNamespace

import pytest
from here.ui import bridge


def test_successful_none_result_has_no_error(qtbot):
    jobs = bridge.BackgroundJobs()
    delivered = []
    jobs.finished.connect(lambda *args: delivered.append(args))
    request = jobs.submit("retry", lambda: None)
    qtbot.waitUntil(lambda: not jobs.busy)
    assert delivered == [(request, "retry", None, None)]
    jobs.close()


@pytest.mark.parametrize("closed", [False, True])
def test_idle_waits_for_actual_final_job_thread_exit(qtbot, monkeypatch, closed):
    selected, entered, release = threading.Event(), threading.Event(), threading.Event()
    threads: list[threading.Thread] = []

    class TailBarrierThread(threading.Thread):
        def run(self):
            super().run()
            assert selected.wait(3)
            if self is threads[-1]:
                entered.set()
                assert release.wait(3)

    def create_thread(*args, **kwargs):
        thread = TailBarrierThread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(bridge, "threading", SimpleNamespace(Thread=create_thread))
    jobs = bridge.BackgroundJobs()
    delivered, idle = [], []
    jobs.finished.connect(lambda *args: delivered.append(args))
    jobs.idleChanged.connect(lambda: idle.append(True))
    request = jobs.submit("recovery", lambda: ["local result"])
    if closed:
        jobs.close()
    selected.set()
    try:
        qtbot.waitUntil(entered.is_set)
        # Process queued delivery while the last owned thread is provably still alive.
        qtbot.wait(30)
        assert threads[-1].is_alive()
        assert jobs.busy
        assert not delivered
        assert not idle
    finally:
        release.set()
        qtbot.waitUntil(lambda: all(not thread.is_alive() for thread in threads))
        qtbot.waitUntil(lambda: not jobs.busy)
        jobs.close()
    assert len(idle) == 1
    assert delivered == ([] if closed else [(request, "recovery", ["local result"], None)])


@pytest.mark.usefixtures("owned_desktops")
def test_test_owner_survives_pending_discovery_until_widgets_are_drained(qapp, qtbot, tmp_path):
    from here.ui.app import HereDesktop
    from here.ui.contract import ApplicationUiAdapter
    from here.ui.fake_controller import FakeApplicationController
    from PySide6.QtCore import QSettings

    entered, release = threading.Event(), threading.Event()

    class Recovery:
        def discover(self):
            entered.set()
            assert release.wait(3)
            return []

    desktop = HereDesktop(
        qapp,
        ApplicationUiAdapter(FakeApplicationController(), tmp_path, recovery_service=Recovery()),
        settings=QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat),
    )
    jobs = desktop.jobs

    def destroyed():
        assert not jobs.busy

    desktop.main_window.destroyed.connect(destroyed)
    owner = weakref.ref(desktop)
    try:
        assert entered.wait(2)
        del desktop
        gc.collect()
        assert owner() is not None
        assert jobs.busy
    finally:
        release.set()
    # Fixture's Qtbot before-close hook must retain/drain the owner even though
    # this test intentionally returns without waiting for startup completion.


@pytest.fixture
def watch_desktop_windows(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    gui_thread = threading.get_ident()
    destroyed = []
    windows: list[QWidget] = []

    def watch(desktop):
        windows.extend((desktop.main_window, desktop.overlay, desktop.silence_overlay))
        for window in windows:
            window.destroyed.connect(
                lambda: destroyed.append(threading.get_ident()), Qt.ConnectionType.DirectConnection
            )

    yield watch
    assert destroyed == [gui_thread] * len(windows)


def test_owned_desktops_destroys_windows_before_the_next_test(
    watch_desktop_windows, request, qapp, qtbot, tmp_path
):
    from here.ui.app import HereDesktop
    from here.ui.contract import ApplicationUiAdapter
    from here.ui.fake_controller import FakeApplicationController
    from PySide6.QtCore import QSettings

    # Tear down owned_desktops before checking its widgets, without another event loop.
    request.getfixturevalue("owned_desktops")
    desktop = HereDesktop(
        qapp,
        ApplicationUiAdapter(FakeApplicationController(), tmp_path),
        settings=QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat),
    )
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    watch_desktop_windows(desktop)


@pytest.mark.usefixtures("owned_desktops")
def test_owned_desktops_runs_startup_device_job_without_hardware(qtbot, monkeypatch, tmp_path):
    from here import audio_helper
    from here.ui.gui import create_production_desktop

    attempted = threading.Event()

    def forbidden_command():
        attempted.set()
        raise AssertionError("Desktop tests must not launch the hardware helper")

    monkeypatch.setattr(audio_helper, "helper_command", forbidden_command)
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "desktop.ini"))
    desktop = create_production_desktop()
    inventories: list[tuple[object, object]] = []

    def observe(_request, kind, value, error):
        if kind == "devices-list":
            inventories.append((value, error))

    desktop.jobs.finished.connect(observe)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert not attempted.is_set()
    assert inventories == [((), None)]
