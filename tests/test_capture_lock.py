"""Check capture exclusion through normal starts and the documented OS lease."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from test_application_controller import FakeCapture, FakeLive, wait_for_state
from typer.testing import CliRunner

from here import cli, distribution, entrypoints, logging_setup
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.composition import RootAdmission, RootAdmissionError
from here.memory.service import MemoryService
from here.output.ownership import FileLease, LeaseBusy, retain_for_job
from here.recording.isolated import WindowsRecordingHandle
from here.ui.contract import ApplicationUiAdapter

_TIMEOUT = 8
_HOLD_CAPTURE = """
import sys
import time
import types
from pathlib import Path

src, path, ready = sys.argv[1:]
package = types.ModuleType("here")
package.__path__ = [src]
sys.modules["here"] = package
from here.output.ownership import FileLease

lease = FileLease(Path(path), timeout=0)
Path(ready).touch()
time.sleep(30)
"""


def _capture_path(root: Path) -> Path:
    return root / ".locks" / "capture.lock"


@pytest.fixture
def foreign_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, subprocess.Popen[bytes]]]:
    root = tmp_path / "library"
    (root / "alias").mkdir(parents=True)
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(tmp_path / "sessions"))
    path = _capture_path(root)
    path.parent.mkdir()
    ready = tmp_path / "owner-ready"
    env = {
        name: os.environ[name]
        for name in ("SYSTEMROOT", "WINDIR", "LOCALAPPDATA", "XDG_DATA_HOME")
        if name in os.environ
    }
    with subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _HOLD_CAPTURE,
            str(Path(__file__).resolve().parents[1] / "src"),
            str(path),
            str(ready),
        ],
        cwd=tmp_path,
        env=env,
    ) as child:
        try:
            deadline = time.monotonic() + _TIMEOUT
            while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists(), "synthetic owner failed to acquire the OS lease"
            assert child.poll() is None
            yield root, child
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=_TIMEOUT)


def _assert_busy(path: Path) -> None:
    try:
        lease = FileLease(path, timeout=0, create=False)
    except LeaseBusy:
        return
    except FileNotFoundError:
        pytest.fail("Capture did not create the lease at the canonical root")
    lease.close()
    pytest.fail("Capture lease became available before native teardown")


class _SyntheticCaptureFailure(RuntimeError):
    pass


@pytest.mark.parametrize("surface", ["gui", "cli", "standalone"])
def test_normal_start_refuses_cross_process_holder_before_device_open(
    surface, foreign_capture, tmp_path, monkeypatch, capsys
):
    root, holder = foreign_capture
    # Use a valid lexical alias for the same root, without a symlink or junction.
    core_root = root / "alias" / ".." if surface != "gui" else root
    calls = []

    def open_devices(*args):
        calls.append("opened")
        raise _SyntheticCaptureFailure("synthetic device startup")

    core = HereApplicationController(
        memory_service=MemoryService(core_root),
        capture_factory=open_devices,
        live_factory=lambda *_: FakeLive(),
    )
    if surface == "gui":
        adapter = ApplicationUiAdapter(core, output_dir=tmp_path / "sessions", active_root=root)
        try:
            adapter.start_recording()
        except (LeaseBusy, RootAdmissionError):
            pass
        finally:
            core.wait_until_terminal(_TIMEOUT)
    else:
        monkeypatch.setattr(cli, "create_default_controller", lambda: core)
        monkeypatch.setattr(distribution, "ApplicationMutex", nullcontext)
        monkeypatch.setattr(logging_setup, "configure_logging", lambda *args: None)
        argv, entry = (
            (["here", "record"], entrypoints.cli_main)
            if surface == "cli"
            else (["record"], entrypoints.record_main)
        )
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as error:
            entry()
        assert error.value.code == 1
        assert "Ya hay una grabación activa en esta biblioteca." in capsys.readouterr().err
    assert holder.poll() is None
    assert calls == [], f"{surface} reached device startup while another process held capture"


def test_queries_coexist_and_dead_capture_owner_permits_ordinary_retry(foreign_capture, tmp_path):
    root, holder = foreign_capture
    # This is an ordinary catalog command and must never take the capture lease.
    result = CliRunner().invoke(cli.app, ["meetings", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert holder.poll() is None

    holder.kill()
    holder.wait(timeout=_TIMEOUT)
    path = _capture_path(root)
    assert path.is_file(), "fixture must leave the stale lock inode in place"

    reached_devices = Event()

    def open_devices(*args):
        reached_devices.set()
        _assert_busy(path)
        raise _SyntheticCaptureFailure("synthetic device startup")

    core = HereApplicationController(
        memory_service=MemoryService(root),
        capture_factory=open_devices,
        live_factory=lambda *_: FakeLive(),
    )
    core.start(StartRequest(output_dir=tmp_path / "sessions"))
    result = core.wait_until_terminal(_TIMEOUT)
    assert reached_devices.is_set()
    assert result.state is ApplicationState.FAILED
    assert result.last_error is not None
    assert result.last_error.message == "synthetic device startup"
    FileLease(path, timeout=0, create=False).close()


@pytest.mark.parametrize("startup_failure", [False, True], ids=["cancel", "helper-start-failure"])
def test_lease_covers_native_cleanup_and_existing_root_admission(
    startup_failure, tmp_path, monkeypatch
):
    root = tmp_path / "library"
    source = tmp_path / "sessions"
    target = tmp_path / "destination"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    reaping = Event()
    finish_reap = Event()
    capture = FakeCapture()

    def reap_helper():
        reaping.set()
        finish_reap.wait(_TIMEOUT)

    def open_devices(*args):
        assert retain_for_job(reap_helper), "native teardown must be enrolled in the owned job"
        if startup_failure:
            raise _SyntheticCaptureFailure("synthetic helper startup")
        return capture

    core = HereApplicationController(
        memory_service=MemoryService(root),
        capture_factory=open_devices,
        live_factory=lambda *_: FakeLive(),
    )
    adapter = ApplicationUiAdapter(core, output_dir=source, active_root=root)
    try:
        adapter.start_recording()
        if not startup_failure:
            wait_for_state(core, ApplicationState.RECORDING, _TIMEOUT)
            adapter.cancel_recording()
        assert reaping.wait(_TIMEOUT), "native cleanup did not begin"
        assert not core.snapshot.worker_complete
        with pytest.raises(LeaseBusy), RootAdmission().relocation(root, target):
            pytest.fail("cutover admitted before the enrolled capture job settled")
        _assert_busy(_capture_path(root))
    finally:
        capture.done.set()
        finish_reap.set()
        core.wait_until_terminal(_TIMEOUT)

    assert core.snapshot.state is (
        ApplicationState.FAILED if startup_failure else ApplicationState.CANCELLED
    )
    FileLease(_capture_path(root), timeout=0, create=False).close()
    with RootAdmission().relocation(root, target):
        pass


@pytest.mark.parametrize("thread_name", ["here-capture-owner", "here-capture-live"])
def test_real_handle_reaps_helper_under_capture_lease_if_thread_start_fails(
    thread_name, tmp_path, monkeypatch
):
    root = tmp_path / "library"
    sessions = tmp_path / "sessions"
    entered_close = Event()
    allow_close = Event()
    escaped = Event()
    unsettled = []
    error = RuntimeError(f"Synthetic start failure: {thread_name}")

    class Helper:
        messages = Queue()
        dropped = False
        process = SimpleNamespace(poll=lambda: None, returncode=None)

        def get(self, _key):
            return None

        def close(self):
            entered_close.set()
            assert allow_close.wait(_TIMEOUT), "fixture never released helper close"

    original_start = Thread.start
    original_run = WindowsRecordingHandle._run

    def refuse_thread_start(thread):
        if thread.name == thread_name:
            raise error
        original_start(thread)

    def observe_owner(handle, *args):
        try:
            original_run(handle, *args)
        except RuntimeError as exc:
            # The broken live start escapes before the owner signals readiness.
            # Save the handle so fixture teardown can unblock the application job.
            unsettled.append((handle, exc))
            escaped.set()

    def open_devices(_request, sink):
        return WindowsRecordingHandle(
            "microphone",
            sessions_root=sessions,
            helper_factory=lambda *_: Helper(),
            block_sink=sink,
        )

    monkeypatch.setattr(Thread, "start", refuse_thread_start)
    monkeypatch.setattr(WindowsRecordingHandle, "_run", observe_owner)
    core = HereApplicationController(
        memory_service=MemoryService(root),
        capture_factory=open_devices,
        live_factory=lambda *_: FakeLive(),
    )
    core.start(StartRequest(output_dir=sessions))
    try:
        deadline = time.monotonic() + _TIMEOUT
        while (
            not entered_close.is_set()
            and not escaped.is_set()
            and not core.snapshot.worker_complete
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert entered_close.is_set(), "Thread start failed without closing the launched helper"
        assert not core.snapshot.worker_complete
        _assert_busy(_capture_path(root))
    finally:
        allow_close.set()
        for handle, exc in unsettled:
            handle._error = exc
            handle._ready.set()
        snapshot = core.wait_until_terminal(_TIMEOUT)

    assert snapshot.worker_complete
    assert snapshot.state is ApplicationState.FAILED
    assert snapshot.last_error is not None
    assert snapshot.last_error.message == str(error)
    FileLease(_capture_path(root), timeout=0, create=False).close()
