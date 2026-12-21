"""Bounded local distribution checks and Windows installation lifetime guard."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

APP_MUTEX = "here.application.94BE3378-6B95-48A1-BD13-C534746C7319"


class ApplicationMutex:
    """Keep the Inno application mutex alive without preventing multiple launches."""

    def __init__(self, name: str = APP_MUTEX):
        from here.config.paths import is_development

        self.name = name + ".dev" if name == APP_MUTEX and is_development() else name
        self.handle = None

    def __enter__(self):
        if sys.platform == "win32":
            from ctypes import wintypes

            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
            self.kernel.CreateMutexW.restype = wintypes.HANDLE
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.handle = self.kernel.CreateMutexW(None, False, self.name)
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())
        return self

    def __exit__(self, *arguments):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _helper_proof() -> dict[str, bool]:
    """Exercise the real fixed child dispatch, rejecting before any hardware import."""
    from here.audio_helper import _encode, helper_command
    from here.recording.process_owner import WindowsProcessOwner

    def launch():
        process = subprocess.Popen(
            helper_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            owner = WindowsProcessOwner(process) if sys.platform == "win32" else None
        except BaseException:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
            raise
        return process, owner

    process, owner = launch()
    try:
        output, _ = process.communicate(
            _encode({"action": "invalid-smoke-request", "parameters": {}}), timeout=10
        )
        message = json.loads(output)
        rejected = process.returncode == 1 and message == {
            "kind": "error",
            "message": "Unsupported internal audio action",
        }
        if not rejected:
            raise RuntimeError("Frozen helper failed the bounded rejection check")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if owner:
            owner.close()
        process.stdin.close()
        process.stdout.close()
    process, owner = launch()
    try:
        # Keep stdin open: a real child waits on its fixed initial frame. Reap it
        # on a bounded deadline, without supplying an action or opening devices.
        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        else:
            raise RuntimeError("Helper did not wait for its initial request")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if owner:
            owner.close()
        process.stdin.close()
        process.stdout.close()
    return {"helper_rejected_request": rejected, "helper_timeout_reaped": True}


def _qt_local_ipc_proof() -> bool:
    """Exchange bytes over an owned local endpoint, even on the offscreen platform."""
    from PySide6.QtNetwork import QLocalServer, QLocalSocket

    def transfer(sender: QLocalSocket, receiver: QLocalSocket, payload: bytes) -> bool:
        if sender.write(payload) != len(payload):
            return False
        sender.flush()
        if sender.bytesToWrite() and not sender.waitForBytesWritten(1000):
            return False
        if not receiver.bytesAvailable() and not receiver.waitForReadyRead(1000):
            return False
        return bytes(receiver.readAll().data()) == payload

    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    client = QLocalSocket()
    peer = None
    name = f"here-smoke-{uuid4().hex}"
    try:
        if not server.listen(name):
            return False
        client.connectToServer(name)
        if (
            client.state() != QLocalSocket.LocalSocketState.ConnectedState
            and not client.waitForConnected(1000)
        ):
            return False
        if not server.hasPendingConnections():
            connected, _timed_out = server.waitForNewConnection(1000)
            if not connected:
                return False
        peer = server.nextPendingConnection()
        return peer is not None and transfer(client, peer, b"q") and transfer(peer, client, b"a")
    finally:
        if peer is not None:
            peer.abort()
        client.abort()
        server.close()


def _qt_tray_proof() -> bool:
    """Construct a configured, hidden tray object without depending on the desktop shell."""
    from PySide6.QtGui import QColor, QIcon, QPixmap
    from PySide6.QtWidgets import QSystemTrayIcon

    pixmap = QPixmap(16, 16)
    pixmap.fill(QColor("white"))
    tray = QSystemTrayIcon(QIcon(pixmap))
    return not tray.icon().isNull() and not tray.isVisible()


def _fts5_proof() -> bool:
    from here.memory.service import fts_available

    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        return fts_available(connection)


def _qt_multimedia_proof() -> bool:
    from PySide6.QtMultimedia import QMediaPlayer

    player = QMediaPlayer()
    return player.isAvailable()


def _native_search_proof(data_dir: Path) -> bool:
    """Observe both native encoders in a real search over one synthetic segment."""
    from here.memory.database import LibraryConnection, open_library
    from here.memory.models import (
        Meeting,
        MeetingStatus,
        SearchPage,
        SearchQuery,
        Segment,
        TranscriptRevision,
    )
    from here.memory.repository import MemoryRepository
    from here.memory.search import SearchService
    from here.memory.service import MemoryService

    memory = MemoryService(data_dir)
    meeting_id, revision_id, segment_id = (str(uuid4()) for _ in range(3))
    text = "synthetic search smoke"
    with (
        contextlib.closing(open_library(data_dir)) as library,
        MemoryRepository(library).transaction() as repo,
    ):
        repo.insert_meeting(Meeting(id=meeting_id, status=MeetingStatus.COMPLETED))
        repo.insert_revision(
            TranscriptRevision(
                id=revision_id,
                meeting_id=meeting_id,
                revision_number=1,
                raw_text=text,
                provider="synthetic",
                model="synthetic",
                origin="smoke",
                content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
        repo.insert_segments(
            (Segment(id=segment_id, revision_id=revision_id, ordinal=0, text=text),)
        )
        repo.activate_revision(meeting_id, revision_id)
    memory.reindex()
    aggregate_seen = False
    active_seen = False

    def observe(statement: str) -> None:
        nonlocal aggregate_seen, active_seen
        if statement.startswith("SELECT here_search_v2_fts_batch("):
            aggregate_seen = True
        elif statement.startswith("SELECT here_search_v2_active_row("):
            active_seen = True

    def connect() -> LibraryConnection:
        library = open_library(data_dir)
        library.connection.set_trace_callback(observe)
        return library

    page = SearchService(connect).search(SearchQuery(text=text))
    return (
        aggregate_seen
        and active_seen
        and isinstance(page, SearchPage)
        and not page.degraded
        and tuple(hit.segment_id for hit in page.items) == (segment_id,)
    )


@contextlib.contextmanager
def _isolated_environment(root: Path):
    keys = (
        "HERE_DATA_DIR",
        "HERE_ENV_FILE",
        "HERE_SETTINGS_FILE",
        "LOCALAPPDATA",
        "XDG_DATA_HOME",
        "OPENAI_API_KEY",
        "TRANSCRIPTIONS_DIR",
    )
    previous = {key: os.environ.get(key) for key in keys}
    os.environ["HERE_DATA_DIR"] = str(root / "data")
    os.environ["HERE_ENV_FILE"] = str(root / "absent.env")
    os.environ["HERE_SETTINGS_FILE"] = str(root / "preferences.ini")
    os.environ["LOCALAPPDATA"] = str(root / "local-app-data")
    os.environ["XDG_DATA_HOME"] = str(root / "xdg-data")
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("TRANSCRIPTIONS_DIR", None)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def smoke_check(report_path: Path) -> int:
    """Initialize the production desktop on empty owned paths; never record/upload."""
    checks = {}
    report = {
        "schema": 1,
        "status": "failed",
        "version": importlib.metadata.version("here"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "checks": checks,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="here-smoke-") as scratch:
            scratch_root = Path(scratch)
            with _isolated_environment(scratch_root):
                # Imports are local-only. Constructing OpenAI clients and invoking
                # capture/diagnostic operations are deliberately outside this check.
                import here.application  # noqa: F401
                import here.recording.windows  # noqa: F401
                import here.transcription.client  # noqa: F401
                import soundfile
                from here.config.settings import get_settings
                from here.ui.gui import create_production_desktop
                from PySide6.QtCore import qVersion

                desktop = create_production_desktop()
                desktop.show()
                desktop.application.processEvents()
                checks["desktop_visible"] = desktop.main_window.isVisible()
                checks["provider_configured"] = get_settings().OPENAI_API_KEY is not None
                checks["hardware_opened"] = False
                checks["recording_started"] = desktop.controller.snapshot.has_active_work
                checks["editable_finder"] = any(
                    name.startswith("__editable__") for name in sys.modules
                )
                checks["windowed_stdio_absent"] = sys.stdout is None and sys.stderr is None
                report["qt"] = qVersion()
                report["libsndfile"] = soundfile.__libsndfile_version__
                desktop.request_exit()
                deadline = time.monotonic() + 10
                while desktop.jobs.busy and time.monotonic() < deadline:
                    desktop.application.processEvents()
                    time.sleep(0.01)
                if desktop.jobs.busy:
                    raise TimeoutError("Desktop jobs did not drain")
                checks["jobs_drained"] = True
                desktop.main_window.close()
                desktop.overlay.close()
                desktop.application.processEvents()
                checks["qt_local_ipc"] = _qt_local_ipc_proof()
                if not checks["qt_local_ipc"]:
                    raise RuntimeError("Qt local IPC smoke round trip failed")
                checks["qt_tray_constructed"] = _qt_tray_proof()
                if not checks["qt_tray_constructed"]:
                    raise RuntimeError("Qt tray smoke could not construct a hidden icon")
                checks["fts5_available"] = False
                checks["fts5_available"] = _fts5_proof()
                if not checks["fts5_available"]:
                    raise RuntimeError("SQLite FTS5 could not create a temporary virtual table")
                checks["multimedia_loadable"] = False
                checks["multimedia_loadable"] = _qt_multimedia_proof()
                if not checks["multimedia_loadable"]:
                    raise RuntimeError("QtMultimedia could not initialize a media player")
                checks.update(_helper_proof())
                if report["frozen"] and sys.platform == "win32":
                    native_search = _native_search_proof(scratch_root / "native-search")
                    checks["native_search_v2"] = native_search
                    if not native_search:
                        raise RuntimeError("Frozen search did not use the audited SQLite extension")
                if not checks["desktop_visible"] or checks["recording_started"]:
                    raise RuntimeError("Desktop startup check failed")
                report["status"] = "ok"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


def dispatch_smoke_check():
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-check":
        return smoke_check(Path(sys.argv[2]).resolve())
    return None
