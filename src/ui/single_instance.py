"""Elect one desktop per preferences anchor and relay a local restore request."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from hashlib import sha256
from threading import Event, Lock

from here.config.paths import get_preferences_path
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import validate_session_directory
from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket

_STARTUP_TIMEOUT = 8.0
_CONNECT_TIMEOUT_MS = 100
_REQUEST = b"R"
_ACK = b"A"
_DRAINING = b"D"


class SingleInstanceError(RuntimeError):
    """The desktop election or restore request could not complete."""


class SingleInstance(QThread):
    restore_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._anchor = get_preferences_path().parent
        anchor_key = os.path.normcase(str(self._anchor))
        namespace = sha256(os.fsencode(anchor_key)).hexdigest()[:32]
        self._name = f"here-desktop-{namespace}"
        self._listener_ready = Event()
        self._listening = False
        self._request_lock = Lock()
        self._request_enqueued = False
        self._draining = False
        self._lease: FileLease | None = None
        self._restore: Callable[[], None] | None = None
        self._restore_pending = False
        self.restore_requested.connect(self._deliver_restore, Qt.ConnectionType.QueuedConnection)

    def try_claim(self) -> bool:
        """Listen as owner, or return false after the current owner accepts restore."""
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        saw_draining = False
        validate_session_directory(self._anchor)
        self._anchor.mkdir(parents=True, exist_ok=True)
        while time.monotonic() < deadline:
            try:
                lease = FileLease(self._anchor / ".desktop.lock", timeout=0)
            except LeaseBusy:
                reply = self._send_restore(deadline)
                if reply == _ACK:
                    return False
                saw_draining |= reply == _DRAINING
                time.sleep(0.025)
                continue

            self._lease = lease
            self.start()
            remaining = max(0.0, deadline - time.monotonic())
            if self._listener_ready.wait(remaining) and self._listening:
                return True
            raise SingleInstanceError("No se pudo iniciar la comunicación local de Here.")
        if saw_draining:
            raise SingleInstanceError("Here se está cerrando. Volvé a intentar abrirlo.")
        raise SingleInstanceError("Here no respondió. Volvé a intentar abrir la ventana.")

    def run(self) -> None:
        # The listener must be able to accept an intent while the GUI composes
        # the library or waits in a startup dialog.
        listener = _RestoreListener(self._respond_to_restore)
        try:
            # Only the elected process can remove a stale socket from a dead owner.
            QLocalServer.removeServer(self._name)
            self._listening = listener.listen(self._name)
            self._listener_ready.set()
            if self._listening and not self.isInterruptionRequested():
                self.exec()
        finally:
            self._listener_ready.set()
            listener.shutdown()

    def close(self) -> None:
        self.stop_accepting_restore()
        self._restore = None
        if self._lease is not None:
            self.requestInterruption()
            self.quit()
            self.wait()
            self._lease.close()
            self._lease = None

    def on_restore(self, callback: Callable[[], None]) -> None:
        self._restore = callback
        if self._restore_pending:
            self._restore_pending = False
            callback()

    def stop_accepting_restore(self) -> None:
        """Refuse new restore requests while the owner drains under its lease."""
        with self._request_lock:
            self._draining = True
        self._restore_pending = False

    def _respond_to_restore(self, socket: QLocalSocket) -> None:
        with self._request_lock:
            if self._draining:
                socket.write(_DRAINING)
                return
            socket.write(_ACK)
            notify = not self._request_enqueued
            self._request_enqueued = True
        if notify:
            self.restore_requested.emit()

    @Slot()
    def _deliver_restore(self) -> None:
        with self._request_lock:
            self._request_enqueued = False
            if self._draining:
                return
        if self._restore is None:
            self._restore_pending = True
        else:
            self._restore()

    def _send_restore(self, deadline: float) -> bytes:
        def remaining_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000))

        socket = QLocalSocket()
        try:
            socket.connectToServer(self._name)
            if not socket.waitForConnected(min(_CONNECT_TIMEOUT_MS, remaining_ms())):
                return b""
            if socket.write(_REQUEST) != len(_REQUEST):
                return b""
            if socket.bytesToWrite() and not socket.waitForBytesWritten(remaining_ms()):
                return b""
            if not socket.bytesAvailable():
                socket.waitForReadyRead(remaining_ms())
            return bytes(socket.read(2).data())
        finally:
            socket.abort()


class _RestoreListener(QLocalServer):
    def __init__(self, respond_to_restore: Callable[[QLocalSocket], None]) -> None:
        super().__init__()
        self._respond_to_restore = respond_to_restore
        self.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.setMaxPendingConnections(8)
        self.newConnection.connect(self._accept_connections)

    def shutdown(self) -> None:
        self.close()
        for socket in self.findChildren(QLocalSocket):
            socket.abort()

    @Slot()
    def _accept_connections(self) -> None:
        respond_to_restore = self._respond_to_restore
        while socket := self.nextPendingConnection():
            socket.setReadBufferSize(2)
            socket.readyRead.connect(
                lambda connection=socket: _receive_restore(connection, respond_to_restore)
            )
            socket.disconnected.connect(socket.deleteLater)
            timeout = QTimer(socket)
            timeout.setSingleShot(True)
            timeout.timeout.connect(socket.abort)
            timeout.start(1000)
            if socket.bytesAvailable():
                _receive_restore(socket, respond_to_restore)


def _receive_restore(socket: QLocalSocket, respond: Callable[[QLocalSocket], None]) -> None:
    if socket.read(2) == _REQUEST:
        respond(socket)
    socket.disconnectFromServer()
