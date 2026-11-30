"""Elect one desktop per preferences anchor and relay a local restore request."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from hashlib import sha256

from here.config.paths import get_preferences_path
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import validate_session_directory
from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket

_STARTUP_TIMEOUT = 8.0
_CONNECT_TIMEOUT_MS = 100
_REQUEST = b"R"
_ACK = b"A"


class SingleInstanceError(RuntimeError):
    """The desktop election or restore request could not complete."""


class SingleInstance:
    def __init__(self) -> None:
        self._anchor = get_preferences_path().parent
        anchor_key = os.path.normcase(str(self._anchor))
        namespace = sha256(os.fsencode(anchor_key)).hexdigest()[:32]
        self._name = f"here-desktop-{namespace}"
        self._server = QLocalServer()
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self._server.setMaxPendingConnections(8)
        self._server.newConnection.connect(self._accept_connections)
        self._lease: FileLease | None = None
        self._restore: Callable[[], None] | None = None
        self._restore_pending = False

    def try_claim(self) -> bool:
        """Listen as owner, or return false after the current owner accepts restore."""
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        validate_session_directory(self._anchor)
        self._anchor.mkdir(parents=True, exist_ok=True)
        while time.monotonic() < deadline:
            try:
                lease = FileLease(self._anchor / ".desktop.lock", timeout=0)
            except LeaseBusy:
                if self._send_restore(deadline):
                    return False
                time.sleep(0.025)
                continue

            self._lease = lease
            # Only the elected process can remove a stale socket from a dead owner.
            QLocalServer.removeServer(self._name)
            if self._server.listen(self._name):
                return True
            raise SingleInstanceError("No se pudo iniciar la comunicación local de Here.")
        raise SingleInstanceError("Here no respondió. Volvé a intentar abrir la ventana.")

    def close(self) -> None:
        self._server.close()
        self._restore = None
        for socket in self._server.findChildren(QLocalSocket):
            socket.abort()
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def on_restore(self, callback: Callable[[], None]) -> None:
        self._restore = callback
        if self._restore_pending:
            self._restore_pending = False
            callback()

    def _send_restore(self, deadline: float) -> bool:
        def remaining_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000))

        socket = QLocalSocket()
        try:
            socket.connectToServer(self._name)
            if not socket.waitForConnected(min(_CONNECT_TIMEOUT_MS, remaining_ms())):
                return False
            if socket.write(_REQUEST) != len(_REQUEST):
                return False
            if socket.bytesToWrite() and not socket.waitForBytesWritten(remaining_ms()):
                return False
            if not socket.bytesAvailable():
                socket.waitForReadyRead(remaining_ms())
            return socket.read(2) == _ACK
        finally:
            socket.abort()

    def _accept_connections(self) -> None:
        while socket := self._server.nextPendingConnection():
            socket.setReadBufferSize(2)
            socket.readyRead.connect(lambda connection=socket: self._receive(connection))
            socket.disconnected.connect(socket.deleteLater)
            timeout = QTimer(socket)
            timeout.setSingleShot(True)
            timeout.timeout.connect(socket.abort)
            timeout.start(1000)
            if socket.bytesAvailable():
                self._receive(socket)

    def _receive(self, socket: QLocalSocket) -> None:
        accepted = socket.read(2) == _REQUEST
        if accepted:
            socket.write(_ACK)
        socket.disconnectFromServer()
        if not accepted:
            return
        if self._restore is None:
            self._restore_pending = True
        else:
            self._restore()
