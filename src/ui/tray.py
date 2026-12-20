"""Optional system-tray actions for the desktop application."""

from collections.abc import Callable

from PySide6.QtWidgets import QMenu, QStyle, QSystemTrayIcon, QWidget


class DesktopTray(QSystemTrayIcon):
    def __init__(
        self,
        parent: QWidget,
        *,
        restore: Callable[[], None],
        record: Callable[[], None],
        quit_app: Callable[[], None],
    ) -> None:
        icon = parent.windowIcon()
        if icon.isNull():
            icon = parent.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        super().__init__(icon, parent)
        self.setToolTip("Here Dev" if parent.windowTitle() == "Here Dev" else "Here")
        self._menu = QMenu(parent)
        self._menu.addAction("Abrir", restore)
        self._record_action = self._menu.addAction("Iniciar", record)
        self._menu.addAction("Salir", quit_app)
        self.setContextMenu(self._menu)

    def set_recording_enabled(self, enabled: bool) -> None:
        self._record_action.setEnabled(enabled)
