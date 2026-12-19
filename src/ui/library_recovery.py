"""Recovery actions belong to the library and always require an explicit retry."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from html import escape
from math import isfinite

from here.application.recovery import RecoveryCandidate
from here.ui.identity import icon
from here.ui.theme import ChoiceBox, desktop_theme
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


def _session_label(item: RecoveryCandidate) -> str:
    name = item.display_id
    try:
        start = datetime.strptime(name, "%Y%m%d_%H%M%S")
    except ValueError:
        pass  # Imported sessions can have arbitrary identifiers.
    else:
        name = start.strftime("%d/%m/%Y %H:%M:%S")
    states = {
        "interrupted": "Interrumpida",
        "failed": "Fallida",
        "cancelled": "Cancelada",
        "completed": "Completada",
    }
    duration = "Duración desconocida"
    value = item.recorded_duration_seconds
    if isfinite(value) and value >= 0:
        minutes, seconds = divmod(int(value), 60)
        duration = f"{minutes:02d}:{seconds:02d}"
    state = states.get(item.status, item.status)
    text = f"{name}   ·   {duration}   ·   {state}"
    if item.error_summary:
        text += f"   ·   {item.error_summary}"
    return text


class RecoveryBar(QFrame):
    requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "panel")
        self._idle = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        self._label = QLabel()
        self._label.setObjectName("recoveryLabel")
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setWordWrap(True)
        self._label.setProperty("role", "note")
        self._heading = QLabel("Sesiones recuperables")
        self._heading.setProperty("role", "heading")
        self._selector = ChoiceBox()
        self._selector.setObjectName("recoverySelector")
        self._selector.setAccessibleName("Sesión para recuperar")
        self._selector.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._retry = QPushButton(icon("history", desktop_theme().secondary), "Reintentar")
        self._retry.setObjectName("recoverButton")
        self._retry.setAccessibleName("Recuperar y reintentar la sesión elegida")
        self._retry.clicked.connect(lambda: self.requested.emit(self._selector.currentData()))
        self._selector.currentIndexChanged.connect(self._sync)
        row = QHBoxLayout()
        row.addWidget(self._heading)
        row.addWidget(self._selector, 1)
        row.addWidget(self._retry)
        layout.addLayout(row)
        layout.addWidget(self._label)
        self.hide()

    def set_idle(self, idle: bool) -> None:
        self._idle = idle
        self._sync()

    def _sync(self) -> None:
        candidate = self._selector.currentData()
        self._selector.setEnabled(self._idle)
        self._retry.setEnabled(self._idle and candidate is not None and candidate.can_retry)
        self._selector.setToolTip(escape(self._selector.currentText()))

    def show_error(self, message: str) -> None:
        self._label.setText(message)
        self._label.show()
        self.show()

    def populate(self, candidates: Sequence[RecoveryCandidate], message: str) -> None:
        previous = self._selector.currentData()
        self._selector.clear()
        for item in candidates:
            self._selector.addItem(_session_label(item), item)
            if item == previous:
                self._selector.setCurrentIndex(self._selector.count() - 1)
        self._label.setText(message)
        self._label.setVisible(bool(message))
        self._selector.setVisible(bool(candidates))
        self._retry.setVisible(bool(candidates))
        self.setVisible(bool(message or candidates))
        self._sync()
