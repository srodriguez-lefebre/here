"""Compact project-aware Home controls, with advanced settings off the main page."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import disk_usage
from time import monotonic

from here.application.capture_options_trial import play_trial, record_trial
from here.ui.bridge import BackgroundJobs
from here.ui.capture_options_keys import GlobalKeys, shortcut
from here.ui.contract import ApplicationSnapshot, ApplicationState, SourceMode
from here.ui.identity import icon
from here.ui.theme import ChoiceBox, desktop_theme
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIntValidator, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

RECORDING = ApplicationState.RECORDING
PAUSED = ApplicationState.PAUSED
ACTIVE = {RECORDING, PAUSED}
LIVE_MODES = ("live", "realtime")
KEYS = {"toggle": "Iniciar o detener", "pause": "Pausar o reanudar", "mark": "Destacar"}
MODES = {
    "audio_only": ("Solo grabar", "Solo audio. No se envía a OpenAI para transcribir."),
    "deferred": ("Al finalizar", "Al detener, se envía el audio a OpenAI para transcribirlo."),
    "live": ("Por intervalos", "Se envían fragmentos de audio a OpenAI mientras grabás."),
    "realtime": (
        "Tiempo real",
        "OpenAI transcribe en vivo para Halo y en paralelo diariza por intervalos. "
        "Ambos canales pueden generar cargos. Si falla, Here puede reenviar el audio al detener.",
    ),
    "local": ("Local", "Al detener, se transcribe en esta PC con whisper.cpp."),
}


def _number(value: object, default: int, minimum: int = 1, maximum: int = 86400) -> int:
    return value if type(value) is int and minimum <= value <= maximum else default


def _valid_seconds(box: QComboBox) -> bool:
    text = box.currentText()
    return text.isascii() and text.isdecimal() and len(text) <= 5 and 1 <= int(text) <= 86400


def _seconds(name: str, choices: tuple[int, ...]) -> QComboBox:
    box: QComboBox = ChoiceBox()
    box.setAccessibleName(name)
    box.setEditable(True)
    box.setMinimumContentsLength(5)
    box.setMinimumWidth(max(86, box.fontMetrics().horizontalAdvance("90000") + 48))
    box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    box.setValidator(QIntValidator(1, 86400, box))
    edit = box.lineEdit()
    if edit:
        edit.setMaxLength(5)
        edit.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        edit.setTextMargins(4, 0, 2, 0)
    box.addItems([str(n) for n in choices])
    box.setToolTip("Elegí un valor o escribí los segundos que quieras (1 a 86400).")
    return box


def _gear(title: str, hint: str) -> QPushButton:
    button = QPushButton()
    button.setProperty("role", "gear")
    button.setIcon(icon("gear", desktop_theme().secondary))
    button.setIconSize(QSize(18, 18))
    button.setFixedWidth(34)
    button.setAccessibleName(title)
    button.setToolTip(hint)
    return button


class CaptureOptions(QWidget):
    changed = Signal()
    startRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    assistantRequested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        output_dir: Path | None = None,
        jobs: BackgroundJobs | None = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = jobs if jobs is not None else BackgroundJobs()
        self._jobs.finished.connect(self._trial_done)
        self._trial_id: int | None = None
        self._source = SourceMode.BOTH
        self._preview = False
        self._keys = GlobalKeys()
        self.destroyed.connect(self._keys.close)
        self._state = ApplicationState.IDLE
        self._marks: list[dict] = []
        self._total = self._start = self._last = self._signal = self._peak_until = 0.0
        self._stopping = False
        self._budget: int | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        self._values: dict = {}
        self._loading = False
        self._key_error = ""
        self._next_space_check = 0.0
        self._space = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(6)
        layout.addLayout(row)
        self.mode = ChoiceBox()
        self.mode.setAccessibleName("Transcripción")
        for key, (title, _) in MODES.items():
            if key == "local" and not all(
                os.getenv(k) and Path(os.environ[k]).is_file()
                for k in ("HERE_WHISPER_CLI", "HERE_WHISPER_MODEL")
            ):
                continue
            self.mode.addItem(title, key)
        row.addWidget(self.mode)
        self.interval = _seconds("Intervalo en segundos", (30, 60, 120, 300, 600))
        self.interval.setValidator(QIntValidator(15, 900, self.interval))
        self.interval.setToolTip("Entre 15 y 900 segundos")
        self.unit = QLabel("s")
        row.addWidget(self.interval)
        row.addWidget(self.unit)
        self.more = _gear(
            "Ajustes de captura", "Temporizador, destacados, atajos y prueba de 10 segundos"
        )
        self.more.clicked.connect(self._advanced)
        row.addWidget(self.more)
        self.flag = QPushButton("Destacar")
        self.flag.clicked.connect(self.mark)
        row.addWidget(self.flag)
        row.addStretch()
        self.assistant_button = QPushButton("Asistencia")
        self.assistant_button.setObjectName("assistanceToggle")
        self.assistant_button.setCheckable(True)
        self.assistant_button.setIconSize(QSize(18, 18))
        self._checks = (icon("unchecked", desktop_theme().secondary), icon("checked", "#6347ee"))
        self.assistant_button.setIcon(self._checks[0])
        self.assistant_button.toggled.connect(self._show_assistance)
        row.addWidget(self.assistant_button)
        self.assistant_settings_button = _gear(
            "Ajustes de asistencia", "Preferencias e historial de asistencia"
        )
        self.assistant_settings_button.clicked.connect(self.assistantRequested)
        row.addWidget(self.assistant_settings_button)
        self._status_text = ""
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setProperty("role", "note")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.mode.currentIndexChanged.connect(self._change)
        self.interval.currentTextChanged.connect(self._change)
        self._dir = output_dir
        self.load({})
        self.apply_snapshot(ApplicationSnapshot())

    def set_preview(self) -> None:
        self._preview = True
        self._keys.close()

    def set_source_mode(self, mode: SourceMode) -> None:
        self._source = mode

    def set_budget(self, seconds: int | None) -> None:
        """Arm the next recording. The caller refuses starts with zero remaining."""
        self._budget = seconds

    def set_output_dir(self, path: Path) -> None:
        self._dir = path
        self._next_space_check = 0
        self._tick()

    def _change(self) -> None:
        live = self.mode.currentData() in LIVE_MODES
        self.interval.setVisible(live)
        self.unit.setVisible(live)
        self.mode.setToolTip(self.notice())
        self._show_status()
        if not self._loading:
            self.changed.emit()

    def _show_assistance(self, enabled: bool) -> None:
        self.assistant_button.setIcon(self._checks[int(enabled)])
        self._show_status()

    def _show_status(self) -> None:
        text = self._status_text
        if self.assistant_button.isChecked() and self.mode.currentData() not in LIVE_MODES:
            hint = "Para usar Asistencia, elegí Tiempo real o Por intervalos."
            text = f"{text} · {hint}" if text else hint
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def notice(self) -> str:
        return MODES[self.mode.currentData()][1]

    def valid_interval(self) -> bool:
        return _valid_seconds(self.interval) and 15 <= int(self.interval.currentText()) <= 900

    def options(self) -> dict:
        return {
            **self._values,
            "shortcuts": dict(self._values["shortcuts"]),
            "mode": self.mode.currentData(),
            "interval_seconds": int(self.interval.currentText()) if self.valid_interval() else 300,
        }

    def load(self, settings: dict) -> None:
        self._loading = True
        mode = settings.get("mode")
        idx = self.mode.findData(mode) if isinstance(mode, str) else -1
        self.mode.setCurrentIndex(max(0, idx))
        self.interval.setEditText(str(_number(settings.get("interval_seconds"), 300, 15, 900)))
        keys = settings.get("shortcuts")
        shortcuts = {
            key: keys[key]
            for key in KEYS
            if isinstance(keys, dict) and isinstance(keys.get(key), str)
        }
        self._values = {
            "before_seconds": _number(settings.get("before_seconds"), 15),
            "after_seconds": _number(settings.get("after_seconds"), 15),
            "stop_minutes": _number(settings.get("stop_minutes"), 0, 0, 1440),
            "shortcuts": shortcuts,
        }
        if not self._preview:
            failures = self._keys.bind(
                shortcuts, {"toggle": self._toggle, "pause": self._pause, "mark": self.mark}
            )
            self._key_error = "Atajos no disponibles: " + ", ".join(failures) if failures else ""
        self._change()
        self._loading = False
        self._tick()

    def _toggle(self) -> None:
        if self._state in ACTIVE:
            self.stopRequested.emit()
        elif self.mode.isEnabled() and not self._jobs.busy and not QApplication.activeModalWidget():
            self.startRequested.emit()

    def _pause(self) -> None:
        if self._state in ACTIVE:
            self.pauseRequested.emit()

    def apply_snapshot(self, snapshot: ApplicationSnapshot) -> None:
        now = monotonic()
        old, self._state = self._state, snapshot.state
        if old == RECORDING and self._state != RECORDING:
            self._total += now - self._start
        if self._state in ACTIVE and old not in ACTIVE:
            self._marks.clear()
            self._total = 0
            self._stopping = False
        if self._state == RECORDING and old != RECORDING:
            self._last = self._signal = self._start = now
            self._peak_until = 0
            self._timer.start()
        elif self._state != RECORDING:
            self._timer.stop()
        for widget in (self.mode, self.interval, self.more):
            widget.setEnabled(not snapshot.has_active_work)
        self.flag.setVisible(self._state in ACTIVE)
        self._tick()

    def _elapsed(self) -> float:
        return self._total + (monotonic() - self._start if self._state == RECORDING else 0)

    def set_level(self, level: float) -> None:
        if self._state == RECORDING:
            self._last = monotonic()
            if level >= 0.01:
                self._signal = self._last
            if level >= 0.995:
                self._peak_until = self._last + 2

    def mark(self) -> None:
        if self._state not in ACTIVE:
            return
        elapsed = self._elapsed()
        name = f"Destacado {len(self._marks) + 1}"
        self._marks.append(
            {
                "name": name,
                "start": max(0.0, elapsed - self._values["before_seconds"]),
                "end": elapsed + self._values["after_seconds"],
                "category": "",
                "note": "",
                "private": False,
            }
        )
        QToolTip.showText(self.cursor().pos(), f"{name} · {elapsed:.1f} s")
        self._tick()

    def clear_highlights(self) -> None:
        self._marks.clear()

    def highlights(self) -> list[dict]:
        end = self._elapsed()
        return [
            dict(item, end=min(item["end"], end)) if self._state not in ACTIVE else dict(item)
            for item in self._marks
            if item["start"] < end or self._state in ACTIVE
        ]

    def _tick(self) -> None:
        now = monotonic()
        if self._dir is not None and now >= self._next_space_check:
            self._next_space_check = now + 30
            try:
                target = self._dir
                while not target.exists() and target != target.parent:
                    target = target.parent
                gb = disk_usage(target).free / (1024**3)
                self._space = ("Poco espacio · " if gb < 1 else "") + f"{gb:.1f} GiB libres"
            except OSError:
                self._space = "Espacio desconocido"
        parts = [self._key_error, self._space]
        if self._state == RECORDING:
            if now - self._last > 5:
                parts.append("Sin muestras. Revisá si hubo una desconexión.")
            elif self._peak_until > now:
                parts.append("Posible saturación. Bajá el volumen.")
            elif now - self._signal >= 10:
                parts.append("Silencio prolongado. Revisá la fuente.")
        if self._state in ACTIVE and self._marks:
            parts.append(f"Destacados: {len(self._marks)}")
        minutes = self._values["stop_minutes"]
        limits = [minutes * 60] if minutes else []
        if self._budget is not None:
            limits.append(self._budget)
        if limits and self._state in ACTIVE:
            left = min(limits) - self._elapsed()
            if left <= 0 and not self._stopping:
                self._stopping = True
                self.stopRequested.emit()
                return
            reason = "Tope estimado" if min(limits) == self._budget else "Temporizador"
            parts.append(f"{reason} · quedan {max(0, int(left))} s")
        elif minutes:
            parts.append(f"Detener a los {minutes} min")
        self._status_text = " · ".join(filter(None, parts))
        self._show_status()

    def _advanced(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Opciones de captura")
        form = QFormLayout(dialog)
        stop = QSpinBox()
        stop.setMinimumHeight(34)
        stop.setRange(0, 1440)
        stop.setSuffix(" min")
        stop.setSpecialValueText("Sin límite")
        stop.setValue(self._values["stop_minutes"])
        form.addRow("Detener y guardar", stop)
        form.addRow(QLabel("Destacados · Elegí o escribí los segundos."))
        windows = {}
        for name, label in (("before_seconds", "Antes"), ("after_seconds", "Después")):
            widget = _seconds(label, (5, 15, 30, 60, 300))
            widget.setEditText(str(self._values[name]))
            windows[name] = widget
            form.addRow(label, widget)
        form.addRow(QLabel("Atajos globales · Usá Ctrl o Alt con una letra o número."))
        edits = {}
        for key, title in KEYS.items():
            edit = QKeySequenceEdit(QKeySequence(self._values["shortcuts"].get(key, "")))
            edit.setMaximumSequenceLength(1)
            edit.setClearButtonEnabled(True)
            if line := edit.findChild(QLineEdit):
                line.setPlaceholderText("Sin atajo")
            edits[key] = edit
            form.addRow(title, edit)
        self._trial_audio: bytes | None = None
        self._record = QPushButton("Grabar prueba de 10 s")
        self._play = QPushButton("Escuchar")
        self._trial_note = QLabel("Audio temporal local. Se descarta al cerrar.")
        self._record.setEnabled(not self._preview and not self._jobs.busy)
        self._play.setEnabled(False)
        self._record.setAutoDefault(False)
        self._play.setAutoDefault(False)
        self._record.clicked.connect(self._record_sample)
        self._play.clicked.connect(self._play_sample)
        form.addRow(self._trial_note)
        form.addRow(self._record, self._play)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Guardar")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Cancelar")
        buttons.rejected.connect(dialog.reject)

        def save() -> None:
            if not all(_valid_seconds(w) for w in windows.values()):
                QMessageBox.warning(dialog, "Duración", "Ingresá entre 1 y 86400 segundos.")
                return
            keys = {
                k: w.keySequence().toString()
                for k, w in edits.items()
                if not w.keySequence().isEmpty()
            }
            try:
                if len({shortcut(v) for v in keys.values()}) != len(keys):
                    raise ValueError
            except ValueError:
                QMessageBox.warning(
                    dialog, "Atajos", "Revisá los atajos. Usá combinaciones distintas."
                )
                return
            self.load(
                {
                    **self.options(),
                    "stop_minutes": stop.value(),
                    "shortcuts": keys,
                    **{name: int(w.currentText()) for name, w in windows.items()},
                }
            )
            self.changed.emit()
            dialog.accept()

        buttons.accepted.connect(save)
        form.addRow(buttons)
        dialog.exec()
        self._trial_audio = None
        self._trial_id = None
        dialog.deleteLater()

    def _record_sample(self) -> None:
        if self._preview or self._jobs.busy:
            return
        self._trial_audio = None
        self._play.setEnabled(False)
        self._record.setEnabled(False)
        self._trial_note.setText("Grabando una prueba local de 10 segundos…")
        mode = self._source.value
        self._trial_id = self._jobs.submit("trial-record", lambda: record_trial(mode))

    def _play_sample(self) -> None:
        audio = self._trial_audio
        if not audio or self._jobs.busy:
            return
        self._play.setEnabled(False)
        self._record.setEnabled(False)
        self._trial_note.setText("Reproduciendo…")
        self._trial_id = self._jobs.submit("trial-play", lambda: play_trial(audio))

    def _trial_done(self, request_id, kind, value, error) -> None:
        if request_id != self._trial_id:
            return
        self._trial_id = None
        if error:
            self._trial_note.setText("No se pudo completar la prueba de audio.")
        else:
            if kind == "trial-record":
                self._trial_audio = value
            self._trial_note.setText("Audio temporal local. Se descarta al cerrar.")
        self._record.setEnabled(True)
        self._play.setEnabled(bool(self._trial_audio))
