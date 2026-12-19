"""Persistent library player and local clip editor."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Any

from here.application import ApplicationState
from here.memory.clips import (
    Source,
    import_audio,
    load_audio,
    public_frames,
    transcribe_audio,
    write_clip,
)
from here.memory.models import CitationTarget
from here.memory.projects import ProjectStore
from here.ui.bridge import BackgroundJobs
from here.ui.contract import ApplicationUiAdapter
from here.ui.identity import icon
from here.ui.playback import PLAYBACK_RATES, PlaybackController, PlaybackDetachPending
from here.ui.theme import ChoiceBox, desktop_theme
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

_provider_lock = Lock()


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"


class Wave(QWidget):
    seek = Signal(float)
    select = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(48)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("Hacé clic para ir a un momento o arrastrá para seleccionar.")
        self.source: Source | None = None
        self.marks: list[dict] = []
        self.position = self.start = self.end = self.anchor = 0.0

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self.source:
            return
        theme = desktop_theme()
        width = self.width()
        scale = width / self.source.duration
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor(theme.canvas))
            p.fillRect(
                int(self.start * scale),
                0,
                int((self.end - self.start) * scale),
                48,
                QColor(theme.soft),
            )
            p.setPen(QColor(theme.accent))
            for index, peak in enumerate(self.source.peaks):
                x = int(index * width / len(self.source.peaks))
                h = max(1, int(min(1, peak) * 20))
                p.drawLine(x, 24 - h, x, 24 + h)
            for mark in self.marks:
                color = QColor(theme.danger if mark.get("private") else theme.ink)
                p.fillRect(
                    int(mark["start"] * scale),
                    0,
                    max(2, int((mark["end"] - mark["start"]) * scale)),
                    4,
                    color,
                )
            p.fillRect(int(self.position * scale), 0, 2, 48, QColor(theme.ink))

    def point(self, event: QMouseEvent) -> float:
        assert self.source
        return float(max(0, min(1, event.position().x() / self.width())) * self.source.duration)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.source:
            self.anchor = self.point(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.source:
            target = self.point(event)
            if target == self.anchor:
                self.seek.emit(target)
            else:
                self.select.emit(min(self.anchor, target), max(self.anchor, target))


class ClipPanel(QWidget):
    imported = Signal(str)
    refreshed = Signal(str)
    highlightsChanged = Signal()
    segment_changed = Signal(str)
    source_released = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: object = None,
        jobs: BackgroundJobs | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.player = PlaybackController(self)
        self.player.source_released.connect(self.source_released)
        self.player.position_changed.connect(self._position)
        self.player.state_changed.connect(self._state)
        self._jobs = jobs if jobs is not None else BackgroundJobs()
        self._requests: dict[int, tuple[int | None, Callable, str | None]] = {}
        self._jobs.finished.connect(self._finish)
        self._generation = 0
        self._stop: float | None = None
        self._cue: CitationTarget | None = None
        self._segment = ""
        self.root: Path
        self.mid: str
        self.store: ProjectStore
        self.wave = Wave()
        self.wave.seek.connect(self._seek)
        self.wave.select.connect(self._select)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 4, 14, 0)
        self.controls = QWidget()
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.wave)
        layout.addWidget(self.controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("role", "note")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.player.error.connect(self.status.setText)

        def row(parent_layout: QVBoxLayout, *items: QWidget) -> None:
            line = QHBoxLayout()
            for item in items:
                line.addWidget(item)
            parent_layout.addLayout(line)

        def button(text: str, action: Callable) -> QPushButton:
            control = QPushButton(text)
            control.clicked.connect(action)
            return control

        self.play = button("", self._play)
        self.play.setProperty("role", "primary")
        self.play.setIconSize(QSize(20, 20))
        self.play.setFixedWidth(56)
        back = button("−", lambda: self._jump(-1))
        forward = button("+", lambda: self._jump(1))
        for control, label in ((back, "Retroceder"), (forward, "Avanzar")):
            control.setAccessibleName(label)
            control.setToolTip(label)
            control.setFixedWidth(36)
        self.jump = ChoiceBox()
        self.jump.addItems(["5 s", "10 s", "15 s"])
        self.jump.setCurrentIndex(1)
        self.jump.setAccessibleName("Duración del salto")
        self.clock = QLabel()
        self.clock.setAlignment(Qt.AlignmentFlag.AlignCenter)
        volume_label = QLabel("Vol.")
        volume_label.setProperty("role", "note")
        volume_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(100)
        self.volume.setAccessibleName("Volumen")
        self.volume.setToolTip("Volumen")
        self.volume.setMaximumWidth(92)
        self.volume.valueChanged.connect(lambda value: self.player.set_volume(value / 100))
        self.speed = ChoiceBox()
        self.speed.setAccessibleName("Velocidad de reproducción")
        self.speed.setToolTip("Velocidad de reproducción")
        for rate in PLAYBACK_RATES:
            self.speed.addItem(f"{rate:g}×", rate)
        self.speed.setCurrentIndex(self.speed.findData(1.0))
        self.speed.currentIndexChanged.connect(
            lambda: self.player.set_rate(self.speed.currentData())
        )
        self._state(self.player.state)
        self.toggle = QPushButton("Recortes")
        self.toggle.setCheckable(True)
        row(
            controls,
            self.play,
            back,
            self.jump,
            forward,
            self.clock,
            volume_label,
            self.volume,
            self.speed,
        )
        self.editor = QWidget()
        self.editor.hide()
        self.toggle.toggled.connect(self.editor.setVisible)
        editor = QVBoxLayout(self.editor)
        editor.setContentsMargins(0, 0, 0, 0)
        self.marks = ChoiceBox()
        self.marks.setMinimumContentsLength(12)
        self.marks.setSizeAdjustPolicy(
            ChoiceBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.marks.setAccessibleName("Destacados")
        self.marks.currentIndexChanged.connect(self._choose)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for field, label in ((self.start, "Desde"), (self.end, "Hasta")):
            field.setDecimals(3)
            field.setSuffix(" s")
            field.setAccessibleName(label)
            field.valueChanged.connect(self._bounds)
        row(
            editor, self.marks, self.start, self.end, button("Escuchar", lambda: self._listen(True))
        )
        self.name, self.category, self.note = QLineEdit(), QLineEdit(), QLineEdit()
        for edit, label in (
            (self.name, "Nombre"),
            (self.category, "Categoría"),
            (self.note, "Nota"),
        ):
            edit.setPlaceholderText(label)
            edit.setAccessibleName(label)
        row(editor, self.name, self.category, self.note)
        self.private = QCheckBox("Privado")
        self.private.setToolTip("Excluir al exportar WAV o transcribir desde este panel.")
        row(
            editor,
            self.private,
            button("Guardar", lambda: self._edit(False)),
            button("Quitar marca", lambda: self._edit(True)),
        )
        self.scope = ChoiceBox()
        self.scope.addItems(["Todo el audio", "Selección", "Destacados"])
        self.scope.setAccessibleName("Audio para exportar o transcribir")
        self.local = QCheckBox("Local")
        self.local.setVisible(
            all(
                Path(os.getenv(key, "")).is_file()
                for key in ("HERE_WHISPER_CLI", "HERE_WHISPER_MODEL")
            )
        )
        row(
            controls,
            self.toggle,
            self.scope,
            self.local,
            button("Exportar WAV", lambda: self._process(True)),
            button("Transcribir ahora", lambda: self._process(False)),
        )
        controls.addWidget(self.editor)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        self.result.setMaximumHeight(128)
        self.result.setAccessibleName("Última transcripción y resumen del recorte")
        controls.addWidget(self.result)
        self.clear()

    def _lease(self) -> ExitStack:
        scope = ExitStack()
        if isinstance(self.controller, ApplicationUiAdapter):
            scope.enter_context(self.controller._root_work(gate_timeout=0))
        return scope

    def _run(
        self,
        task: Callable,
        done: Callable,
        *,
        importing: bool = False,
        revised_meeting: str | None = None,
    ) -> None:
        generation = None if importing else self._generation

        def work() -> Any:
            with self._lease():
                return task()

        request = self._jobs.submit("library-clip", work)
        if request is not None:
            self._requests[request] = generation, done, revised_meeting

    def _finish(self, request: int, kind: str, result: Any, error: object) -> None:
        if request not in self._requests:
            return
        generation, done, revised_meeting = self._requests.pop(request)
        # A committed revision outlives its view. Only repaint the original panel.
        if revised_meeting is not None and error is None and result is not None:
            self.refreshed.emit(revised_meeting)
        if generation is not None and generation != self._generation:
            return
        if result is None:
            self.controls.setEnabled(True)
            if generation is None:
                QMessageBox.warning(
                    self,
                    "Importar audio",
                    "No se pudo importar. Probá con un WAV, FLAC, OGG o MP3 local.",
                )
            else:
                self.status.setText(
                    "No se pudo completar la operación. Revisá el audio y la configuración."
                )
            return
        done(result)

    def import_file(self, root: Path, path: Path, project_id: str = "general") -> None:
        def ingest() -> str:
            store = ProjectStore(root)
            store.project(project_id)
            mid = import_audio(root, path)
            store.update(mid, project_id=project_id, audio_only=True)
            return str(mid)

        self._run(ingest, self.imported.emit, importing=True)

    @property
    def source_settled(self) -> bool:
        return bool(self.player.source_settled)

    def set_application_state(self, state: ApplicationState) -> None:
        self.player.set_application_state(state)

    def clear(self) -> None:
        self._generation += 1
        self._cue = None
        self.wave.source = None
        self.wave.marks = []
        self._stop = None
        self._segment = ""
        self.controls.hide()
        self.toggle.setChecked(False)
        self.result.clear()
        self.status.clear()
        self.hide()
        self.player.stop_and_unload()

    def shutdown(self) -> None:
        try:
            self.clear()
        except PlaybackDetachPending:
            # Exit waits for source_released. Ordinary clears must still refuse deletion.
            pass

    def open_meeting(self, root: Path, meeting_id: str, store: ProjectStore) -> None:
        self.clear()
        self.root, self.mid, self.store = root, meeting_id, store
        self.show()
        self.status.setText("Verificando audio…")
        self._run(lambda: (load_audio(root, meeting_id), store.get(meeting_id)), self._loaded)

    def clear_cue(self) -> None:
        """Untimed text leaves the manual playhead and current selection intact."""
        self._cue = None
        self._state(self.player.state)

    def cue_citation(self, target: CitationTarget, scope: ExitStack) -> None:
        """Retain the resolved WAV's root lease and defer seeking until explicit play."""
        self._stop = None
        self._cue = target
        self.player.load(target, source_scope=scope)
        self._state(self.player.state)
        if self.wave.source:
            self._position(0)

    def _loaded(self, data: tuple[Source, dict]) -> None:
        source, fields = data
        self.wave.source = source
        self.controls.setEnabled(True)
        self.controls.show()
        self.status.clear()
        self.start.setMaximum(source.duration)
        self.end.setMaximum(source.duration)
        self._populate(fields)
        self.scope.setCurrentIndex(0)
        self._position(0)

    def _populate(self, fields: dict) -> None:
        self.wave.marks = fields.get("highlights", [])
        self.marks.clear()
        self.marks.addItem("Nueva marca")
        for mark in self.wave.marks:
            prefix = "Privado · " if mark.get("private") else ""
            self.marks.addItem(prefix + clock(mark["start"]) + " · " + mark.get("name", ""))
        cached = fields.get("clip_result") or {}
        self.result.setPlainText(cached.get("summary", "") + "\n\n" + cached.get("text", ""))
        self.result.setVisible(bool(cached))
        self.wave.update()

    def _choose(self, index: int) -> None:
        source = self.wave.source
        if source is None or index < 0:
            return
        mark = self.wave.marks[index - 1] if index else {}
        self.name.setText(mark.get("name", ""))
        self.note.setText(mark.get("note", ""))
        self.category.setText(mark.get("category", ""))
        self.private.setChecked(bool(mark.get("private")))
        self.start.setValue(mark.get("start", 0))
        self.end.setValue(mark.get("end", source.duration))
        if index:
            self._seek(self.start.value())
            self.scope.setCurrentIndex(1)

    def _bounds(self) -> None:
        self.wave.start, self.wave.end = self.start.value(), self.end.value()
        self.wave.update()

    def _select(self, start: float, end: float) -> None:
        self.toggle.setChecked(True)
        self.marks.setCurrentIndex(0)
        self.start.setValue(start)
        self.end.setValue(end)
        self.scope.setCurrentIndex(1)

    def _edit(self, remove: bool) -> None:
        index = self.marks.currentIndex()
        marks = self.wave.marks.copy()
        if remove:
            if not index:
                return
            marks.pop(index - 1)
        else:
            if self.wave.end <= self.wave.start:
                self.status.setText("Elegí un intervalo con duración positiva.")
                return
            mark = dict(
                start=self.wave.start,
                end=self.wave.end,
                name=self.name.text().strip() or "Destacado",
                note=self.note.text(),
                category=self.category.text(),
                private=self.private.isChecked(),
            )
            if index:
                marks[index - 1] = mark
            else:
                marks.append(mark)
                index = len(marks)
        try:
            self.store.update(self.mid, highlights=marks, clip_result=None)
            self.highlightsChanged.emit()
            self._populate(self.store.get(self.mid))
            self.marks.setCurrentIndex(0 if remove else index)
            self.status.setText(
                "Marcas guardadas. Los tramos privados se excluyen de recortes y envíos de audio."
            )
        except Exception:
            self.status.setText("No se pudo guardar la marca.")

    def _state(self, state: str) -> None:
        label = "Pausar" if state == "playing" else "Reproducir"
        if self._cue and self._cue.start_ms is not None:
            label = f"Reproducir desde {clock(self._cue.start_ms / 1000)}"
        self.play.setAccessibleName(label)
        self.play.setToolTip(label)
        self.play.setIcon(icon("pause" if state == "playing" else "play", "white"))
        self.play.setEnabled(state not in ("loading", "blocked"))
        self.volume.setEnabled(state != "blocked")
        self.speed.setEnabled(state != "blocked")

    def _play(self) -> None:
        if self.player.state == "playing":
            self.player.pause()
        else:
            self._listen(False)

    def _listen(self, selection: bool = True) -> None:
        source = self.wave.source
        if not source or self.player.disabled_reason:
            return
        if selection and self.wave.end <= self.wave.start:
            return
        self._cue = None
        self._stop = self.wave.end if selection else None
        position = self.wave.start if selection else self.wave.position
        if position >= source.duration:
            position = 0
        if self.player.meeting_id != self.mid:
            try:
                with self._lease() as scope:
                    target = CitationTarget(
                        self.mid,
                        source.meeting.active_revision_id or "",
                        "",
                        audio_path=source.path,
                    )
                    self.player.load(target, require_segment_timing=False, source_scope=scope)
            except Exception:
                self.status.setText("No se pudo abrir el audio.")
                return
            if self.player.state == "loading":
                self._pending = position
                self.player.state_changed.connect(self._ready)
                return
        self.player.seek_ms(round(position * 1000))
        self.player.play()

    def _ready(self, state: str) -> None:
        if state == "loading":
            return
        self.player.state_changed.disconnect(self._ready)
        if state == "ready":
            self.player.seek_ms(round(self._pending * 1000))
            self.player.play()

    def _jump(self, direction: int) -> None:
        self._seek(self.wave.position + direction * (5, 10, 15)[self.jump.currentIndex()])

    def _seek(self, seconds: float) -> None:
        if self.wave.source and not self.player.disabled_reason:
            self.clear_cue()
            self._stop = None
            ms = round(1000 * max(0, min(seconds, self.wave.source.duration)))
            self.player.seek_ms(ms)
            self._position(ms)

    def _position(self, ms: int) -> None:
        source = self.wave.source
        if not source:
            return
        if self._cue is not None:
            cue = self._cue
            if (
                source.path != cue.audio_path
                or source.meeting.active_revision_id != cue.revision_id
                or cue.start_ms is None
                or cue.start_ms >= source.duration * 1000
            ):
                self.clear()
                self.status.setText("Volvé a abrir la reunión para verificar el audio de la cita.")
                self.show()
                return
            ms = cue.start_ms
        self.wave.position = ms / 1000
        if self._stop is not None and self.wave.position >= self._stop:
            self._stop = None
            self.player.pause()
        self.clock.setText(f"{clock(self.wave.position)} / {clock(source.duration)}")
        self.wave.update()
        segment = (
            self._cue.segment_id
            if self._cue
            else next(
                (
                    s.id
                    for s in source.segments
                    if s.start_ms is not None
                    and s.end_ms is not None
                    and s.start_ms <= ms < s.end_ms
                ),
                "",
            )
        )
        if segment != self._segment:
            self._segment = segment
            self.segment_changed.emit(segment)

    def _process(self, export: bool) -> None:
        source, root, mid, store = self.wave.source, self.root, self.mid, self.store
        if not source:
            return
        if self.private.isChecked():
            self.status.setText("Guardá la marca privada y elegí Nueva marca para continuar.")
            return
        marks = self.wave.marks.copy()
        public: list[tuple[float, float]] = []
        private: list[tuple[float, float]] = []
        for mark in marks:
            (private if mark.get("private") else public).append((mark["start"], mark["end"]))
        ranges: list[list[tuple[float, float]]] = [
            [(0.0, source.duration + 1)],
            [(self.wave.start, self.wave.end)],
            public,
        ]
        requested = ranges[self.scope.currentIndex()]
        try:
            spans = public_frames(source.rate, source.frames, requested, private)
        except ValueError:
            self.status.setText("El intervalo no contiene audio público.")
            return
        seconds = sum(end - start for start, end in spans) / source.rate
        local = self.local.isChecked()
        destination = ""
        if export:
            destination, _ = QFileDialog.getSaveFileName(
                self,
                "Guardar en un archivo nuevo",
                "recorte.wav",
                "Audio WAV (*.wav)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            if not destination:
                return
            if Path(destination).exists() or Path(destination).resolve().is_relative_to(
                root.resolve()
            ):
                self.status.setText("Elegí un archivo nuevo fuera de la biblioteca.")
                return
        elif not local:
            try:
                project = store.get(mid)["project_id"]
                rate, used, limit = store.budget(project)
            except Exception:
                self.status.setText("No se pudo comprobar el límite del proyecto.")
                return
            cost = seconds * rate / 60
            if limit and used + cost > limit:
                self.status.setText("La transcripción superaría el límite del proyecto.")
                return
            if (
                QMessageBox.question(
                    self,
                    "Transcribir con OpenAI",
                    f"¿Enviar {seconds:.2f} s de audio a OpenAI? Se excluyen los tramos privados "
                    f"guardados. Costo estimado USD {cost:.4f}.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        self.controls.setEnabled(False)
        self.status.setText("Exportando…" if export else "Transcribiendo…")
        full = spans == [(0, source.frames)]

        def work() -> dict:
            from here.memory.project_memory import summarize

            current = load_audio(root, mid)
            fields = store.get(mid)
            if fields.get("highlights", []) != marks or current.meeting != source.meeting:
                raise ValueError("Stale selection")
            if export:
                write_clip(current.path, Path(destination), spans)
                return {}
            if local:
                text = transcribe_audio(root, current, spans, True)
            elif _provider_lock.acquire(blocking=False):
                try:
                    if fields["project_id"] != project or store.budget(project) != (
                        rate,
                        used,
                        limit,
                    ):
                        raise ValueError("Project budget changed")
                    text = transcribe_audio(root, current, spans, False)
                    store.charge(mid, seconds)
                finally:
                    _provider_lock.release()
            else:
                raise ValueError("Another transcription in progress")
            if full:
                store.update(mid, audio_only=False)
            elif store.get(mid).get("highlights", []) == marks:
                result = dict(
                    text=text,
                    summary=summarize(text),
                    ranges=[[a / source.rate, b / source.rate] for a, b in spans],
                )
                store.update(mid, clip_result=result)
            return dict(store.get(mid))

        def finish(fields: dict) -> None:
            self.controls.setEnabled(True)
            if export:
                self.status.setText("Recorte WAV guardado.")
            elif full:
                self.status.setText("Transcripción guardada.")
            else:
                self._populate(fields)
                self.status.setText("Transcripción y resumen del recorte.")

        self._run(work, finish, revised_meeting=mid if full and not export else None)
