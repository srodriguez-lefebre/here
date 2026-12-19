"""Qt presentation of grounded questions and extraction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from queue import Empty, SimpleQueue
from threading import Event
from typing import TYPE_CHECKING, Protocol, cast

from here.config.preferences import SettingsUnreadable
from here.config.settings import get_settings
from here.intelligence.models import (
    Claim,
    Coverage,
    Extraction,
    ExtractionRequest,
    Mode,
    ProviderUnavailable,
    QuestionRequest,
    VerificationFailed,
)
from here.intelligence.store import ProductResult
from here.memory.models import Citation, CitationTarget
from here.memory.service import InvalidInput
from here.ui.bridge import BackgroundJobs
from here.ui.preferences import VisualPreferences
from here.ui.theme import ChoiceBox
from pydantic import ValidationError
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayoutItem,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from here.intelligence.store import ProductPresentation

_Request = QuestionRequest | ExtractionRequest
_Progress = Callable[[Coverage], None]
_KIND_LABELS = {
    "evidence": "Evidencia",
    "fact": "Hecho",
    "synthesis": "Síntesis",
    "uncertainty": "Incertidumbre",
    "task": "Tarea",
    "decision": "Decisión",
    "blocker": "Bloqueo",
}


class _Controller(Protocol):
    def ask(
        self, request: QuestionRequest, cancellation: Event, *, progress: _Progress
    ) -> ProductResult: ...

    def extract(
        self, request: ExtractionRequest, cancellation: Event, *, progress: _Progress
    ) -> ProductResult: ...

    def resolve_citation(self, citation: Citation) -> CitationTarget: ...


@dataclass
class _Presentation:
    result: ProductResult
    targets: dict[Citation, CitationTarget]


@dataclass
class _Pending:
    request: _Request | None
    cancellation: Event
    progress: SimpleQueue[Coverage]
    refresh_before_render: bool = False


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _coverage_text(coverage: Coverage) -> str:
    text = f"Se consultaron {coverage.segments} fragmentos de {coverage.meetings} reuniones"
    if coverage.truncated:
        text += " · Cobertura truncada"
    if coverage.degraded:
        text += " · Búsqueda degradada"
    return text


def _citation_text(target: CitationTarget) -> str:
    parts = [target.title or "Reunión sin título"]
    if target.started_at is not None:
        started = datetime.fromisoformat(target.started_at).astimezone()
        parts.append(started.strftime("%d/%m/%Y %H:%M"))
    if target.start_ms is None:
        parts.append("Sin marca de tiempo")
    else:
        seconds = target.start_ms // 1000
        parts.append(f"{seconds // 60:02d}:{seconds % 60:02d}")
    return " · ".join(parts)


def _request_mentions(request: _Request, meeting_id: str) -> bool:
    if isinstance(request, ExtractionRequest):
        return request.meeting_id == meeting_id
    return request.whole_library or meeting_id in request.meeting_ids


def _prepare_presentation(
    controller: _Controller, result: ProductResult, cancellation: Event
) -> _Presentation | ProductPresentation | None:
    present: Callable[[ProductResult], ProductPresentation | None] | None = getattr(
        controller, "present_intelligence", None
    )
    if callable(present):
        return present(result)
    targets: dict[Citation, CitationTarget] = {}
    if result.answer.status == "ok":
        items: tuple[Claim | Extraction, ...] = (*result.answer.claims, *result.answer.extractions)
        for item in items:
            for citation in item.citations:
                if cancellation.is_set():
                    return _Presentation(result, {})
                if citation not in targets:
                    targets[citation] = controller.resolve_citation(citation)
    return _Presentation(result, targets)


def _initial_mode(preferences: VisualPreferences) -> Mode:
    # Only production composition opts into the effective application defaults.
    if not preferences._production:
        return "local"
    try:
        return get_settings().INTELLIGENCE_MODE
    except (SettingsUnreadable, ValidationError, OSError, UnicodeError):
        # Settings may have changed on disk after the desktop was created.
        return "local"


class _GroundedView(QWidget):
    def __init__(
        self,
        controller: _Controller,
        jobs: BackgroundJobs,
        open_citation: Callable[[Citation], None],
        *,
        action: str,
        preferences: VisualPreferences,
        cancellation_factory: Callable[[], Event] = Event,
        parent: QWidget | None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._jobs = jobs
        self._open_citation = open_citation
        self._preferences = preferences
        self._cancellation_factory = cancellation_factory
        self._confirmation: _Request | None = None
        self._request_id: int | None = None
        self._pending: _Pending | None = None
        self._presented: _Request | None = None
        self._answer_id: str | None = None
        self._sources: frozenset[str] = frozenset()
        self._regenerate: _Request | None = None
        self._view_generation = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 22)
        layout.setSpacing(12)
        title = _label(
            "Preguntar a tus reuniones" if action == "Preguntar" else "Extraer información"
        )
        title.setProperty("role", "title")
        layout.addWidget(title)
        self._form = QVBoxLayout()
        self._form.setSpacing(9)
        layout.addLayout(self._form)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self._mode = ChoiceBox()
        self._mode.addItems(("Local", "Proveedor"))
        if _initial_mode(preferences) == "provider":
            self._mode.setCurrentIndex(1)
        self._mode.setAccessibleName("Modo")
        actions.addWidget(_label("Modo"))
        actions.addWidget(self._mode)
        self._submit = QPushButton(action)
        self._submit.setProperty("role", "primary")
        self._submit.clicked.connect(self._submit_form)
        actions.addWidget(self._submit)
        self._cancel = QPushButton("Cancelar")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self._cancel_request)
        actions.addWidget(self._cancel)
        actions.addStretch()

        self._status = _label()
        layout.addWidget(self._status)
        self._use_local = QPushButton("Cambiar a modo local")
        self._use_local.clicked.connect(self._switch_to_local)
        layout.addWidget(self._use_local)
        self._use_local.hide()
        self._regenerate_button = QPushButton("Regenerar")
        self._regenerate_button.clicked.connect(self._regenerate_result)
        layout.addWidget(self._regenerate_button)
        self._regenerate_button.hide()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        cards = QWidget()
        cards.setObjectName("answers")
        self._cards = QVBoxLayout(cards)
        self._cards.setContentsMargins(0, 0, 0, 0)
        self._cards.setSpacing(12)
        self._cards.addStretch()
        scroll.setWidget(cards)
        layout.addWidget(scroll, 1)

        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(50)
        self._progress_timer.timeout.connect(self._update_progress)
        self._jobs.finished.connect(self._finished)

    @property
    def _selected_mode(self) -> Mode:
        return "provider" if self._mode.currentIndex() == 1 else "local"

    def _make_request(self) -> _Request:
        raise NotImplementedError

    def _set_busy(self, busy: bool) -> None:
        self._submit.setEnabled(not busy)
        self._mode.setEnabled(not busy)
        self._cancel.setEnabled(busy)
        if busy:
            self._progress_timer.start()
        else:
            self._progress_timer.stop()

    @Slot()
    def _submit_form(self) -> None:
        try:
            request = self._make_request()
        except InvalidInput:
            self._status.setText("Completá la consulta y elegí un alcance.")
            return
        self._run(request)

    def _confirm_provider(self, request: _Request) -> bool:
        generation = self._view_generation
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Modo proveedor")
        dialog.setText("Se enviará la consulta y se compartirán fragmentos con el proveedor.")
        dialog.addButton("Continuar", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
        self._confirmation = request
        try:
            dialog.exec()
        finally:
            self._confirmation = None
        clicked = dialog.clickedButton()
        accepted = (
            clicked is not None and dialog.buttonRole(clicked) == QMessageBox.ButtonRole.AcceptRole
        )
        dialog.deleteLater()
        if accepted and generation == self._view_generation:
            self._preferences.accept_provider_notice()
            return True
        return False

    def _run(self, request: _Request) -> None:
        if self._pending is not None or self._confirmation is not None:
            return
        if (
            request.mode == "provider"
            and not self._preferences.provider_notice_accepted
            and not self._confirm_provider(request)
        ):
            return

        controller = self._controller

        def execute(pending: _Pending) -> ProductResult:
            if isinstance(request, QuestionRequest):
                return controller.ask(request, pending.cancellation, progress=pending.progress.put)
            return controller.extract(request, pending.cancellation, progress=pending.progress.put)

        self._start(request, execute)

    def show_result(self, result: ProductResult) -> None:
        """Display an already guarded history result without running its request."""
        if result.request is not None:
            self._start(result.request, lambda _: result)

    def catalog_changed(self) -> None:
        self.refresh_result()

    def refresh_result(self) -> None:
        """Revalidate the displayed saved answer after a library change."""
        if self._pending is not None:
            self._pending.refresh_before_render = True
        elif self._answer_id is not None:
            self._load_answer(self._answer_id)

    def _load_answer(self, answer_id: str) -> None:
        load = getattr(self._controller, "get_answer", None)
        if callable(load):
            self._start(None, lambda _: load(answer_id))

    def _start(
        self,
        request: _Request | None,
        execute: Callable[[_Pending], ProductResult | None],
    ) -> None:
        self.invalidate()
        self._status.setText("Consultando evidencia…")
        pending = _Pending(request, self._cancellation_factory(), SimpleQueue())
        self._submit_pending(pending, execute)

    def _submit_pending(
        self, pending: _Pending, execute: Callable[[_Pending], ProductResult | None]
    ) -> None:
        controller = self._controller

        def work() -> _Presentation | ProductPresentation | None:
            result = execute(pending)
            if result is None or pending.cancellation.is_set():
                return None
            return _prepare_presentation(controller, result, pending.cancellation)

        request_id = self._jobs.submit("intelligence", work)
        if request_id is None:
            self._request_id = None
            self._pending = None
            self._set_busy(False)
            self._status.setText("La consulta no se pudo iniciar.")
            return
        self._request_id = request_id
        self._pending = pending
        self._set_busy(True)

    @Slot()
    def _update_progress(self) -> None:
        pending = self._pending
        if pending is None or pending.cancellation.is_set():
            return
        latest = None
        while True:
            try:
                latest = pending.progress.get_nowait()
            except Empty:
                break
        if latest is not None:
            self._status.setText(_coverage_text(latest))

    @Slot()
    def _cancel_request(self) -> None:
        if self._pending is None:
            return
        cancellation = self._pending.cancellation
        cancel = getattr(self._controller, "cancel_request", None)
        if cancel is None:
            cancellation.set()
        elif cancel(cancellation) is False:
            return
        self._cancel.setEnabled(False)
        self._status.setText("Cancelando consulta…")

    @Slot(int, str, object, object)
    def _finished(
        self,
        request_id: int,
        _kind: str,
        presentation: _Presentation | ProductPresentation | None,
        error: Exception | None,
    ) -> None:
        pending = self._pending
        if request_id != self._request_id or pending is None:
            return
        if (
            error is None
            and presentation is not None
            and not pending.cancellation.is_set()
            and pending.refresh_before_render
            and self._refresh_pending_result(pending, presentation.result)
        ):
            return
        self._request_id = None
        self._pending = None
        self._set_busy(False)
        if pending.cancellation.is_set():
            self._status.setText("Consulta cancelada.")
        elif error is not None:
            self._show_error(error)
        elif presentation is None:
            self._status.setText("La respuesta guardada ya no está disponible.")
        else:
            self._render(presentation, pending.request)

    def _refresh_pending_result(self, pending: _Pending, result: ProductResult) -> bool:
        answer_id = result.answer_id
        load: Callable[[str], ProductResult | None] | None = getattr(
            self._controller, "get_answer", None
        )
        if result.answer.status != "ok" or answer_id is None or not callable(load):
            return False

        def reload(_: _Pending) -> ProductResult | None:
            refreshed = load(answer_id)
            if refreshed is not None and result.cached and not refreshed.historical:
                return replace(refreshed, cached=True)
            return refreshed

        pending.refresh_before_render = False
        self._submit_pending(pending, reload)
        return True

    def _show_error(self, error: Exception) -> None:
        if isinstance(error, (ProviderUnavailable, VerificationFailed)):
            self._status.setText(
                "Proveedor no disponible."
                if isinstance(error, ProviderUnavailable)
                else "No se pudo verificar la respuesta del proveedor."
            )
            self._use_local.show()
        else:
            self._status.setText("No se pudo completar la consulta con la evidencia disponible.")

    @Slot()
    def _switch_to_local(self) -> None:
        self._mode.setCurrentIndex(0)
        self._use_local.hide()

    @Slot()
    def _regenerate_result(self) -> None:
        if self._regenerate is not None:
            self._run(self._regenerate)

    def _render(
        self, presentation: _Presentation | ProductPresentation, request: _Request | None
    ) -> None:
        result = presentation.result
        answer = result.answer
        if answer.status == "cancelled":
            self._status.setText("Consulta cancelada.")
            return
        if answer.status == "insufficient_evidence":
            self._status.setText("Evidencia insuficiente. " + _coverage_text(answer.coverage))
            return

        self._answer_id = result.answer_id
        self._presented = getattr(result, "request", None) or request
        self._sources = frozenset(getattr(result, "source_meeting_ids", ())) | frozenset(
            citation.meeting_id for citation in presentation.targets
        )
        text = _coverage_text(answer.coverage)
        if result.cached:
            text += " · Resultado reutilizado"
        if result.historical:
            text += " · Histórico"
            self._regenerate = self._presented
            if self._regenerate is not None:
                mode = "proveedor" if self._regenerate.mode == "provider" else "local"
                self._regenerate_button.setText(f"Regenerar en modo {mode}")
                self._regenerate_button.show()
        self._status.setText(text)

        original_question = getattr(result, "original_question", None)
        if original_question is not None:
            question_label = _label(original_question)
            self._cards.insertWidget(self._cards.count() - 1, question_label)
            question_label.show()

        items: tuple[Claim | Extraction, ...] = (*answer.claims, *answer.extractions)
        for item in items:
            title = _KIND_LABELS[item.kind]
            if isinstance(item, Extraction) and answer.mode == "local":
                title += " · Candidato detectado"
            card = QFrame()
            card.setProperty("role", "panel")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(16, 14, 16, 14)
            heading = _label(title)
            heading.setProperty("role", "heading")
            layout.addWidget(heading)
            layout.addWidget(_label(item.text))
            if isinstance(item, Claim) and item.uncertainty and item.kind != "uncertainty":
                layout.addWidget(_label("Con incertidumbre"))
            if isinstance(item, Extraction):
                if item.owner_text is not None:
                    layout.addWidget(_label(f"Responsable: {item.owner_text}"))
                if item.due_text is not None:
                    layout.addWidget(_label(f"Plazo: {item.due_text}"))
            for citation in item.citations:
                target = presentation.targets[citation]
                button = QPushButton(_citation_text(target).replace("&", "&&"))
                button.clicked.connect(lambda checked=False, ref=citation: self._open_citation(ref))
                layout.addWidget(button)
            self._cards.insertWidget(self._cards.count() - 1, card)
            card.show()

    def invalidate(self) -> None:
        """Clear results and invalidate callbacks for the previous presentation."""
        self._view_generation += 1
        self._cancel_request()
        self._request_id = None
        self._pending = None
        self._presented = None
        self._answer_id = None
        self._sources = frozenset()
        self._regenerate = None
        self._set_busy(False)
        self._regenerate_button.hide()
        self._use_local.hide()
        self._status.clear()
        while self._cards.count() > 1:
            entry = cast(QLayoutItem, self._cards.takeAt(0))
            card = cast(QWidget, entry.widget())
            card.hide()
            card.setParent(None)
            card.deleteLater()

    def pause_for_delete(self, meeting_id: str) -> None:
        if (
            (self._confirmation is not None and _request_mentions(self._confirmation, meeting_id))
            or (
                self._pending is not None
                and (
                    self._pending.request is None
                    or _request_mentions(self._pending.request, meeting_id)
                )
            )
            or (self._presented is not None and _request_mentions(self._presented, meeting_id))
            or meeting_id in self._sources
        ):
            self.invalidate()
            self._status.setText("La evidencia de la consulta cambió.")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.invalidate()
        super().closeEvent(event)


class IntelligenceView(_GroundedView):
    """Ask a question over selected meetings or an explicit library scope."""

    def __init__(
        self,
        controller: _Controller,
        jobs: BackgroundJobs,
        open_citation: Callable[[Citation], None],
        *,
        meeting_ids: tuple[str, ...] = (),
        preferences: VisualPreferences,
        cancellation_factory: Callable[[], Event] = Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            controller,
            jobs,
            open_citation,
            action="Preguntar",
            preferences=preferences,
            cancellation_factory=cancellation_factory,
            parent=parent,
        )
        self._meeting_ids = meeting_ids
        self._selection = _label()
        scope = QHBoxLayout()
        scope.addWidget(self._selection, 1)
        self._form.addLayout(scope)
        self._whole_library = QCheckBox("Toda la biblioteca")
        self._whole_library.toggled.connect(self._scope_changed)
        scope.addWidget(self._whole_library)
        self._question = QLineEdit()
        self._question.setAccessibleName("Pregunta")
        self._question.setPlaceholderText("Escribí una pregunta")
        self._question.returnPressed.connect(self._submit.click)
        self._question.textChanged.connect(self.invalidate)
        self._form.addWidget(self._question)
        self._describe_selection()

        self._history_id: int | None = None
        self._history_choices: QComboBox | None = None
        self._history_status: QLabel | None = None
        if callable(getattr(controller, "history", None)) and callable(
            getattr(controller, "get_answer", None)
        ):
            self._add_history()

    def catalog_changed(self) -> None:
        self._clear_history()
        super().catalog_changed()

    def _add_history(self) -> None:
        row = QHBoxLayout()
        refresh = QPushButton("Actualizar historial")
        refresh.clicked.connect(self._refresh_history)
        row.addWidget(refresh)
        self._history_choices = ChoiceBox()
        self._history_choices.setAccessibleName("Respuestas históricas")
        self._history_choices.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._history_choices.activated.connect(self._select_history)
        row.addWidget(self._history_choices, 1)
        self._form.addLayout(row)
        self._history_status = _label()
        self._form.addWidget(self._history_status)
        self._clear_history()
        self._jobs.finished.connect(self._history_finished)

    def _clear_history(self) -> None:
        self._history_id = None
        if self._history_choices is not None and self._history_status is not None:
            self._history_choices.hidePopup()
            self._history_choices.clear()
            self._history_choices.setEnabled(False)
            self._history_status.clear()

    @Slot()
    def _refresh_history(self) -> None:
        history = getattr(self._controller, "history", None)
        if not callable(history) or self._history_status is None:
            return
        self._clear_history()
        self.refresh_result()
        self._history_status.setText("Cargando historial…")
        self._history_id = self._jobs.submit("intelligence-history", history)
        if self._history_id is None:
            self._history_status.setText("No se pudo cargar el historial.")

    @Slot(int, str, object, object)
    def _history_finished(
        self,
        request_id: int,
        _kind: str,
        results: tuple[ProductResult, ...],
        error: Exception | None,
    ) -> None:
        choices = self._history_choices
        status = self._history_status
        if request_id != self._history_id or choices is None or status is None:
            return
        self._history_id = None
        if error is not None:
            status.setText("No se pudo cargar el historial.")
            return
        choices.addItem("Elegí una respuesta histórica")
        for result in results:
            if result.answer_id is not None:
                label = getattr(result, "original_question", None)
                if label is None:
                    request = result.request
                    label = (
                        request.question if isinstance(request, QuestionRequest) else "Extracción"
                    )
                choices.addItem(label, result.answer_id)
        choices.setEnabled(choices.count() > 1)
        status.setText("" if choices.isEnabled() else "No hay respuestas históricas.")

    @Slot(int)
    def _select_history(self, index: int) -> None:
        if self._history_choices is not None:
            answer_id = self._history_choices.itemData(index)
            if isinstance(answer_id, str):
                self._load_answer(answer_id)

    def set_meetings(self, meeting_ids: tuple[str, ...]) -> None:
        changed = meeting_ids != self._meeting_ids
        self._meeting_ids = meeting_ids
        if self._whole_library.isChecked():
            self._whole_library.setChecked(False)
        elif changed:
            self._scope_changed()

    @Slot()
    def _scope_changed(self) -> None:
        self.invalidate()
        self._describe_selection()

    def _describe_selection(self) -> None:
        self._selection.setText(f"Reuniones seleccionadas: {len(self._meeting_ids)}")

    def _make_request(self) -> QuestionRequest:
        question = self._question.text().strip()
        if not question:
            raise InvalidInput("Question must not be empty")
        whole_library = self._whole_library.isChecked()
        return QuestionRequest(
            question,
            () if whole_library else self._meeting_ids,
            whole_library=whole_library,
            mode=self._selected_mode,
        )

    def pause_for_delete(self, meeting_id: str) -> None:
        self._clear_history()
        super().pause_for_delete(meeting_id)
        self._meeting_ids = tuple(item for item in self._meeting_ids if item != meeting_id)
        self._describe_selection()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._clear_history()
        super().closeEvent(event)


class ExtractionView(_GroundedView):
    """Extract tasks, decisions and blockers from a single meeting."""

    def __init__(
        self,
        controller: _Controller,
        jobs: BackgroundJobs,
        open_citation: Callable[[Citation], None],
        *,
        meeting_id: str,
        preferences: VisualPreferences,
        cancellation_factory: Callable[[], Event] = Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            controller,
            jobs,
            open_citation,
            action="Extraer",
            preferences=preferences,
            cancellation_factory=cancellation_factory,
            parent=parent,
        )
        self._request: ExtractionRequest | None = ExtractionRequest(meeting_id)
        self._form.addWidget(_label("Decisiones, tareas y bloqueos de esta reunión"))

    def _make_request(self) -> ExtractionRequest:
        if self._request is None:
            raise InvalidInput("Meeting is no longer available")
        return replace(self._request, mode=self._selected_mode)

    def pause_for_delete(self, meeting_id: str) -> None:
        super().pause_for_delete(meeting_id)
        if self._request is not None and self._request.meeting_id == meeting_id:
            self._request = None
            self._submit.setEnabled(False)
            self._status.setText("La reunión ya no está disponible.")
