"""M4 B UI contract tests over the real Qt view and job scheduler."""

from __future__ import annotations

import importlib
import re
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
from here.application import HereApplicationController
from here.intelligence.models import (
    Answer,
    Claim,
    Coverage,
    Extraction,
    ProviderUnavailable,
)
from here.intelligence.store import ProductCancellation, ProductIntelligence, ProductResult
from here.memory.models import Citation, CitationTarget
from here.memory.service import MemoryService
from here.ui.app import HereDesktop
from here.ui.bridge import BackgroundJobs, _DeleteAcknowledgement
from here.ui.contract import ApplicationUiAdapter
from here.ui.preferences import VisualPreferences
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTableWidget,
    QTextEdit,
)

_CITATION = Citation(MEETING_ID, "synthetic-revision", "synthetic-segment")
_ORIGINAL = "Síntesis sintética de aceptación."
_STALE = "CANARIO de una respuesta que ya no se puede mostrar."
_COVERAGE = Coverage(segments=1, meetings=1)


def _feature(name):
    module_name = "here.ui.intelligence"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        pytest.fail(f"M4 UI missing: {module_name}.{name}")
    assert hasattr(module, name), f"M4 UI missing: {module_name}.{name}"
    return getattr(module, name)


def _answer(text=_ORIGINAL, *, mode="local", historical=False):
    answer = Answer(
        mode=mode,
        coverage=_COVERAGE,
        claims=(Claim(kind="synthesis", text=text, citations=(_CITATION,)),),
    )
    return SimpleNamespace(answer=answer, cached=False, historical=historical, answer_id="ans")


class _Adapter:
    def __init__(self):
        self.asked = []
        self.extracted = []
        self.ask_handler = lambda request, cancellation: _answer(mode=request.mode)
        self.target = CitationTarget(
            _CITATION.meeting_id,
            _CITATION.revision_id,
            _CITATION.segment_id,
            title="Planificación de Ágata",
            started_at="2026-01-01T12:00:00+00:00",
            start_ms=0,
            end_ms=950,
            timing_source="provider",
        )

    def ask(self, request, cancellation, *, progress=None):
        self.asked.append((request, get_ident()))
        if progress is not None:
            progress(_COVERAGE)
        return self.ask_handler(request, cancellation)

    def extract(self, request, cancellation, *, progress=None):
        self.extracted.append((request, get_ident()))
        if progress is not None:
            progress(_COVERAGE)
        answer = Answer(
            mode=request.mode,
            coverage=_COVERAGE,
            extractions=(Extraction("task", "Confirmar montaje.", (_CITATION,)),),
        )
        return SimpleNamespace(answer=answer, cached=False, historical=False, answer_id="extract")

    def resolve_citation(self, citation):
        assert citation == _CITATION
        return self.target

    def cancel_request(self, cancellation):
        cancellation.set()


@pytest.fixture
def ui_intelligence(qtbot, tmp_path):
    adapter = _Adapter()
    jobs = BackgroundJobs()
    opened = []
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preferences = VisualPreferences(settings)
    views = []

    def create(*, meeting_ids=(MEETING_ID,), extract=False):
        if extract:
            view = _feature("ExtractionView")(
                adapter, jobs, opened.append, meeting_id=MEETING_ID, preferences=preferences
            )
        else:
            view = _feature("IntelligenceView")(
                adapter, jobs, opened.append, meeting_ids=meeting_ids, preferences=preferences
            )
        views.append(view)
        qtbot.addWidget(view)
        view.show()
        return view

    yield create, adapter, jobs, opened
    for view in views:
        view.close()
    qtbot.waitUntil(lambda: not jobs.busy, timeout=4000)
    jobs.close()


def _text(view):
    return "\n".join(
        widget.toPlainText() if hasattr(widget, "toPlainText") else widget.text()
        for widget_type in (QLabel, QAbstractButton, QPlainTextEdit, QTextEdit)
        for widget in view.findChildren(widget_type)
        if widget.isVisibleTo(view)
    )


def _button(view, pattern):
    for button in view.findChildren(QAbstractButton):
        if button.isVisibleTo(view) and re.search(pattern, button.text(), re.I):
            return button
    raise AssertionError(f"No visible button matches {pattern!r}. Visible text: {_text(view)}")


def _set_question(view, value="¿Qué acordamos?"):
    for widget_type in (QLineEdit, QPlainTextEdit, QTextEdit):
        for widget in view.findChildren(widget_type):
            if widget.isVisibleTo(view) and not widget.isReadOnly():
                if isinstance(widget, QLineEdit):
                    widget.setText(value)
                else:
                    widget.setPlainText(value)
                return
    raise AssertionError("No visible question input")


def _mode(view):
    for combo in view.findChildren(QComboBox):
        if any(re.search(r"local", combo.itemText(index), re.I) for index in range(combo.count())):
            return combo
    raise AssertionError("No mode selector offering local mode")


def _select_mode(view, pattern):
    combo = _mode(view)
    for index in range(combo.count()):
        if re.search(pattern, combo.itemText(index), re.I):
            combo.setCurrentIndex(index)
            return
    raise AssertionError(f"Mode selector does not offer {pattern!r}")


def _ask(qtbot, view, question="¿Qué acordamos?"):
    _set_question(view, question)
    qtbot.mouseClick(_button(view, r"^\s*preguntar\b"), Qt.MouseButton.LeftButton)


@pytest.fixture
def provider_dialogs():
    seen = []
    timer = QTimer()

    def accept():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            seen.append(dialog.text())
            continue_button = next(
                (
                    button
                    for button in dialog.buttons()
                    if dialog.buttonRole(button)
                    in (QMessageBox.ButtonRole.AcceptRole, QMessageBox.ButtonRole.YesRole)
                ),
                None,
            )
            if continue_button is None:
                dialog.accept()
            else:
                continue_button.click()

    timer.timeout.connect(accept)
    timer.start(10)
    yield seen
    timer.stop()


def test_ask_requires_explicit_scope_and_starts_in_local_mode(ui_intelligence, qtbot):
    create, adapter, jobs, _ = ui_intelligence
    view = create(meeting_ids=())
    assert "local" in _mode(view).currentText().casefold()
    scope = _button(view, r"toda la biblioteca")
    assert scope.isCheckable() and not scope.isChecked()
    _ask(qtbot, view)
    assert not jobs.busy
    assert adapter.asked == []

    qt_thread = get_ident()
    qtbot.mouseClick(scope, Qt.MouseButton.LeftButton)
    _ask(qtbot, view)
    qtbot.waitUntil(lambda: _ORIGINAL in _text(view))
    ((request, worker_thread),) = adapter.asked
    assert request.whole_library and request.meeting_ids == ()
    assert request.mode == "local" and worker_thread != qt_thread


@pytest.mark.parametrize("measured", [True, False], ids=["measured-zero", "absent"])
def test_synthesis_citation_keeps_passive_identity_and_real_timing(
    ui_intelligence, qtbot, measured
):
    create, adapter, _, opened = ui_intelligence
    if not measured:
        adapter.target = replace(adapter.target, start_ms=None, end_ms=None, timing_source="absent")
    view = create()
    _ask(qtbot, view)
    qtbot.waitUntil(lambda: _ORIGINAL in _text(view))
    qtbot.waitUntil(lambda: "Planificación de Ágata" in _text(view))
    qtbot.waitUntil(
        lambda: bool(
            re.search(r"0+:00\b" if measured else r"Sin marca de tiempo", _text(view), re.I)
        )
    )
    assert "síntesis" in _text(view).casefold()
    assert "fragmento" in _text(view).casefold()
    assert opened == []
    qtbot.mouseClick(_button(view, r"Planificación de Ágata"), Qt.MouseButton.LeftButton)
    assert opened == [_CITATION]


def test_extract_defaults_to_three_kinds_on_the_selected_meeting(ui_intelligence, qtbot):
    create, adapter, _, _ = ui_intelligence
    view = create(extract=True)
    qt_thread = get_ident()
    qtbot.mouseClick(_button(view, r"^\s*extraer\b"), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: "Confirmar montaje." in _text(view))
    ((request, worker_thread),) = adapter.extracted
    assert request.meeting_id == MEETING_ID
    assert set(request.kinds) == {"task", "decision", "blocker"}
    assert request.mode == "local" and worker_thread != qt_thread
    assert "candidato detectado" in _text(view).casefold()


def test_provider_disclosure_is_once_across_views_in_the_same_session(
    ui_intelligence, qtbot, provider_dialogs
):
    create, adapter, jobs, _ = ui_intelligence
    first = create()
    _select_mode(first, r"proveedor|provider")
    first_notice = _text(first)
    _ask(qtbot, first)
    qtbot.waitUntil(lambda: not jobs.busy and len(adapter.asked) == 1)
    disclosure = r"(envi|compart).*(fragment|evidencia)|(fragment|evidencia).*(envi|compart)"
    if provider_dialogs:
        assert len(provider_dialogs) == 1
        assert re.search(disclosure, provider_dialogs[0], re.I | re.S)
    else:
        assert re.search(disclosure, first_notice + "\n" + _text(first), re.I)
    first.close()

    another = create()
    _select_mode(another, r"proveedor|provider")
    _ask(qtbot, another)
    qtbot.waitUntil(lambda: not jobs.busy and len(adapter.asked) == 2)
    assert [request.mode for request, _ in adapter.asked] == ["provider", "provider"]
    assert len(provider_dialogs) <= 1
    assert not re.search(disclosure, _text(another), re.I)


def test_provider_failure_offers_a_switch_to_local(ui_intelligence, qtbot, provider_dialogs):
    create, adapter, jobs, _ = ui_intelligence
    view = create()

    def unavailable(request, cancellation):
        if request.mode == "provider":
            raise ProviderUnavailable("Synthetic unavailable provider")
        return _answer()

    adapter.ask_handler = unavailable
    _select_mode(view, r"proveedor|provider")
    _ask(qtbot, view)
    qtbot.waitUntil(lambda: not jobs.busy)
    switch = _button(view, r"(usar|cambiar|modo).*local")
    qtbot.mouseClick(switch, Qt.MouseButton.LeftButton)
    assert "local" in _mode(view).currentText().casefold()
    if len(adapter.asked) == 1:
        _ask(qtbot, view)
    qtbot.waitUntil(lambda: _ORIGINAL in _text(view))
    assert [request.mode for request, _ in adapter.asked] == ["provider", "local"]


def test_cancel_accepts_while_worker_runs_and_shows_cancelled(ui_intelligence, qtbot):
    create, adapter, jobs, _ = ui_intelligence
    view = create()
    started, accepted = Event(), Event()

    def await_cancel(request, cancellation):
        started.set()
        if cancellation.wait(2):
            accepted.set()
        return SimpleNamespace(
            answer=Answer(mode=request.mode, status="cancelled"),
            cached=False,
            historical=False,
            answer_id=None,
        )

    adapter.ask_handler = await_cancel
    _ask(qtbot, view)
    qtbot.waitUntil(started.is_set)
    qtbot.mouseClick(_button(view, r"^\s*cancelar\b"), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not jobs.busy)
    assert accepted.is_set()
    assert re.search(r"cancelad[ao]", _text(view), re.I)


@pytest.mark.parametrize("invalidation", ["close", "delete"])
def test_ask_drops_late_text_after_view_or_source_invalidation(
    ui_intelligence, qtbot, invalidation
):
    create, adapter, jobs, _ = ui_intelligence
    view = create(meeting_ids=(MEETING_ID, OTHER_MEETING_ID))
    started, release = Event(), Event()

    _ask(qtbot, view)
    qtbot.waitUntil(lambda: _ORIGINAL in _text(view))
    qtbot.waitUntil(lambda: not jobs.busy)

    def delayed(request, cancellation):
        started.set()
        if not release.wait(3):
            raise TimeoutError("Test did not release the worker")
        return _answer(_STALE)

    adapter.ask_handler = delayed
    try:
        _ask(qtbot, view, "¿Qué falta por decidir?")
        qtbot.waitUntil(started.is_set)
        if invalidation == "close":
            view.close()
        else:
            callbacks = []
            errors = []
            acknowledged = Event()
            ack = _DeleteAcknowledgement(
                jobs, callbacks, lambda _, meeting_id: view.pause_for_delete(meeting_id), view
            )

            def delete():
                try:
                    callbacks[0](MEETING_ID)
                except Exception as exc:
                    errors.append(exc)
                finally:
                    acknowledged.set()

            try:
                jobs.submit("delete-intelligence-test", delete)
                qtbot.waitUntil(acknowledged.is_set)
                assert errors == []
                assert _ORIGINAL not in _text(view)
            finally:
                ack.close()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not jobs.busy)
    if invalidation == "close":
        view.show()
    assert _STALE not in _text(view)


def test_historical_result_requires_explicit_regeneration(ui_intelligence, qtbot):
    create, adapter, jobs, _ = ui_intelligence
    adapter.ask_handler = lambda request, cancellation: _answer(historical=True)
    view = create()
    _ask(qtbot, view)
    qtbot.waitUntil(lambda: not jobs.busy)
    assert "históric" in _text(view).casefold()
    assert len(adapter.asked) == 1

    adapter.ask_handler = lambda request, cancellation: _answer("Documento regenerado.")
    qtbot.mouseClick(_button(view, r"regenerar"), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: "Documento regenerado." in _text(view))
    assert [request.question for request, _ in adapter.asked] == [
        "¿Qué acordamos?",
        "¿Qué acordamos?",
    ]


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize(("operation", "label"), [("ask", "Preguntar"), ("extract", "Extraer")])
def test_desktop_keeps_committed_result_after_late_cancel(
    qapp, qtbot, tmp_path, monkeypatch, operation, label
):
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "unused-default"))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def reject_network(*args, **kwargs):
        pytest.fail("Local desktop intelligence attempted network access")

    monkeypatch.setattr("socket.socket.connect", reject_network)
    memory = MemoryService(tmp_path / "injected-catalog")
    source_text = "Hay que confirmar el montaje."
    source = make_session(
        tmp_path / "source",
        meeting_id=MEETING_ID,
        transcript_text=source_text,
        segments=[{"text": source_text, "start": 0.0, "end": 1.0}],
    )
    assert memory.ingest_session(source.directory).status == "inserted"

    committed, release = Event(), Event()
    requests, results, decisions = [], [], []
    qt_thread = get_ident()
    original_execute = getattr(ProductIntelligence, operation)
    original_cancel = ProductCancellation.request_cancel

    def execute(product, request, token, *, progress=None):
        requests.append((request, token, token.is_set(), get_ident()))
        result = original_execute(product, request, token, progress=progress)
        results.append(result)
        if len(results) == 1:
            committed.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release the committed answer")
        return result

    def record_decision(token):
        accepted = original_cancel(token)
        decisions.append((token, accepted, get_ident()))
        return accepted

    monkeypatch.setattr(ProductIntelligence, operation, execute)
    monkeypatch.setattr(ProductCancellation, "request_cancel", record_decision)
    controller = HereApplicationController(memory_service=memory)
    adapter = ApplicationUiAdapter(controller, tmp_path / "sessions")
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
    desktop = HereDesktop(qapp, adapter, settings=settings)
    desktop.show()
    window = desktop.main_window
    library = window.library
    window.tabs.setCurrentWidget(library)
    table = library.findChild(QTableWidget)
    assert table is not None
    qtbot.waitUntil(lambda: table.rowCount() == 1 and not desktop.jobs.busy)
    table.selectRow(0)
    if operation == "extract":
        index = table.model().index(0, 0)
        position = table.visualRect(index).center()
        qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=position)
        qtbot.mouseDClick(table.viewport(), Qt.MouseButton.LeftButton, pos=position)
        qtbot.mouseRelease(table.viewport(), Qt.MouseButton.LeftButton, pos=position)
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
    action = _button(library, rf"^{label}$")
    qtbot.waitUntil(action.isEnabled)
    qtbot.mouseClick(action, Qt.MouseButton.LeftButton)
    view = window.tabs.currentWidget()
    assert view is not library
    assert window.tabs.tabText(window.tabs.currentIndex()) == label

    def submit():
        if operation == "ask":
            _ask(qtbot, view, "montaje")
        else:
            qtbot.mouseClick(_button(view, r"^Extraer$"), Qt.MouseButton.LeftButton)

    try:
        submit()
        qtbot.waitUntil(committed.is_set, timeout=4000)
        result = results[0]
        assert result.answer.status == "ok" and result.answer_id and not result.cached
        ((request, token, initially_set, worker_thread),) = requests
        assert isinstance(token, ProductCancellation) and not initially_set
        assert worker_thread != qt_thread
        assert request.mode == "local"
        if operation == "ask":
            assert request.meeting_ids == (MEETING_ID,) and not request.whole_library
        else:
            assert request.meeting_id == MEETING_ID
        qtbot.mouseClick(_button(view, r"^Cancelar$"), Qt.MouseButton.LeftButton)
        assert decisions == [(token, False, qt_thread)]
        assert not token.is_set()
        assert "cancelando" not in _text(view).casefold()
    finally:
        release.set()
    (item,) = result.answer.claims if operation == "ask" else result.answer.extractions
    assert "confirmar el montaje" in item.text.casefold()

    def committed_card_is_visible():
        rendered = _text(view)
        assert item.text in rendered, f"Committed card missing from visible text: {rendered!r}"

    qtbot.waitUntil(committed_card_is_visible, timeout=4000)
    qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=4000)
    assert "consulta cancelada" not in _text(view).casefold()

    submit()
    qtbot.waitUntil(lambda: len(results) == 2 and not desktop.jobs.busy, timeout=4000)
    second_token = requests[1][1]
    assert isinstance(second_token, ProductCancellation) and second_token is not token
    assert requests[1][2] is False


def test_catalog_change_during_ask_revalidates_before_showing_saved_result(ui_intelligence, qtbot):
    create, adapter, jobs, _ = ui_intelligence
    started, return_answer, reading, return_history = Event(), Event(), Event(), Event()
    looked_up = []

    def ask(request, cancellation):
        started.set()
        if not return_answer.wait(5):
            raise TimeoutError("Test did not release the first answer")
        return ProductResult(_answer().answer, answer_id="saved-answer", request=request)

    def get_answer(answer_id):
        looked_up.append((answer_id, get_ident()))
        reading.set()
        if not return_history.wait(5):
            raise TimeoutError("Test did not release the historical answer")
        return ProductResult(
            _answer().answer,
            answer_id=answer_id,
            historical=True,
            request=adapter.asked[0][0],
        )

    adapter.ask_handler = ask
    adapter.get_answer = get_answer
    view = create()
    try:
        _ask(qtbot, view)
        qtbot.waitUntil(started.is_set)
        view.catalog_changed()
        return_answer.set()
        qtbot.waitUntil(lambda: reading.is_set() or not jobs.busy)
        assert reading.is_set(), "Catalog change was lost while the query had no answer ID"
        assert _ORIGINAL not in _text(view)
    finally:
        return_answer.set()
        return_history.set()
    qtbot.waitUntil(lambda: not jobs.busy)
    assert _ORIGINAL in _text(view)
    assert "históric" in _text(view).casefold()
    ((answer_id, worker_thread),) = looked_up
    assert answer_id == "saved-answer"
    assert worker_thread != get_ident()


@pytest.mark.usefixtures("owned_desktops")
def test_reopening_questions_for_selected_rows_clears_whole_library_scope(
    qapp, qtbot, tmp_path, monkeypatch
):
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "unused-default"))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    memory = MemoryService(tmp_path / "injected-catalog")
    source = make_session(tmp_path / "source", meeting_id=MEETING_ID)
    assert memory.ingest_session(source.directory).status == "inserted"
    requests = []
    original = ProductIntelligence.ask

    def ask(product, request, cancellation, *, progress=None):
        requests.append(request)
        return original(product, request, cancellation, progress=progress)

    monkeypatch.setattr(ProductIntelligence, "ask", ask)
    controller = HereApplicationController(memory_service=memory)
    adapter = ApplicationUiAdapter(controller, tmp_path / "sessions")
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
    desktop = HereDesktop(qapp, adapter, settings=settings)
    desktop.show()
    window = desktop.main_window
    library = window.library
    window.tabs.setCurrentWidget(library)
    table = library.findChild(QTableWidget)
    assert table is not None
    qtbot.waitUntil(lambda: table.rowCount() == 1 and not desktop.jobs.busy)
    table.selectRow(0)
    ask_button = _button(library, r"^Preguntar$")
    qtbot.mouseClick(ask_button, Qt.MouseButton.LeftButton)
    questions = window.tabs.currentWidget()
    assert questions is not library
    scope = _button(questions, r"toda la biblioteca")
    scope.setChecked(True)
    assert scope.isChecked()

    window.tabs.setCurrentWidget(library)
    table.selectRow(0)
    qtbot.mouseClick(ask_button, Qt.MouseButton.LeftButton)
    assert window.tabs.currentWidget() is questions
    scope_was_cleared = not scope.isChecked()
    assert re.search(r"reuniones seleccionadas\s*:\s*1", _text(questions), re.I)
    _ask(qtbot, questions, "copper")
    qtbot.waitUntil(lambda: len(requests) == 1 and not desktop.jobs.busy)
    assert requests[0].meeting_ids == (MEETING_ID,) and not requests[0].whole_library
    assert scope_was_cleared
