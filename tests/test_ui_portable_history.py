"""Consult a portable answer through the real Qt question history."""

from __future__ import annotations

from pathlib import Path

from fixtures.m5_portable_answer_cases import PORTABLE_ANSWER
from here.application import HereApplicationController
from here.memory.models import Citation
from here.memory.service import MemoryService
from here.ui.bridge import BackgroundJobs
from here.ui.contract import ApplicationUiAdapter
from here.ui.intelligence import IntelligenceView
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QPushButton, QScrollArea
from pytestqt.qtbot import QtBot
from test_m5_portable_answers_export import _StoredAnswer
from test_m5_portable_answers_export import stored_answer as stored_answer
from test_m5_portable_answers_import import destination_memory as destination_memory
from test_m5_portable_answers_import import exported_answer as exported_answer


def test_question_history_shows_imported_question_and_opens_verified_citation(
    qtbot: QtBot,
    tmp_path: Path,
    stored_answer: _StoredAnswer,
    exported_answer: Path,
    destination_memory: MemoryService,
) -> None:
    adapter = ApplicationUiAdapter(
        HereApplicationController(memory_service=destination_memory),
        tmp_path / "destination-sessions",
    )
    report = adapter.import_meetings(
        exported_answer, progress=lambda _: None, cancellation=lambda: False
    )
    assert {row.meeting_id for row in report.meetings if row.status == "inserted"} == {
        source[0] for source in stored_answer.inventory
    }

    question = PORTABLE_ANSWER["question"]
    result = adapter.get_answer(stored_answer.answer_id)
    assert result is not None
    assert result.original_question == question and result.request is None
    assert result.historical and not result.cached
    (claim,) = result.answer.claims

    jobs = BackgroundJobs()
    opened: list[Citation] = []
    settings = QSettings(str(tmp_path / "visual.ini"), QSettings.Format.IniFormat)
    view = IntelligenceView(adapter, jobs, opened.append, preferences=VisualPreferences(settings))
    qtbot.addWidget(view)
    view.show()
    try:
        (choices,) = [
            combo
            for combo in view.findChildren(QComboBox)
            if combo.accessibleName() == "Respuestas históricas"
        ]
        (refresh,) = [
            button
            for button in view.findChildren(QPushButton)
            if button.text() == "Actualizar historial"
        ]
        (entry,) = [
            field for field in view.findChildren(QLineEdit) if field.accessibleName() == "Pregunta"
        ]
        draft = "Borrador de una nueva consulta"
        entry.setText(draft)
        qtbot.mouseClick(refresh, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: not jobs.busy, timeout=5000)
        index = choices.findData(stored_answer.answer_id)
        assert choices.isEnabled() and index >= 0
        choices.setCurrentIndex(index)
        choices.activated.emit(index)
        qtbot.waitUntil(lambda: not jobs.busy, timeout=5000)

        visible_labels = [label for label in view.findChildren(QLabel) if label.isVisible()]
        assert any(label.text() == claim.text for label in visible_labels)
        visible_buttons = [
            button for button in view.findChildren(QPushButton) if button.isVisible()
        ]
        (citation,) = [button for button in visible_buttons if button.text().endswith(" · 00:00")]
        (scroll,) = view.findChildren(QScrollArea)
        assert citation.isEnabled()
        scroll.ensureWidgetVisible(citation)
        view.activateWindow()
        citation.setFocus(Qt.FocusReason.OtherFocusReason)
        qtbot.waitUntil(citation.hasFocus)
        viewport = scroll.viewport()
        viewport_point = citation.mapTo(viewport, citation.rect().center())
        assert viewport.rect().contains(viewport_point), (
            f"Citation center {viewport_point} lies outside viewport {viewport.rect()}"
        )
        qtbot.keyClick(citation, Qt.Key.Key_Space)
        assert opened == [stored_answer.citations[0]]
        assert entry.text() == draft
        assert not any(button.text().startswith("Regenerar") for button in visible_buttons)
        assert not any("Resultado reutilizado" in label.text() for label in visible_labels)

        question_labels = [label for label in visible_labels if question in label.text()]
        assert (choices.itemText(index), bool(question_labels)) == (question, True)
        assert all(label.textFormat() == Qt.TextFormat.PlainText for label in question_labels)
    finally:
        view.close()
        jobs.close()
        qtbot.waitUntil(lambda: not jobs.busy, timeout=5000)
