"""Right-click actions on synthetic meeting rows in the desktop library."""

from dataclasses import replace
from threading import get_ident

import pytest
import test_ui_library_export as library
import test_ui_library_settings_actions as settings
from here.memory.models import SearchHit, SettingsDeletionResult
from here.memory.portability import ExportResult, MarkdownExportResult
from here.ui.gui import create_production_desktop
from PySide6.QtCore import Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QFileDialog, QMenu, QPushButton
from test_ui_library_export import portability_library as portability_library
from test_ui_library_settings_actions import _confirmation_text

ZIP = "Exportar ZIP"
SEPARATE = "Exportar Markdown por separado"
COMBINED = "Juntar en un Markdown"
DELETE = "Eliminar selección"
library_roots = settings.library_roots


@pytest.fixture
def selected(portability_library, qtbot, monkeypatch):
    desktop, controller, view = portability_library
    first, other = controller.meetings
    # The unselected row has the same title as the first selected meeting.
    middle = replace(first, id=other.id)
    last = replace(first, id="00000000-0000-0000-0000-000000000051", title="Cierre")
    controller.meetings = (first, middle, last)
    monkeypatch.setattr(controller, "relocation_deletion_state", lambda: ({}, ()))
    view.refresh()
    qtbot.waitUntil(lambda: library.table(view).rowCount() == 3 and not desktop.jobs.busy)
    library.select(view, qtbot, 2)
    library.select(view, qtbot, 0, Qt.KeyboardModifier.ControlModifier)
    assert library.selection(view) == (first.title, last.title)
    yield desktop, controller, view, (first.id, last.id)
    if isinstance(menu := QApplication.activePopupWidget(), QMenu):
        menu.close()


def _right_click(view, qtbot, row):
    table = library.table(view)
    viewport = table.viewport()
    if row is None:
        point = viewport.rect().bottomRight()
        assert not table.indexAt(point).isValid()
    else:
        item = table.item(row, 0)
        table.scrollToItem(item)
        point = table.visualItemRect(item).center()
    qtbot.mouseClick(viewport, Qt.MouseButton.RightButton, pos=point)
    # Offscreen mouse clicks do not generate the platform context-menu event.
    if QApplication.activePopupWidget() is None:
        event = QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, point, viewport.mapToGlobal(point)
        )
        QApplication.sendEvent(viewport, event)
    assert view._detail is None and not view._detail_panel.isVisible()
    return QApplication.activePopupWidget()


def _menu(view, qtbot, row=2):
    menu = _right_click(view, qtbot, row)
    assert isinstance(menu, QMenu) and menu.isVisible()
    actions = {
        action.text().replace("&", "").rstrip("…."): action
        for action in menu.actions()
        if action.isVisible() and not action.isSeparator()
    }
    assert {ZIP, SEPARATE, COMBINED, DELETE} <= actions.keys()
    return menu, actions


def _choose(view, qtbot, name):
    menu, actions = _menu(view, qtbot)
    action = actions[name]
    assert action.isEnabled()
    qtbot.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())


def test_right_click_preserves_selection_or_replaces_it_without_opening_detail(selected, qtbot):
    desktop, controller, view, ids = selected
    opened = []
    view.meeting_selected.connect(opened.append)
    menu, actions = _menu(view, qtbot)
    assert all(actions[name].isEnabled() for name in (ZIP, SEPARATE, COMBINED, DELETE))
    assert view._selected_meeting_ids() == ids
    menu.close()
    menu, _ = _menu(view, qtbot, 1)
    assert view._selected_meeting_ids() == (controller.meetings[1].id,)
    menu.close()
    assert not opened and not desktop.jobs.busy and view._detail is None


def test_no_meeting_actions_on_empty_space_or_transcript_hits(selected, qtbot):
    desktop, _, view, _ = selected
    table = library.table(view)
    table.setMinimumHeight(320)
    qtbot.waitUntil(
        lambda: table.viewport().height() > table.rowViewportPosition(2) + table.rowHeight(2)
    )
    assert _right_click(view, qtbot, None) is None
    view._search.setText("plan")
    qtbot.waitUntil(
        lambda: (
            not desktop.jobs.busy
            and len(view._items) == 1
            and isinstance(view._items[0], SearchHit)
        )
    )
    assert _right_click(view, qtbot, 0) is None


@pytest.mark.parametrize("name", [ZIP, SEPARATE, COMBINED])
def test_export_selection_in_visual_order_from_worker(selected, qtbot, monkeypatch, tmp_path, name):
    desktop, controller, view, ids = selected
    destination = {
        ZIP: tmp_path / "all.here.zip",
        SEPARATE: tmp_path,
        COMBINED: tmp_path / "all.md",
    }[name]
    calls = []
    gui = get_ident()

    def options(dialog):
        audio = dialog.findChild(QCheckBox)
        assert audio is not None
        audio.setChecked(False)
        return QDialog.DialogCode.Accepted.value

    def archive(chosen, path, audio, progress, cancellation):
        calls.append((chosen, path, audio, cancellation(), get_ident()))
        return ExportResult(
            path=path,
            included_answer_ids=(),
            omitted_answer_ids=(),
            payload_bytes=0,
            archive_bytes=0,
        )

    def markdown(chosen, path, cancellation, *, combined):
        calls.append((chosen, path, combined, cancellation(), get_ident()))
        return MarkdownExportResult(path)

    controller.export_operation = archive
    monkeypatch.setattr(controller, "export_selection_markdown", markdown, raising=False)
    monkeypatch.setattr(QDialog, "exec", options)
    directories = []

    def choose_folder(*args, **kwargs):
        directories.append(get_ident())
        return str(tmp_path)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(choose_folder))
    files = library.picker(monkeypatch, "getSaveFileName", destination)
    _choose(view, qtbot, name)
    qtbot.waitUntil(lambda: bool(calls) and not desktop.jobs.busy)
    [(chosen, path, flag, cancelled, thread)] = calls
    assert (directories, files) == (([gui], []) if name == SEPARATE else ([], [gui]))
    assert chosen == ids and path == destination and flag is (name == COMBINED)
    assert thread != gui and not cancelled
    assert view._selected_meeting_ids() == ids and view._detail is None


def test_delete_requires_confirmation_and_deletes_only_selected_ids_off_thread(
    selected, qtbot, monkeypatch
):
    desktop, controller, view, ids = selected
    original = controller.meetings
    gui = get_ident()
    calls = []

    def delete(meeting_id):
        calls.append((meeting_id, get_ident()))
        controller.meetings = tuple(m for m in controller.meetings if m.id != meeting_id)
        return SettingsDeletionResult("completed", meeting_id)

    monkeypatch.setattr(controller, "delete_selected_meeting", delete)

    def confirm():
        _choose(view, qtbot, DELETE)
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), QDialog))
        dialog = QApplication.activeModalWidget()
        text = _confirmation_text(dialog).casefold()
        assert "2" in text and "audio" in text and "transcripción" in text
        buttons = {b.text(): b for b in dialog.findChildren(QPushButton) if b.isVisible()}
        assert buttons["Cancelar"].isDefault() and not buttons["Eliminar"].isDefault()
        assert not calls
        return buttons

    confirm()["Cancelar"].click()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None and not desktop.jobs.busy)
    assert not calls and controller.meetings == original
    assert view._selected_meeting_ids() == ids
    confirm()["Eliminar"].click()
    qtbot.waitUntil(lambda: not desktop.jobs.busy and library.table(view).rowCount() == 1)
    assert tuple(mid for mid, _ in calls) == ids
    assert all(thread != gui for _, thread in calls)
    assert controller.meetings == (original[1],)
    assert view._items[0].meeting.id == original[1].id and view._detail is None


def test_changed_selection_revokes_delete_confirmation(selected, qtbot, monkeypatch):
    desktop, controller, view, ids = selected
    calls = []
    monkeypatch.setattr(controller, "delete_selected_meeting", calls.append)
    _choose(view, qtbot, DELETE)
    qtbot.waitUntil(lambda: view._delete_dialog is not None)
    view._results.clearSelection()
    view._delete_dialog.accept()
    assert not desktop.jobs.busy and not calls
    assert "selección cambió" in view._delete_notice.text()


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize("library_roots", ["duplicate-title"], indirect=True)
def test_real_selection_worker_keeps_external_files_and_refreshes_after_last_ack(
    library_roots, qtbot, monkeypatch
):
    root, _, _, external = library_roots
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    desktop = create_production_desktop()
    desktop.show()
    view = desktop.main_window.library
    desktop.main_window.tabs.setCurrentWidget(view)
    qtbot.waitUntil(lambda: not desktop.jobs.busy and view._results.rowCount() == 2)
    view._results.selectAll()
    ids = view._selected_meeting_ids()
    assert len(ids) == 2
    published = [path for mid in ids for path in settings._published_files(root, mid)]
    assert published
    _choose(view, qtbot, DELETE)
    qtbot.waitUntil(lambda: view._delete_dialog is not None)
    view._delete_dialog.accept()
    qtbot.waitUntil(lambda: not desktop.jobs.busy and not view._deletion_jobs, timeout=15000)
    assert not view._items and "2 grabaciones eliminadas" in view._delete_notice.text()
    assert not any(path.exists() for path in published)
    assert external.read_bytes() == b"unrelated external data"
