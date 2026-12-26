"""Exercise moving and deleting library data through the production Settings UI."""

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event

import pytest
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config.paths import configuration_paths, get_preferences_path
from here.config.preferences import PreferencesService
from here.memory.models import MeetingPatch
from here.memory.service import MemoryService, _deletion_registry
from here.ui.gui import create_production_desktop
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session, write_json
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QLabel,
    QMessageBox,
)
from test_ui_settings import _activate, _isolate_settings

pytestmark = pytest.mark.usefixtures("owned_desktops")

MOVE = r"^(mover( la)? biblioteca|cambiar carpeta|move library)(…|\.\.\.)?$"
DELETE = r"^(eliminar( la)? reuni[oó]n( seleccionada)?|delete meeting)(…|\.\.\.)?$"
CANCEL = r"^(cancelar|cancel|no)$"
CONFIRM = r"^(confirmar|eliminar|borrar|delete|yes|s[ií])$"
SELECTED = "Reunión sintética para borrar"
OTHER = "Reunión sintética para conservar"


@pytest.fixture
def library_roots(monkeypatch, tmp_path, request):
    _isolate_settings(monkeypatch, tmp_path)
    # The picker supplies a local target. Sync-root confirmations have their own
    # tests in test_ui_settings_move_location, including the cancellation path.
    for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(variable, raising=False)

    def unexpected_warning(*_args, **_kwargs):
        raise AssertionError("Local library actions must not open a blocking warning dialog")

    monkeypatch.setattr(QMessageBox, "warning", unexpected_warning)
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    start = tmp_path / "starting cwd"
    start.mkdir()
    monkeypatch.chdir(start)
    source, intermediate, target = (tmp_path / f"library {name}" for name in "ABC")
    PreferencesService().update(data_dir=source)
    memory = MemoryService(source)
    for meeting_id, folder, title in (
        (MEETING_ID, "selected", SELECTED),
        (OTHER_MEETING_ID, "unrelated", OTHER),
    ):
        session = make_session(source / "sessions" / folder, meeting_id=meeting_id)
        if getattr(request, "param", None) == "duplicate-title" and meeting_id == OTHER_MEETING_ID:
            title = SELECTED
            metadata = json.loads(session.metadata.read_text(encoding="utf-8"))
            for field in ("started_at", "completed_at"):
                value = datetime.fromisoformat(metadata[field]) + timedelta(days=1)
                metadata[field] = value.isoformat()
            write_json(session.metadata, metadata)
        assert memory.ingest_session(session.directory).status == "inserted"
        meeting = memory.get_meeting(meeting_id).meeting
        memory.update_meeting(meeting_id, MeetingPatch(title=title), meeting.row_version)

    (source / ".env").write_bytes(b"OPENAI_API_KEY=synthetic-retained-value\n")
    external = tmp_path / "external-sentinel.txt"
    external.write_bytes(b"unrelated external data")
    return source, intermediate, target, external


def _open_desktop_settings(qtbot, action):
    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^(ajustes|settings)(…|\.\.\.)?$")
    assert any(
        isinstance(widget, QAbstractButton)
        and widget.isVisible()
        and re.search(action, widget.text(), re.I)
        for widget in QApplication.allWidgets()
    ), f"Settings must expose the library action matching {action!r}"

    # Opening Settings queues the first meeting page on the next Qt event turn.
    # Idle alone can be true before that queued worker has even started.
    qtbot.waitUntil(
        lambda: (
            not desktop.jobs.busy
            and any(
                isinstance(widget, QComboBox)
                and widget.isVisible()
                and widget.isEnabled()
                and widget.findText(SELECTED) >= 0
                for widget in QApplication.allWidgets()
            )
        )
    )
    return desktop


def test_settings_move_cancel_then_accept_and_restart_on_verified_library(
    library_roots, tmp_path, monkeypatch, qtbot
):
    source, target, _, external = library_roots
    fixed = get_preferences_path()
    original_settings = fixed.read_bytes()
    original_audio = (source / "sessions" / "selected" / "audio.wav").read_bytes()
    original_env = (source / ".env").read_bytes()
    chosen = iter(("", str(target)))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_kw: next(chosen))
    quit_calls = []
    monkeypatch.setattr(QApplication, "quit", lambda _app: quit_calls.append(True))
    desktop = _open_desktop_settings(qtbot, MOVE)

    _activate(qtbot, MOVE)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert configuration_paths().data_dir == source
    assert fixed.read_bytes() == original_settings
    assert not target.exists()
    assert not quit_calls

    # Reopening settings.json every Qt tick races its atomic replacement on Windows.
    # Observe the real worker result, then verify the committed selection from disk.
    with qtbot.waitSignal(
        desktop.jobs.finished,
        timeout=5000,
        check_params_cb=lambda _request, kind, _result, _error: kind == "settings-move",
    ) as move:
        _activate(qtbot, MOVE)
    _, _, result, error = move.args
    assert error is None, error
    assert result.status == "completed", result
    assert configuration_paths().data_dir == target
    assert PreferencesService().load().data_dir == target
    assert not (target / "settings.json").exists()

    qtbot.waitUntil(lambda: bool(quit_calls) and not desktop.jobs.busy)
    assert quit_calls == [True], "Committed cutover must retire the old desktop exactly once"
    assert desktop.jobs.submit("retired-desktop-probe", lambda: None) is None
    desktop.main_window.hide()
    new_cwd = tmp_path / "restart cwd"
    new_cwd.mkdir()
    monkeypatch.chdir(new_cwd)
    restarted = create_production_desktop()
    restarted.show()
    qtbot.waitUntil(lambda: not restarted.jobs.busy)
    assert restarted.controller.output_dir == target / "sessions"
    assert quit_calls == [True]
    assert MemoryService(target).get_meeting(MEETING_ID).segments
    assert MemoryService(target).get_meeting(OTHER_MEETING_ID).segments

    for root in (source, target):
        assert (root / "sessions" / "selected" / "audio.wav").read_bytes() == original_audio
    assert (source / ".env").read_bytes() == original_env
    assert not (target / ".env").exists()
    assert external.read_bytes() == b"unrelated external data"


def _select_meeting(title):
    for widget in QApplication.allWidgets():
        if not widget.isVisible() or not widget.isEnabled():
            continue
        if isinstance(widget, QComboBox):
            row = widget.findText(title)
            if row >= 0:
                widget.setCurrentIndex(row)
                return
        if isinstance(widget, QAbstractItemView):
            model = widget.model()
            if model is None:
                continue
            for row in range(model.rowCount()):
                index = model.index(row, 0)
                if index.data() == title:
                    widget.setCurrentIndex(index)
                    return
    pytest.fail("Settings must allow choosing the named meeting to delete")


def _confirmation_text(dialog) -> str:
    if isinstance(dialog, QMessageBox):
        return "\n".join((dialog.text(), dialog.informativeText(), dialog.detailedText()))
    return "\n".join(label.text() for label in dialog.findChildren(QLabel) if label.isVisible())


def _catalog_rows(root, sql, parameters=()):
    with closing(sqlite3.connect((root / "library.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(sql, parameters).fetchall()


def _published_files(root, meeting_id):
    detail = MemoryService(root).get_meeting(meeting_id)
    wavs = {root / asset.relative_path for asset in detail.audio_assets}
    assert wavs
    transcripts: set[Path] = set()
    for directory in {wav.parent for wav in wavs}:
        receipt = json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
        assert receipt["meeting"]["id"] == meeting_id
        transcripts.update(
            directory / name
            for name in ("raw_transcript.txt", "transcript.txt")
            if name in receipt["hashes"]
        )
    assert transcripts
    return {path: path.read_bytes() for path in wavs | transcripts}


def test_settings_delete_confirms_selected_meeting_and_all_verified_copies(library_roots, qtbot):
    source, intermediate, target, external = library_roots
    for old, new in ((source, intermediate), (intermediate, target)):
        result = MigrateDataRoot(MemoryService(old), admission=RootAdmission().relocation).run(new)
        assert result.status == "completed", result
    roots = (source, intermediate, target)
    original_env = (source / ".env").read_bytes()
    selected_publications = {root: _published_files(root, MEETING_ID) for root in roots}
    other_publications = {root: _published_files(root, OTHER_MEETING_ID) for root in roots}
    origin_wavs = {
        root: (root / "sessions" / "selected" / "audio.wav").read_bytes() for root in roots
    }
    registered_origins = {
        root: _catalog_rows(
            root,
            "SELECT origin_path,origin_fingerprint FROM ingest_sources WHERE meeting_id=?",
            (MEETING_ID,),
        )
        for root in roots
    }
    assert all(registered_origins.values())
    for root in roots:
        assert _catalog_rows(root, "SELECT 1 FROM segments_fts WHERE meeting_id=?", (MEETING_ID,))

    desktop = _open_desktop_settings(qtbot, DELETE)

    settings = QApplication.activeModalWidget()

    def confirmation_open():
        dialog = QApplication.activeModalWidget()
        return dialog is not None and dialog is not settings

    def ask_to_delete():
        _select_meeting(SELECTED)
        _activate(qtbot, DELETE)
        qtbot.waitUntil(confirmation_open)
        confirmation = _confirmation_text(QApplication.activeModalWidget())
        assert SELECTED in confirmation
        assert OTHER not in confirmation
        assert all(str(root) in confirmation for root in roots) or (
            re.search(r"biblioteca activa|active library", confirmation, re.I)
            and re.search(r"(dos|two|2) .*copias|(dos|two|2) .*copies", confirmation, re.I)
        ), f"Confirmation must identify the active library and two verified copies: {confirmation}"

    ask_to_delete()
    _activate(qtbot, CANCEL)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy)
    for root in roots:
        assert MemoryService(root).show(MEETING_ID) is not None
        assert all(
            path.read_bytes() == content for path, content in selected_publications[root].items()
        )

    ask_to_delete()
    _activate(qtbot, CONFIRM)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy)
    for root in roots:
        assert root.is_dir()
        memory = MemoryService(root)
        assert memory.show(MEETING_ID) is None
        assert not _catalog_rows(
            root, "SELECT 1 FROM segments_fts WHERE meeting_id=?", (MEETING_ID,)
        )
        assert all(not path.exists() for path in selected_publications[root])
        records, _ = _deletion_registry(root)
        record = next(item for item in records if item.meeting_id == MEETING_ID)
        assert record.phase == "complete"
        assert set(registered_origins[root]).issubset(record.origins)
        for _, fingerprint in registered_origins[root]:
            assert _catalog_rows(
                root,
                "SELECT 1 FROM deleted_origins WHERE origin_fingerprint=?",
                (fingerprint,),
            )
        native_origin = root / "sessions" / "selected"
        assert (native_origin / "audio.wav").read_bytes() == origin_wavs[root]
        rejected = memory.ingest_session(native_origin)
        assert (rejected.status, rejected.error_category) == ("rejected", "conflict")
        assert memory.show(MEETING_ID) is None
        assert memory.show(OTHER_MEETING_ID) is not None
        assert all(
            path.read_bytes() == content for path, content in other_publications[root].items()
        )
    assert (source / ".env").read_bytes() == original_env
    assert external.read_bytes() == b"unrelated external data"


def test_closing_settings_after_move_commit_still_retires_old_desktop(
    library_roots, monkeypatch, qtbot
):
    source, target, _, _ = library_roots
    original_run = MigrateDataRoot.run
    committed = Event()
    release = Event()

    def hold_committed_move(operation, *args, **kwargs):
        result = original_run(operation, *args, **kwargs)
        if result.status == "completed":
            committed.set()
            if not release.wait(15):
                raise TimeoutError("Qt test did not release the committed move")
        return result

    monkeypatch.setattr(MigrateDataRoot, "run", hold_committed_move)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_kw: str(target))
    quit_calls = []
    monkeypatch.setattr(QApplication, "quit", lambda _app: quit_calls.append(True))
    desktop = _open_desktop_settings(qtbot, MOVE)
    settings = QApplication.activeModalWidget()
    assert settings is not None

    try:
        _activate(qtbot, MOVE)
        qtbot.waitUntil(committed.is_set, timeout=8000)
        assert desktop.jobs.busy
        assert PreferencesService().load().data_dir == target
        assert not quit_calls
        qtbot.keyClick(settings, Qt.Key.Key_Escape)
    finally:
        release.set()

    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert quit_calls == [True], "Committed cutover must retire the old desktop even after Escape"
    assert desktop.jobs.submit("retired-desktop-probe", lambda: None) is None
    assert configuration_paths().data_dir == target
    assert MemoryService(target).get_meeting(MEETING_ID).segments
    assert (source / "sessions" / "selected" / "audio.wav").is_file()


@pytest.mark.parametrize("library_roots", ["duplicate-title"], indirect=True)
def test_delete_confirmation_distinguishes_meetings_with_the_same_title(library_roots, qtbot):
    source, target, _, _ = library_roots
    result = MigrateDataRoot(MemoryService(source), admission=RootAdmission().relocation).run(
        target
    )
    assert result.status == "completed", result
    memory = MemoryService(target)
    selected = memory.get_meeting(OTHER_MEETING_ID).meeting
    other = memory.get_meeting(MEETING_ID).meeting
    assert selected.title == other.title == SELECTED
    assert selected.started_at != other.started_at

    desktop = _open_desktop_settings(qtbot, DELETE)
    settings = QApplication.activeModalWidget()
    assert settings is not None
    pickers = [
        combo
        for combo in settings.findChildren(QComboBox)
        if combo.isVisible() and combo.findData(OTHER_MEETING_ID) >= 0
    ]
    assert len(pickers) == 1
    picker = pickers[0]
    picker.setCurrentIndex(picker.findData(OTHER_MEETING_ID))
    assert picker.currentData() == OTHER_MEETING_ID

    _activate(qtbot, DELETE)

    def confirmation_open():
        dialog = QApplication.activeModalWidget()
        return dialog is not None and dialog is not settings

    qtbot.waitUntil(confirmation_open)
    confirmation = _confirmation_text(QApplication.activeModalWidget())
    _activate(qtbot, CANCEL)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy)
    for root in (source, target):
        for meeting_id in (MEETING_ID, OTHER_MEETING_ID):
            assert MemoryService(root).show(meeting_id) is not None

    assert SELECTED in confirmation
    assert re.search(r"biblioteca activa.*1 copias?", confirmation, re.I)
    assert MEETING_ID not in confirmation
    assert selected.started_at is not None
    date = selected.started_at[:10]
    assert OTHER_MEETING_ID in confirmation or date in confirmation
