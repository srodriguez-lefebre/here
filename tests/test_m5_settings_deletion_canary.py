"""Composed M5 criterion 13 canary for the selected Settings deletion."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest
from fixtures.m5_portability_cross_group import LEGACY_AUDIO_NAME
from fixtures.m5_portability_relocation_cases import make_portability_relocation_cases
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config.paths import configuration_paths
from here.config.preferences import PreferencesService
from here.intelligence.models import QuestionRequest
from here.intelligence.store import ProductIntelligence
from here.memory.artifacts import (
    PORTABLE_GROUP_NAME,
    PORTABLE_RECEIPT_NAME,
    portable_completion_name,
    read_portable_completion,
    read_portable_group,
    read_portable_receipt,
    validate_portable_group_members,
)
from here.memory.models import MeetingPatch
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService, _deletion_registry, _export_registrations
from here.ui.gui import create_production_desktop
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID
from PySide6.QtWidgets import QApplication
from test_portability_export_recovery import _kill, _paused_export, _temporary
from test_ui_library_settings_actions import (
    CONFIRM,
    DELETE,
    OTHER,
    SELECTED,
    _catalog_rows,
    _confirmation_text,
    _open_desktop_settings,
    _select_meeting,
)
from test_ui_settings import _activate, _isolate_settings

pytestmark = [
    pytest.mark.usefixtures("owned_desktops"),
    pytest.mark.skipif(sys.platform != "win32", reason="native Windows export ownership"),
]


def _portable_members(root: Path, meeting_id: str) -> dict[Path, bytes]:
    meeting_dir = root / "meetings" / meeting_id
    group = read_portable_group(meeting_dir, meeting_id)
    states = meeting_dir / "states"
    completion = read_portable_completion(states, group)
    receipts = tuple(
        read_portable_receipt(meeting_dir / "revisions" / revision_id, group)
        for revision_id in group.revision_ids
    )
    validate_portable_group_members(group, completion, receipts)
    paths = [
        meeting_dir / PORTABLE_GROUP_NAME,
        states / portable_completion_name(group.operation_id),
    ]
    for receipt in receipts:
        revision_dir = meeting_dir / "revisions" / receipt.revision_id
        paths.extend(revision_dir / name for name in (*receipt.hashes, PORTABLE_RECEIPT_NAME))
    members = {path: path.read_bytes() for path in paths}
    return members


def test_settings_selected_deletion_purges_canary_after_two_moves(
    tmp_path_factory, monkeypatch, qtbot
) -> None:
    # Leave room for the nested portable receipt paths on Windows.
    tmp_path = tmp_path_factory.mktemp("dc")
    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    cases = make_portability_relocation_cases(tmp_path)
    source = cases.memory.data_dir
    intermediate, target = (tmp_path / f"library-{name}" for name in "BC")
    roots = (source, intermediate, target)
    PreferencesService().update(data_dir=source)
    retained_env = source / ".env"
    env_bytes = b"OPENAI_API_KEY=synthetic-retained-source\n"
    retained_env.write_bytes(env_bytes)
    monkeypatch.delenv("HERE_ENV_FILE", raising=False)
    assert configuration_paths().env_file == retained_env
    external_paths = {
        cases.included_archive: cases.included_archive.read_bytes(),
        **{
            path: path.read_bytes()
            for path in (cases.producer_root / "sessions").rglob(LEGACY_AUDIO_NAME)
        },
    }
    assert len(external_paths) > 1
    for meeting_id, title in ((MEETING_ID, SELECTED), (OTHER_MEETING_ID, OTHER)):
        meeting = cases.memory.get_meeting(meeting_id).meeting
        cases.memory.update_meeting(meeting_id, MeetingPatch(title=title), meeting.row_version)

    phrase = cases.seek.text
    phrase_bytes = phrase.encode("utf-8")
    match = '"' + phrase + '"'
    request = QuestionRequest(phrase, meeting_ids=(MEETING_ID,))
    intelligence = ProductIntelligence(cases.memory)
    result = intelligence.ask(request, Event())
    assert result.answer.status == "ok" and not result.cached
    answer_id = result.answer_id
    assert answer_id is not None
    presentation = intelligence.present(result)
    assert presentation is not None and presentation.targets
    assert all(citation.meeting_id == MEETING_ID for citation in presentation.targets)
    cached = intelligence.ask(request, Event())
    assert cached.cached and cached.answer_id == answer_id

    backup_rel = Path("backups/library-selected-canary.sqlite3")
    backup = source / backup_rel
    backup.parent.mkdir(exist_ok=True)
    with (
        closing(sqlite3.connect(source / "library.sqlite3")) as live,
        closing(sqlite3.connect(backup)) as copy,
    ):
        live.backup(copy)
    assert phrase_bytes in backup.read_bytes()

    for old, new in ((source, intermediate), (intermediate, target)):
        move = MigrateDataRoot(MemoryService(old), admission=RootAdmission().relocation).run(new)
        assert move.status == "completed", move
    assert configuration_paths().data_dir == target
    assert configuration_paths().env_file == retained_env

    publications = {root: _portable_members(root, MEETING_ID) for root in roots}
    survivor_publications = {root: _portable_members(root, OTHER_MEETING_ID) for root in roots}
    selected_assets = {asset.id for asset in cases.included.audio_assets}
    assert selected_assets
    selected_revisions = {revision.id for revision in cases.included.revisions}
    assert selected_revisions
    cache_keys = {}
    for root in roots:
        assert _catalog_rows(root, "SELECT id FROM meetings WHERE id=?", (MEETING_ID,)) == [
            (MEETING_ID,)
        ]
        assert set(
            _catalog_rows(
                root, "SELECT id FROM transcript_revisions WHERE meeting_id=?", (MEETING_ID,)
            )
        ) == {(revision_id,) for revision_id in selected_revisions}
        assert set(
            _catalog_rows(root, "SELECT id FROM audio_assets WHERE meeting_id=?", (MEETING_ID,))
        ) == {(asset_id,) for asset_id in selected_assets}
        managed = publications[root]
        assert any(
            path.suffix == ".wav" and hashlib.sha256(content).hexdigest() == cases.seek.sha256
            for path, content in managed.items()
        )
        assert any(
            path.name == PORTABLE_RECEIPT_NAME and phrase_bytes in content
            for path, content in managed.items()
        )
        assert not any(path.suffix == ".wav" for path in survivor_publications[root])
        assert phrase_bytes in (root / backup_rel).read_bytes()
        assert _catalog_rows(
            root, "SELECT 1 FROM segments_fts WHERE segments_fts MATCH ?", (match,)
        )
        assert _catalog_rows(
            root,
            "SELECT 1 FROM segments s JOIN transcript_revisions r ON r.id=s.revision_id "
            "WHERE r.meeting_id=? AND s.text=?",
            (MEETING_ID, phrase),
        )
        [(cache_key,)] = _catalog_rows(
            root, "SELECT cache_key FROM answers WHERE id=? AND status='completed'", (answer_id,)
        )
        assert cache_key
        cache_keys[root] = cache_key
        assert _catalog_rows(root, "SELECT 1 FROM claims WHERE answer_id=?", (answer_id,))
        assert _catalog_rows(
            root, "SELECT 1 FROM claim_citations WHERE meeting_id=?", (MEETING_ID,)
        )
        assert MemoryService(root).get_meeting(OTHER_MEETING_ID).segments == cases.omitted.segments

    desktop = _open_desktop_settings(qtbot, DELETE)
    settings = QApplication.activeModalWidget()
    assert settings is not None

    def confirmation_open() -> bool:
        dialog = QApplication.activeModalWidget()
        return dialog is not None and dialog is not settings

    _select_meeting(SELECTED)
    _activate(qtbot, DELETE)
    qtbot.waitUntil(confirmation_open)
    confirmation = _confirmation_text(QApplication.activeModalWidget())
    assert SELECTED in confirmation and OTHER not in confirmation

    # Enroll B's own temporary after startup and confirmation preparation. Only
    # the test's child is stopped, leaving an abandoned export with a proven owner.
    destination = tmp_path / "interrupted" / "selected.here.zip"
    destination.parent.mkdir()
    active = MemoryService(target)
    with _paused_export(active, target / "sessions", destination) as process:
        partial = _temporary(destination)
        _kill(process)
    # The interrupted stream can still be buffered. Its durable registration
    # identifies the real owned temporary even when no payload bytes were flushed.
    ((registration, export),) = _export_registrations(target)
    assert (export.meeting_ids, export.sibling) == ((MEETING_ID,), partial)
    assert partial.is_file() and not destination.exists()

    _activate(qtbot, CONFIRM)
    qtbot.waitUntil(lambda: not confirmation_open() and not desktop.jobs.busy, timeout=15_000)
    assert not registration.exists() and not partial.exists() and not destination.exists()
    settings.close()
    desktop.jobs.close()
    desktop.bridge.close()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    desktop.main_window.hide()

    # Rebuild the desktop composition from the same fixed preferences and independently
    # open each catalog. Inspect before replay so an import cannot mask a deletion failure.
    reopened = create_production_desktop()
    reopened.show()
    qtbot.waitUntil(lambda: not reopened.jobs.busy)
    assert reopened.controller.output_dir == target / "sessions"
    for root in roots:
        memory = MemoryService(root)
        assert memory.show(MEETING_ID) is None
        assert not _catalog_rows(root, "SELECT id FROM meetings WHERE id=?", (MEETING_ID,))
        assert not _catalog_rows(
            root, "SELECT id FROM transcript_revisions WHERE meeting_id=?", (MEETING_ID,)
        )
        assert not _catalog_rows(
            root, "SELECT id FROM audio_assets WHERE meeting_id=?", (MEETING_ID,)
        )
        for asset_id in selected_assets:
            assert not _catalog_rows(root, "SELECT id FROM audio_assets WHERE id=?", (asset_id,))
        records, _ = _deletion_registry(root)
        (tombstone,) = (record for record in records if record.meeting_id == MEETING_ID)
        assert tombstone.phase == "complete"
        assert memory.get_meeting(OTHER_MEETING_ID).segments == cases.omitted.segments
        assert not _catalog_rows(
            root, "SELECT 1 FROM segments_fts WHERE segments_fts MATCH ?", (match,)
        )
        assert not _catalog_rows(root, "SELECT 1 FROM segments WHERE instr(text, ?)", (phrase,))
        assert not _catalog_rows(
            root, "SELECT 1 FROM answers WHERE id=? OR cache_key=?", (answer_id, cache_keys[root])
        )
        assert not _catalog_rows(root, "SELECT 1 FROM claims WHERE answer_id=?", (answer_id,))
        assert not _catalog_rows(
            root, "SELECT 1 FROM claim_citations WHERE meeting_id=?", (MEETING_ID,)
        )
        assert ProductIntelligence(memory).get_answer(answer_id) is None
        assert all(not path.exists() for path in publications[root])
        assert all(
            path.read_bytes() == before for path, before in survivor_publications[root].items()
        )
        assert not (root / backup_rel).exists()
        for name in ("library.sqlite3", "library.sqlite3-wal", "library.sqlite3-shm"):
            artifact = root / name
            if artifact.is_file():
                assert phrase_bytes not in artifact.read_bytes(), artifact

    memory = MemoryService(target, sessions_root=target / "sessions")
    fresh = ProductIntelligence(memory).ask(request, Event())
    assert not fresh.cached and fresh.answer_id is None
    replay = PortabilityService(memory).import_archive(
        cases.included_archive, progress=lambda _: None, cancellation=lambda: False
    )
    (outcome,) = replay.meetings
    assert (outcome.meeting_id, outcome.status, outcome.reason) == (
        MEETING_ID,
        "rejected",
        "suppressed",
    )
    assert memory.show(MEETING_ID) is None
    assert memory.show(OTHER_MEETING_ID) is not None
    assert retained_env.read_bytes() == env_bytes
    assert not (intermediate / ".env").exists() and not (target / ".env").exists()
    assert all(path.read_bytes() == before for path, before in external_paths.items())
