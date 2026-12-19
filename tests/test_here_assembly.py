"""Acceptance boundaries between independently delivered projects and assistance."""

import pytest
from here.intelligence.assistant_types import Preferences
from here.intelligence.models import Answer
from here.intelligence.store import ProductResult
from here.memory.database import LibraryError
from here.memory.projects import ProjectStore
from here.ui.assistant_preferences import load, project_file, save
from here.ui.assistant_session import _context, _new_text, _spoken
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from memory_fixtures import MEETING_ID
from test_application_migration import _migrate
from test_application_migration import library as library


def test_relocation_carries_only_verified_project_preferences(library, tmp_path):
    memory, settings, _ = library
    project = ProjectStore(memory.data_dir).create("Equipo")
    prefs = Preferences(enabled=True, wake="Here", city="Montevideo", intensity=0)
    assert save(project_file(memory.data_dir, project), prefs)
    assert save(project_file(memory.data_dir, "not-a-project"), Preferences(web=True))
    project_file(memory.data_dir, "general").write_text('{"web": true}', encoding="utf-8")
    target = tmp_path / "moved"
    assert _migrate(memory, settings, target).status == "completed"
    assert load(project_file(target, project)) == prefs
    assert not project_file(target, "not-a-project").exists()
    assert not project_file(target, "general").exists()


def test_previous_answers_and_context_are_revoked_on_move_or_private_mark(library, monkeypatch):
    memory, *_ = library
    adapter = ApplicationUiAdapter(
        FakeApplicationController(), memory.data_dir / "sessions", memory_service=memory
    )
    store = adapter.open_projects()
    assert store is not None
    other = store.create("Otro")
    adapter.project_scope = "general"
    result = ProductResult(answer=Answer(), source_meeting_ids=(MEETING_ID,))
    monkeypatch.setattr(adapter._product, "get_answer", lambda _: result)
    assert adapter.get_answer("previous") is result
    assert [entry["meeting_id"] for entry in _context(adapter, "general")] == [MEETING_ID]
    store.update(MEETING_ID, highlights=[{"start": 0, "end": 1, "private": True}])
    assert not _context(adapter, "general")
    store.update(MEETING_ID, project_id=other, highlights=[])
    assert not _context(adapter, "general")
    assert len(_context(adapter, other)) == 1
    with pytest.raises(LibraryError):
        adapter.get_answer("previous")
    with pytest.raises(LibraryError):
        adapter.present_intelligence(result)


def test_overlap_and_speakers_do_not_reissue_actions():
    previous = _spoken("A: Here, cuánto es tres por cinco?")
    current = _spoken("B: Here, cuánto es tres por cinco?\nSpeaker 1: Ya quedó.")
    assert _new_text(previous, current) == "Ya quedó."
    assert not _new_text(current, current)
    assert _spoken("12:30, hora de salida") == "12:30, hora de salida"
