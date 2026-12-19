from uuid import uuid4

import pytest
from here.memory.projects import ProjectStore
from here.memory.service import MemoryService


@pytest.fixture
def catalog(tmp_path):
    memory = MemoryService(tmp_path)
    meeting = str(uuid4())
    memory.begin_capture(meeting)
    memory.finish_capture(meeting)
    return meeting


def test_legacy_project_and_persistent_preferences(tmp_path, catalog):
    store = ProjectStore(tmp_path)
    assert store.project("general")["name"] == "General"
    assert store.ids("general") == (catalog,)
    project = store.create("Mercurio", icon="M", color="#445566")
    store.configure(project, favorite=True, glossary="MVP = prototipo")
    restored = ProjectStore(tmp_path)
    assert restored.ids(project) == ()
    config = restored.project(project)
    assert config["name"] == "Mercurio"
    assert config["favorite"] and config["glossary"] == "MVP = prototipo"
    assert config["color"] == "#445566"
    assert not restored.project("general").get("glossary")


def test_moving_a_meeting_preserves_original_and_notes(tmp_path, catalog):
    store = ProjectStore(tmp_path)
    original = MemoryService(tmp_path).get_meeting(catalog)
    project = store.create("Propuesta")
    store.update(catalog, notes="Nota privada", project_id=project)
    restored = ProjectStore(tmp_path)
    assert restored.ids("general") == ()
    assert restored.ids(project) == (catalog,)
    restored.update(catalog, project_id="general")
    assert restored.get(catalog)["notes"] == "Nota privada"
    assert restored.ids(project) == ()
    assert restored.ids("general") == (catalog,)
    assert MemoryService(tmp_path).get_meeting(catalog) == original


def test_upgrade_preserves_meeting_and_makes_verified_backup(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    from here.memory import database

    with monkeypatch.context() as old:
        old.setattr(database, "MIGRATIONS", database.MIGRATIONS[:3])
        memory = MemoryService(tmp_path)
        mid = str(uuid4())
        memory.begin_capture(mid)
        memory.finish_capture(mid)
        before = memory.get_meeting(mid)
    store = ProjectStore(tmp_path)
    assert store.ids("general") == (mid,)
    assert memory.get_meeting(mid) == before
    with closing(database.open_library(tmp_path)) as db:
        (backup,) = db.managed_backup_paths()
        with closing(sqlite3.connect(backup)) as original:
            assert original.execute("PRAGMA user_version").fetchone() == (3,)
            assert original.execute("SELECT id FROM meetings").fetchone() == (mid,)
            assert original.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_private_marks_block_full_exports_and_remote_requests(tmp_path, catalog):
    from threading import Event

    from here.intelligence.models import QuestionRequest
    from here.memory.database import LibraryError
    from here.ui.contract import ApplicationUiAdapter
    from here.ui.fake_controller import FakeApplicationController

    adapter = ApplicationUiAdapter(
        FakeApplicationController(), tmp_path, memory_service=MemoryService(tmp_path)
    )
    store = adapter.open_projects()
    assert store is not None
    store.update(catalog, highlights=[dict(private=True, start=0, end=2)])
    assert store.ids("general") == (catalog,)
    assert store.shareable_ids("general") == ()
    with pytest.raises(LibraryError, match="privados"):
        adapter.export_meeting_markdown(catalog, tmp_path / "blocked.md", lambda: False)
    with pytest.raises(LibraryError, match="privados"):
        adapter.ask(QuestionRequest("Qué?", (catalog,), mode="provider"), Event())
    assert not (tmp_path / "blocked.md").exists()


def test_group_move_is_atomic_and_keeps_estimated_usage(tmp_path, catalog):
    from here.memory.database import LibraryError

    store = ProjectStore(tmp_path)
    project = store.create("Destino")
    store.configure("general", rate=0.1, limit=0.5)
    store.charge(catalog, 120)
    assert store.budget("general") == (0.1, 0.2, 0.5)
    with pytest.raises(LibraryError):
        store.update_many((catalog, str(uuid4())), project_id=project)
    assert store.ids("general") == (catalog,)
    store.update(catalog, project_id=project)
    assert store.budget(project)[1] == 0.2
