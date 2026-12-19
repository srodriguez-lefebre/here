"""R93 must also retire schema-v4 project data and project-specific consent."""

import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import pytest
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot, delete_library_data
from here.intelligence.assistant_settings import project_file, read_preferences
from here.intelligence.assistant_types import Preferences
from here.memory.database import open_library
from here.memory.projects import ProjectStore
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID
from test_application_migration import library as library

_CONSENT = json.dumps(asdict(Preferences(enabled=True, city="Synthetic city"))).encode()


def _assert_reset(root):
    with closing(open_library(root)) as db:
        assert not db.execute("SELECT 1 FROM project_meetings").fetchone()
        assert [
            tuple(row) for row in db.execute("SELECT id,name,settings,recent FROM projects")
        ] == [("general", "General", "{}", 0)]


def test_erase_projects_and_consent_across_verified_libraries(library, tmp_path):
    source, settings, _ = library
    projects = ProjectStore(source.data_dir)
    projects.configure("general", name="Personal", glossary="Private vocabulary")
    project = projects.create("Synthetic team", budget=12)
    empty = projects.create("No meetings")
    projects.update(MEETING_ID, project_id=project, notes="Private notes")
    for identity in ("general", project):
        project_file(source.data_dir, identity).write_bytes(_CONSENT)

    roots = (source.data_dir, tmp_path / "next", tmp_path / "current")
    for old, new in zip(roots[:-1], roots[1:], strict=True):
        move = MigrateDataRoot(MemoryService(old), admission=RootAdmission().relocation)
        assert move.run(new).status == "completed"
    preserved = {settings: settings.read_bytes()}
    for root in roots:
        assert ProjectStore(root).get(MEETING_ID)["notes"] == "Private notes"
        for identity in ("general", project):
            assert project_file(root, identity).read_bytes() == _CONSENT
        unrelated = {
            root / ".env": b"OPENAI_API_KEY=synthetic-r93-projects\n",
            project_file(root, "unregistered"): _CONSENT,
            project_file(root, empty): b'{"unrelated":true}',
        }
        for path, data in unrelated.items():
            path.write_bytes(data)
        preserved.update(unrelated)

    result = delete_library_data(MemoryService(roots[-1]))

    assert result.status == "completed"
    assert {entry.root for entry in result.roots} == set(roots)
    for root in roots:
        _assert_reset(root)
        for identity in ("general", project):
            assert not project_file(root, identity).exists()
    for path, data in preserved.items():
        assert path.read_bytes() == data


@pytest.mark.parametrize("operation", ["read_text", "unlink"])
def test_blocked_consent_keeps_project_authority_for_retry(library, monkeypatch, operation):
    memory, *_ = library
    project = ProjectStore(memory.data_dir).create("Synthetic project")
    path = project_file(memory.data_dir, project)
    path.write_bytes(_CONSENT)
    original = getattr(Path, operation)

    def deny_access(self, *args, **kwargs):
        if self == path:
            raise PermissionError()
        return original(self, *args, **kwargs)

    with monkeypatch.context() as blocked:
        blocked.setattr(Path, operation, deny_access)
        if operation == "read_text":
            assert read_preferences(path) is None
        assert delete_library_data(memory).status == "pending"
    assert path.read_bytes() == _CONSENT
    assert ProjectStore(memory.data_dir).project(project)["id"] == project
    assert delete_library_data(MemoryService(memory.data_dir)).status == "completed"
    assert not path.exists()
    _assert_reset(memory.data_dir)
