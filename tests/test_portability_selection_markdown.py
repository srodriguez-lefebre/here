"""Selection exports use the catalog's active transcripts and private temporary files."""

import os
from pathlib import Path

import pytest
from here.memory.database import LibraryError
from here.memory.portability import ExportCancelled, PartialMarkdownExport, PortabilityService
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session

# The catalog reads sorted IDs. The selected order deliberately reverses them.
_IDS = (OTHER_MEETING_ID, MEETING_ID)
_FIRST = "Mañana revisamos el diseño."
_SECOND = "El presupuesto quedó aprobado."
_OLD = "Borrador descartado del presupuesto."
_THIRD_ID = "33333333-3333-4333-8333-333333333333"


def _ingest(memory, name, identity, text, parent=None):
    session = make_session(
        memory.data_dir.parent / "sources" / name,
        meeting_id=identity,
        transcript_text=text,
        segments=[{"text": text}] if text else [],
    )
    result = memory.ingest_session(session.directory, revision_of=parent)
    assert result.status == ("revised" if parent else "inserted")


@pytest.fixture
def memory(tmp_path):
    service = MemoryService(tmp_path / "library", sessions_root=tmp_path / "sources")
    _ingest(service, "initial", MEETING_ID, _OLD)
    parent = service.get_meeting(MEETING_ID).meeting.active_revision_id
    assert parent
    _ingest(service, "revision", MEETING_ID, _SECOND, parent)
    _ingest(service, "other", OTHER_MEETING_ID, _FIRST)
    return service


@pytest.fixture(params=[True, False], ids=["combined", "separate"])
def target(tmp_path, request):
    folder = tmp_path / "exports"
    folder.mkdir()
    return folder / "selection.md" if request.param else folder


def _folder(target: Path) -> Path:
    return target if target.is_dir() else target.parent


def _export(memory, target, ids=_IDS, cancellation=lambda: False):
    return PortabilityService(memory).export_selection_markdown(
        ids, target, cancellation, combined=not target.is_dir()
    )


def test_export_only_active_selected_transcripts_in_requested_order(memory, target):
    unselected = "Tema privado de otra reunión."
    _ingest(memory, "unselected", _THIRD_ID, unselected)
    _export(memory, target)
    paths = list(_folder(target).iterdir())
    assert all(path.suffix == ".md" for path in paths)
    documents = [path.read_text(encoding="utf-8") for path in paths]
    for document in documents:
        assert _OLD not in document and unselected not in document
        assert str(memory.data_dir) not in document and "audio.wav" not in document
    if target.is_dir():
        assert sorted((doc.count(_FIRST), doc.count(_SECOND)) for doc in documents) == [
            (0, 1),
            (1, 0),
        ]
    else:
        assert paths == [target]
        document = documents[0]
        assert document.count(_FIRST) == document.count(_SECOND) == 1
        assert document.index(_FIRST) < document.index(_SECOND)


def test_collision_preserves_existing_file_and_publishes_nothing_else(memory, target, tmp_path):
    existing = target
    if target.is_dir():
        # Discover the last meeting's name without coupling the test to a naming scheme.
        seed = tmp_path / "seed"
        seed.mkdir()
        _export(memory, seed)
        last = next(p for p in seed.glob("*.md") if _SECOND in p.read_text(encoding="utf-8"))
        existing = target / last.name
    existing.write_bytes(b"unrelated pre-existing content")
    with pytest.raises(LibraryError):
        _export(memory, target)
    assert existing.read_bytes() == b"unrelated pre-existing content"
    assert list(_folder(target).iterdir()) == [existing]


def test_cancel_after_staging_leaves_no_temporary_or_published_files(memory, target):
    folder = _folder(target)

    def cancel_after_write():
        with os.scandir(folder) as entries:
            return any(entry.stat().st_size > 0 for entry in entries)

    with pytest.raises(ExportCancelled):
        _export(memory, target, cancellation=cancel_after_write)
    assert not list(folder.iterdir())


def test_last_meeting_without_text_prevents_entire_export(memory, target):
    _ingest(memory, "without-text", _THIRD_ID, "")
    with pytest.raises(LibraryError):
        _export(memory, target, ids=(*_IDS, _THIRD_ID))
    assert not list(_folder(target).iterdir())


def test_cancel_during_publication_reports_count_and_cleans_unpublished_files(memory, tmp_path):
    folder = tmp_path / "partial"
    folder.mkdir()
    with pytest.raises(PartialMarkdownExport) as failure:
        _export(memory, folder, cancellation=lambda: any(folder.glob("*.md")))
    assert (failure.value.published, failure.value.total) == (1, 2)
    (published,) = folder.iterdir()
    assert published.suffix == ".md" and _FIRST in published.read_text(encoding="utf-8")
