"""Compose valid portable inputs for a synthetic library root cutover."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from fixtures.m5_portability_cross_group import (
    LEGACY_AUDIO_NAME,
    SEARCH_START_MS,
    make_cross_group_sessions,
)
from here.memory.models import Citation, MeetingDetail
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService, _ExportCleanupPending
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, SECOND_MARK, SEGMENT_TEXTS, make_session
from pytest import MonkeyPatch

_MISSING_TEXT = "The synthetic transcript travels without audio."


@dataclass(frozen=True)
class RelocationCitation:
    citation: Citation
    text: str
    start_ms: int
    end_ms: int
    sha256: str
    size_bytes: int
    first_sample_at_start: int | None


@dataclass(frozen=True)
class PortabilityRelocationCases:
    memory: MemoryService
    producer_root: Path
    included_archive: Path
    omitted_archive: Path
    included: MeetingDetail
    omitted: MeetingDetail
    seek: RelocationCitation
    missing: RelocationCitation


@dataclass(frozen=True)
class PendingPortableExport:
    registration: Path
    destination: Path
    archive_bytes: int
    archive_sha256: str


def make_portability_relocation_cases(root: Path) -> PortabilityRelocationCases:
    """Import two valid packages into a fresh managed root under caller-owned temp space.

    The root to relocate is `memory.data_dir`. The ZIP producer uses `producer_root`.
    """
    producer_root = root / "portable-source"
    sessions = producer_root / "sessions"
    original, retry = make_cross_group_sessions(sessions)
    omitted_session = make_session(
        sessions / "text-only",
        meeting_id=OTHER_MEETING_ID,
        transcript_text=_MISSING_TEXT,
        segments=[{"text": _MISSING_TEXT, "start": 0.0, "end": 1.0}],
    )
    source = MemoryService(producer_root, sessions_root=sessions)
    assert source.ingest_session(original).status == "inserted"
    parent = source.get_meeting(MEETING_ID).meeting.active_revision_id
    assert parent is not None
    assert source.ingest_session(retry, revision_of=parent).status == "revised"
    assert source.ingest_session(omitted_session.directory).status == "inserted"

    archive_dir = root / "packages"
    archive_dir.mkdir()
    exporter = PortabilityService(source)
    included_archive = exporter.export(
        (MEETING_ID,), archive_dir / "included.here.zip", True, lambda _: None, lambda: False
    ).path
    omitted_archive = exporter.export(
        (OTHER_MEETING_ID,), archive_dir / "omitted.here.zip", False, lambda _: None, lambda: False
    ).path

    managed_root = root / "portable-library"
    managed_sessions = managed_root / "sessions"
    managed_sessions.mkdir(parents=True)
    memory = MemoryService(managed_root, sessions_root=managed_sessions)
    importer = PortabilityService(memory)
    for meeting_id, archive in (
        (MEETING_ID, included_archive),
        (OTHER_MEETING_ID, omitted_archive),
    ):
        report = importer.import_archive(archive, lambda _: None, lambda: False)
        (outcome,) = report.meetings
        assert (outcome.meeting_id, outcome.status) == (meeting_id, "inserted")

    included = memory.get_meeting(MEETING_ID)
    omitted = memory.get_meeting(OTHER_MEETING_ID)
    (marked,) = (segment for segment in included.segments if segment.text == SEGMENT_TEXTS[1])
    (text_only,) = omitted.segments
    (available_asset,) = source.get_meeting(MEETING_ID).audio_assets
    (omitted_asset,) = source.get_meeting(OTHER_MEETING_ID).audio_assets
    assert available_asset.size_bytes == (original / LEGACY_AUDIO_NAME).stat().st_size
    assert omitted_asset.sha256 == omitted_session.audio_sha256
    return PortabilityRelocationCases(
        memory=memory,
        producer_root=producer_root,
        included_archive=included_archive,
        omitted_archive=omitted_archive,
        included=included,
        omitted=omitted,
        seek=RelocationCitation(
            Citation(MEETING_ID, marked.revision_id, marked.id),
            SEGMENT_TEXTS[1],
            SEARCH_START_MS,
            2000,
            available_asset.sha256,
            available_asset.size_bytes,
            SECOND_MARK,
        ),
        missing=RelocationCitation(
            Citation(OTHER_MEETING_ID, text_only.revision_id, text_only.id),
            _MISSING_TEXT,
            0,
            1000,
            omitted_asset.sha256,
            omitted_asset.size_bytes,
            None,
        ),
    )


def make_pending_portable_export(
    memory: MemoryService, export_dir: Path, monkeypatch: MonkeyPatch
) -> PendingPortableExport:
    """Leave one committed export with retirement pending under B's ownership.

    Use a fresh synthetic export directory outside both relocation roots.
    """
    export_dir.mkdir(parents=True)
    destination = export_dir / "pending-retirement.here.zip"
    registrations = memory.data_dir / ".exports"
    assert not list(registrations.glob("*.json"))

    def defer_retirement(service: MemoryService, registration: Path) -> None:
        assert service is memory and registration.is_file()
        assert destination.is_file()
        raise _ExportCleanupPending()

    # Let the real export publish its archive and leave its own recovery registration.
    with monkeypatch.context() as retirement:
        retirement.setattr(MemoryService, "_retire_export", defer_retirement)
        result = PortabilityService(memory).export(
            (MEETING_ID,), destination, True, lambda _: None, lambda: False
        )
    (registration,) = registrations.glob("*.json")
    assert result.path == destination and result.warnings
    archive_sha256 = hashlib.sha256(destination.read_bytes()).hexdigest()
    return PendingPortableExport(registration, destination, result.archive_bytes, archive_sha256)
