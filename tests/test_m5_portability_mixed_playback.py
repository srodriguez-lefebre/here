"""Keep citation playback tied to its revision across portable and native ingest."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
from here.memory.models import Citation
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID, make_session

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses native portable export")


@pytest.mark.parametrize(
    "include_audio",
    [
        pytest.param(True, id="reuse-imported-wav"),
        pytest.param(False, id="native-wav-after-text-only-import"),
    ],
)
def test_native_revision_plays_its_wav_after_portable_import(
    tmp_path: Path, include_audio: bool
) -> None:
    imported_text = "Synthetic copper schedule."
    native_text = "Synthetic violet schedule."
    source_sessions = tmp_path / "source" / "sessions"
    original = make_session(
        source_sessions / "recording",
        meeting_id=MEETING_ID,
        transcript_text=imported_text,
        segments=[{"text": imported_text, "start": 0.25, "end": 0.75}],
    )
    source = MemoryService(tmp_path / "source" / "data", sessions_root=source_sessions)
    assert source.ingest_session(original.directory).status == "inserted"
    package = PortabilityService(source).export(
        (MEETING_ID,), tmp_path / "mixed.here.zip", include_audio, lambda _: None, lambda: False
    )

    data = tmp_path / "target" / "data"
    target_sessions = tmp_path / "target" / "sessions"
    target_sessions.mkdir(parents=True)
    target = MemoryService(data, sessions_root=target_sessions)
    report = PortabilityService(target).import_archive(package.path, lambda _: None, lambda: False)
    assert [(row.meeting_id, row.status) for row in report.meetings] == [(MEETING_ID, "inserted")]
    imported = target.get_meeting(MEETING_ID)
    (original_revision,) = imported.revisions
    (original_segment,) = imported.segments
    (original_link,) = imported.revision_audio_assets
    (original_asset,) = imported.audio_assets
    assert imported.meeting.active_revision_id == original_revision.id
    assert original_revision.raw_text == imported_text
    assert (original_link.revision_id, original_link.asset_id, original_link.ordinal) == (
        original_revision.id,
        original_asset.id,
        0,
    )
    assert (original_asset.sha256, original_asset.size_bytes) == (
        original.audio_sha256,
        original.audio.stat().st_size,
    )
    original_ref = Citation(MEETING_ID, original_revision.id, original_segment.id)
    initial = target.resolve_citation(original_ref)
    if include_audio:
        assert original_asset.status == "available"
        assert (initial.status, initial.audio_path) == (
            "current",
            data / original_asset.relative_path,
        )
    else:
        assert original_asset.status == "missing"
        assert (initial.status, initial.audio_path) == ("missing", None)

    native = make_session(
        target_sessions / "retry",
        meeting_id=MEETING_ID,
        transcript_text=native_text,
        segments=[{"text": native_text, "start": 1.25, "end": 1.75}],
    )
    assert native.audio_sha256 == original.audio_sha256
    result = target.ingest_session(native.directory, revision_of=original_revision.id)
    assert (result.status, result.meeting_id) == ("revised", MEETING_ID)

    mixed = target.get_meeting(MEETING_ID)
    historical_revision, native_revision = mixed.revisions
    assert historical_revision == original_revision
    assert native_revision.raw_text == native_text
    assert mixed.meeting.active_revision_id == native_revision.id
    assert original_segment in mixed.segments
    assert tuple(
        link for link in mixed.revision_audio_assets if link.revision_id == historical_revision.id
    ) == (original_link,)
    (native_segment,) = (
        segment for segment in mixed.segments if segment.revision_id == native_revision.id
    )
    (native_link,) = (
        link for link in mixed.revision_audio_assets if link.revision_id == native_revision.id
    )
    (native_asset,) = (asset for asset in mixed.audio_assets if asset.id == native_link.asset_id)

    historical = target.resolve_citation(original_ref)
    current = target.resolve_citation(Citation(MEETING_ID, native_revision.id, native_segment.id))
    assert [
        (
            citation.meeting_id,
            citation.revision_id,
            citation.segment_id,
            citation.text,
            citation.start_ms,
            citation.end_ms,
            citation.timing_source,
        )
        for citation in (historical, current)
    ] == [
        (
            MEETING_ID,
            original_revision.id,
            original_segment.id,
            imported_text,
            250,
            750,
            "provider",
        ),
        (MEETING_ID, native_revision.id, native_segment.id, native_text, 1250, 1750, "provider"),
    ]
    if not include_audio:
        assert original_asset in mixed.audio_assets
        assert not (data / original_asset.relative_path).exists()
        assert (historical.status, historical.audio_path) == ("missing", None)

    assert current.status == "current"
    if not include_audio:
        assert native_asset.id != original_asset.id
    assert current.audio_path is not None
    assert current.audio_path.is_relative_to(data)
    assert current.audio_path == data / native_asset.relative_path
    assert native_asset.status == "available"
    payload = current.audio_path.read_bytes()
    assert len(payload) == native_asset.size_bytes == native.audio.stat().st_size
    assert hashlib.sha256(payload).hexdigest() == native_asset.sha256 == native.audio_sha256
    if include_audio:
        assert mixed.audio_assets == (original_asset,)
        assert native_link.asset_id == original_link.asset_id
        assert (historical.status, historical.audio_path) == ("historical", current.audio_path)
