"""Immutable catalog values; source timing and request speaker scopes stay explicit."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Literal


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MeetingStatus(StrEnum):
    RECORDING = "recording"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    DELETING = "deleting"


@dataclass(frozen=True, slots=True)
class Meeting:
    id: str
    title: str = ""
    legacy_session_id: str | None = None
    notes: str = ""
    started_at: str | None = None
    completed_at: str | None = None
    duration_ms: int | None = None
    paused_ms: int = 0
    status: MeetingStatus = MeetingStatus.PROCESSING
    active_revision_id: str | None = None
    row_version: int = 1
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)


@dataclass(frozen=True, slots=True)
class AudioAsset:
    id: str
    meeting_id: str
    relative_path: str
    size_bytes: int
    sha256: str
    codec: str
    sample_rate: int
    channels: int
    duration_ms: int
    status: str = "available"


@dataclass(frozen=True, slots=True)
class RevisionAudioAsset:
    meeting_id: str
    revision_id: str
    asset_id: str
    ordinal: int
    source_file: str


@dataclass(frozen=True, slots=True)
class TranscriptRevision:
    id: str
    meeting_id: str
    revision_number: int
    raw_text: str
    provider: str
    model: str
    origin: str
    content_hash: str
    status: str = "complete"
    presentation_text: str | None = None
    created_at: str = field(default_factory=_utc_now)


@dataclass(frozen=True, slots=True)
class Segment:
    id: str
    revision_id: str
    ordinal: int
    text: str
    timing_source: str = "absent"
    start_ms: int | None = None
    end_ms: int | None = None
    speaker_key: str | None = None


@dataclass(frozen=True, slots=True)
class IngestSource:
    id: str
    origin_path: str
    origin_fingerprint: str
    meeting_id: str
    revision_id: str | None = None


@dataclass(frozen=True, slots=True)
class PendingOperation:
    id: str
    kind: str
    phase: str
    meeting_id: str | None = None
    staging_path: str | None = None
    destination_path: str | None = None
    payload_json: str = "{}"


@dataclass(frozen=True, slots=True)
class MeetingPatch:
    """Omitted fields preserve their value; only user-authored metadata is editable."""

    title: str | None = None
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class Participant:
    id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class MeetingParticipant:
    meeting_id: str
    participant_id: str
    role: str | None = None


@dataclass(frozen=True, slots=True)
class SpeakerAssignment:
    meeting_id: str
    revision_id: str
    speaker_key: str
    participant_id: str | None


@dataclass(frozen=True, slots=True)
class MeetingDetail:
    meeting: Meeting
    audio_assets: tuple[AudioAsset, ...] = ()
    revisions: tuple[TranscriptRevision, ...] = ()
    segments: tuple[Segment, ...] = ()
    revision_audio_assets: tuple[RevisionAudioAsset, ...] = ()
    warnings: tuple[object, ...] = ()
    participants: tuple[Participant, ...] = ()
    participant_links: tuple[MeetingParticipant, ...] = ()
    speaker_assignments: tuple[SpeakerAssignment, ...] = ()


@dataclass(frozen=True, slots=True)
class SuppressionSnapshot:
    suppressed_meeting_ids: tuple[str, ...]
    fingerprint: str


@dataclass(frozen=True, slots=True)
class DeletionResult:
    status: str
    meeting_id: str | None = None
    reason: str = ""
    warnings: tuple[object, ...] = ()
    error_category: str | None = None


@dataclass(frozen=True, slots=True)
class SettingsDeletionResult(DeletionResult):
    pending_roots: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class ReindexReport:
    indexed_meetings: int = 0
    indexed_segments: int = 0
    warnings: tuple[object, ...] = ()


@dataclass(frozen=True, slots=True)
class MeetingQuery:
    text: str = ""
    from_utc: str | None = None
    to_utc: str | None = None
    statuses: tuple[MeetingStatus, ...] = ()
    participant_id: str | None = None
    limit: int = 50
    cursor: str | None = None
    include_partial: bool = False
    meeting_id: str | None = None


@dataclass(frozen=True, slots=True)
class SearchQuery:
    text: str = ""
    from_utc: str | None = None
    to_utc: str | None = None
    statuses: tuple[MeetingStatus, ...] = ()
    participant_id: str | None = None
    limit: int = 50
    cursor: str | None = None
    include_partial: bool = False
    meeting_id: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceQuery:
    purpose: Literal["match", "summary"] = "match"
    terms: tuple[str, ...] = ()
    meeting_ids: tuple[str, ...] = ()
    whole_library: bool = False
    from_utc: str | None = None
    to_utc: str | None = None
    statuses: tuple[MeetingStatus, ...] = ()
    participant_id: str | None = None
    include_partial: bool = False
    per_meeting: int = 6
    total: int = 24
    evidence_chars: int = 24_000
    revision_id: str | None = None
    after_ordinal: int | None = None


@dataclass(frozen=True, slots=True)
class EvidenceBlock:
    meeting_id: str
    revision_id: str
    segment_id: str
    text: str
    content_hash: str
    ordinal: int
    start_ms: int | None
    end_ms: int | None
    timing_source: str
    partial: bool
    rank: float | None


@dataclass(frozen=True, slots=True)
class EvidenceSnapshot:
    query: EvidenceQuery
    blocks: tuple[EvidenceBlock, ...] = ()
    truncated: bool = False
    degraded: bool = False
    next_ordinal: int | None = None
    revision_id: str | None = None


@dataclass(frozen=True, slots=True)
class MeetingSummary:
    meeting: Meeting
    audio_available: bool = False
    partial: bool = False


@dataclass(frozen=True, slots=True)
class MeetingPage:
    items: tuple[MeetingSummary, ...] = ()
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    meeting_id: str
    revision_id: str
    segment_id: str
    snippet: str
    title: str = ""
    started_at: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    timing_source: str = "absent"
    partial: bool = False


@dataclass(frozen=True, slots=True)
class SearchPage:
    items: tuple[SearchHit, ...] = ()
    next_cursor: str | None = None
    degraded: bool = False


@dataclass(frozen=True, slots=True)
class SearchCapabilities:
    fts_available: bool
    warnings: tuple[object, ...] = ()


@dataclass(frozen=True, slots=True)
class CitationTarget:
    meeting_id: str
    revision_id: str
    segment_id: str
    title: str = ""
    started_at: str | None = None
    text: str = ""
    speaker: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    timing_source: str = "absent"
    audio_path: Path | None = None
    status: str = "current"


@dataclass(frozen=True, slots=True)
class Citation:
    meeting_id: str
    revision_id: str
    segment_id: str
    quote: str | None = None
    start_char: int | None = None
    end_char: int | None = None
