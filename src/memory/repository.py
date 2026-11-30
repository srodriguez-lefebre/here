"""Short explicit catalog transactions over one operation-owned connection."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

from here.memory.database import IntegrityFailure, LibraryConnection, storage_error
from here.memory.models import (
    AudioAsset,
    IngestSource,
    Meeting,
    MeetingDetail,
    MeetingParticipant,
    MeetingStatus,
    Participant,
    PendingOperation,
    RevisionAudioAsset,
    Segment,
    SpeakerAssignment,
    TranscriptRevision,
)

if TYPE_CHECKING:
    from here.memory.portable_import import _PortableImportedMeeting

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class _PortableLifecycleEvent:
    id: str
    meeting_id: str
    kind: str
    occurred_at: str
    recorded_duration_ms: int | None
    payload: str


@dataclass(frozen=True, slots=True)
class _PortableMeetingRows:
    detail: MeetingDetail
    lifecycle_events: tuple[_PortableLifecycleEvent, ...]

    @property
    def meeting(self) -> Meeting:
        return self.detail.meeting

    @property
    def audio_assets(self) -> tuple[AudioAsset, ...]:
        return self.detail.audio_assets


@dataclass(frozen=True, slots=True)
class _PortableExportRows:
    meetings: tuple[_PortableMeetingRows, ...]


class MemoryRepository:
    def __init__(self, library: LibraryConnection) -> None:
        self.library = library
        self.connection = library.connection
        self._writing = False
        self._commit_guard: Callable[[], None] | None = None

    @contextmanager
    def transaction(self) -> Iterator[MemoryRepository]:
        if self.connection.in_transaction or self._writing:
            raise IntegrityFailure("Nested catalog transactions are not supported")
        try:
            self.library.execute("BEGIN IMMEDIATE")
            self._writing = True
            yield self
            if self._commit_guard is not None:
                self._commit_guard()
            self.connection.commit()
        except sqlite3.Error as error:
            self.connection.rollback()
            raise storage_error(error) from error
        except BaseException:
            self.connection.rollback()
            raise
        finally:
            self._commit_guard = None
            self._writing = False

    def _guard_commit(self, check: Callable[[], None]) -> None:
        self._require_transaction()
        self._commit_guard = check

    def _require_transaction(self) -> None:
        if not self._writing or not self.connection.in_transaction:
            raise IntegrityFailure("Catalog mutation requires an explicit transaction")

    def _insert(self, table: str, value: T) -> None:
        self._require_transaction()
        values = asdict(value)
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        self.library.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
        )

    def _get(self, table: str, identity: str, model: type[T]) -> T | None:
        row = self.library.execute(f"SELECT * FROM {table} WHERE id=?", (identity,)).fetchone()
        return model(**dict(row)) if row is not None else None

    def insert_meeting(self, meeting: Meeting) -> None:
        self._insert("meetings", meeting)

    def get_meeting(self, meeting_id: str) -> Meeting | None:
        meeting = self._get("meetings", meeting_id, Meeting)
        if meeting is None:
            return None
        values = asdict(meeting)
        values["status"] = MeetingStatus(meeting.status)
        return Meeting(**values)

    def get_meeting_by_legacy_id(self, legacy_id: str) -> Meeting | None:
        row = self.library.execute(
            "SELECT id FROM meetings WHERE legacy_session_id=? ORDER BY created_at, id LIMIT 1",
            (legacy_id,),
        ).fetchone()
        return self.get_meeting(row[0]) if row is not None else None

    def insert_audio_asset(self, asset: AudioAsset) -> None:
        self._insert("audio_assets", asset)

    def get_audio_asset(self, asset_id: str) -> AudioAsset | None:
        return self._get("audio_assets", asset_id, AudioAsset)

    def insert_revision(self, revision: TranscriptRevision) -> None:
        self._insert("transcript_revisions", revision)

    def insert_revision_audio_asset(self, link: RevisionAudioAsset) -> None:
        self._insert("revision_audio_assets", link)

    def get_revision_audio_assets(self, revision_id: str) -> tuple[RevisionAudioAsset, ...]:
        rows = self.library.execute(
            "SELECT * FROM revision_audio_assets WHERE revision_id=? ORDER BY ordinal",
            (revision_id,),
        )
        return tuple(RevisionAudioAsset(**dict(row)) for row in rows)

    def get_revision(self, revision_id: str) -> TranscriptRevision | None:
        return self._get("transcript_revisions", revision_id, TranscriptRevision)

    def insert_segments(self, segments: Sequence[Segment]) -> None:
        for segment in segments:
            self._insert("segments", segment)

    def get_segments(self, revision_id: str) -> tuple[Segment, ...]:
        rows = self.library.execute(
            "SELECT * FROM segments WHERE revision_id=? ORDER BY ordinal", (revision_id,)
        )
        return tuple(Segment(**dict(row)) for row in rows)

    def meeting_detail(self, meeting: Meeting, warnings: tuple[object, ...] = ()) -> MeetingDetail:
        meeting_id = meeting.id
        revisions = tuple(
            TranscriptRevision(**dict(row))
            for row in self.library.execute(
                "SELECT * FROM transcript_revisions WHERE meeting_id=? ORDER BY revision_number",
                (meeting_id,),
            )
        )
        return MeetingDetail(
            meeting,
            tuple(
                AudioAsset(**dict(row))
                for row in self.library.execute(
                    "SELECT * FROM audio_assets WHERE meeting_id=? ORDER BY id", (meeting_id,)
                )
            ),
            revisions,
            tuple(segment for revision in revisions for segment in self.get_segments(revision.id)),
            tuple(
                link
                for revision in revisions
                for link in self.get_revision_audio_assets(revision.id)
            ),
            warnings,
            tuple(
                Participant(**dict(row))
                for row in self.library.execute(
                    "SELECT p.* FROM participants p JOIN meeting_participants l "
                    "ON p.id=l.participant_id WHERE l.meeting_id=? ORDER BY p.id",
                    (meeting_id,),
                )
            ),
            tuple(
                MeetingParticipant(**dict(row))
                for row in self.library.execute(
                    "SELECT * FROM meeting_participants WHERE meeting_id=? ORDER BY participant_id",
                    (meeting_id,),
                )
            ),
            tuple(
                SpeakerAssignment(**dict(row))
                for row in self.library.execute(
                    "SELECT * FROM speaker_assignments WHERE meeting_id=? "
                    "ORDER BY revision_id,speaker_key",
                    (meeting_id,),
                )
            ),
        )

    def portable_export_rows(self, ids: tuple[str, ...]) -> _PortableExportRows:
        """Detach the complete ordered state of each existing selection for revalidation."""
        if not self.connection.in_transaction:
            raise IntegrityFailure("Portable snapshot requires an explicit read transaction")
        meetings = []
        for meeting_id in sorted(ids):
            meeting = self.get_meeting(meeting_id)
            if meeting is None:
                continue
            events = tuple(
                _PortableLifecycleEvent(**dict(row))
                for row in self.library.execute(
                    "SELECT id,meeting_id,kind,occurred_at,recorded_duration_ms,payload "
                    "FROM lifecycle_events WHERE meeting_id=? ORDER BY occurred_at,id",
                    (meeting_id,),
                )
            )
            meetings.append(_PortableMeetingRows(self.meeting_detail(meeting), events))
        return _PortableExportRows(tuple(meetings))

    def insert_portable_meeting(
        self, bundle: _PortableImportedMeeting, source: IngestSource
    ) -> None:
        """Insert validated local history within the caller's existing publication transaction."""
        self._require_transaction()
        detail = bundle.detail
        meeting = detail.meeting
        if source.meeting_id != meeting.id or source.revision_id is not None:
            raise IntegrityFailure("Portable source must refer to the whole meeting")
        if any(
            revision.meeting_id != meeting.id or revision.origin != source.origin_path
            for revision in detail.revisions
        ):
            raise IntegrityFailure("Portable revisions must use the meeting's local source")
        if any(event.meeting_id != meeting.id for event in bundle.lifecycle_events):
            raise IntegrityFailure("Portable lifecycle event belongs to another meeting")

        # The meeting and its active revision refer to one another through immediate FKs.
        self.insert_meeting(replace(meeting, active_revision_id=None))
        for revision in detail.revisions:
            self.insert_revision(revision)
        self.insert_segments(detail.segments)
        for asset in detail.audio_assets:
            self.insert_audio_asset(asset)
        for link in detail.revision_audio_assets:
            self.insert_revision_audio_asset(link)

        for participant in detail.participants:
            existing = self.get_participant(participant.id)
            if existing is None:
                self.insert_participant(participant)
            elif existing != participant:
                raise IntegrityFailure("Portable participant identity conflicts with the library")
        for participant_link in detail.participant_links:
            self._insert("meeting_participants", participant_link)
        for assignment in detail.speaker_assignments:
            self._insert("speaker_assignments", assignment)
        for event in bundle.lifecycle_events:
            self._insert("lifecycle_events", event)
        self.insert_ingest_source(source)
        if meeting.active_revision_id is not None:
            self.library.execute(
                "UPDATE meetings SET active_revision_id=? WHERE id=?",
                (meeting.active_revision_id, meeting.id),
            )

    def activate_revision(self, meeting_id: str, revision_id: str) -> None:
        self._require_transaction()
        revision = self.get_revision(revision_id)
        if revision is None or revision.meeting_id != meeting_id:
            raise IntegrityFailure("Active revision must belong to its meeting")
        result = self.library.execute(
            "UPDATE meetings SET active_revision_id=?, row_version=row_version+1 WHERE id=?",
            (revision_id, meeting_id),
        )
        if result.rowcount != 1:
            raise IntegrityFailure("Cannot activate a revision of a missing meeting")
        self.library.execute(
            """
            UPDATE answers SET status='historical'
            WHERE status='completed' AND EXISTS (
                SELECT 1 FROM json_each(answers.source_inventory_json) AS source
                WHERE json_extract(source.value,'$[0]')=?
                  AND json_extract(source.value,'$[1]')!=?
            )
            """,
            (meeting_id, revision_id),
        )

    def purge_derived_answers(self, meeting_id: str) -> None:
        self._require_transaction()
        self.library.execute(
            """
            DELETE FROM answers WHERE EXISTS (
                SELECT 1 FROM json_each(answers.source_inventory_json) AS source
                WHERE json_extract(source.value,'$[0]')=?
            ) OR id IN (
                SELECT claims.answer_id FROM claims
                JOIN claim_citations ON claim_citations.claim_id=claims.id
                WHERE claim_citations.meeting_id=?
            )
            """,
            (meeting_id, meeting_id),
        )

    def insert_ingest_source(self, source: IngestSource) -> None:
        self._insert("ingest_sources", source)

    def get_ingest_source(self, origin_path: str, fingerprint: str) -> IngestSource | None:
        row = self.library.execute(
            "SELECT * FROM ingest_sources WHERE origin_path=? AND origin_fingerprint=?",
            (origin_path, fingerprint),
        ).fetchone()
        return IngestSource(**dict(row)) if row is not None else None

    def insert_pending_operation(self, operation: PendingOperation) -> None:
        self._insert("pending_operations", operation)

    def get_pending_operation(self, operation_id: str) -> PendingOperation | None:
        return self._get("pending_operations", operation_id, PendingOperation)

    def transition_pending_operation(self, operation_id: str, phase: str) -> None:
        self._require_transaction()
        if phase not in ("complete", "reverted"):
            raise IntegrityFailure("Invalid operation transition")
        result = self.library.execute(
            "UPDATE pending_operations SET phase=? WHERE id=? AND phase='prepared'",
            (phase, operation_id),
        )
        if result.rowcount != 1:
            raise IntegrityFailure("Only prepared operations can transition")

    def insert_participant(self, participant: Participant) -> None:
        self._insert("participants", participant)

    def purge_meeting(self, meeting_id: str) -> None:
        """Remove core rows after trusted derived purgers have used their relationships."""
        self._require_transaction()
        self.library.execute(
            "UPDATE meetings SET active_revision_id=NULL WHERE id=?", (meeting_id,)
        )
        for table in ("speaker_assignments", "revision_audio_assets", "ingest_sources"):
            self.library.execute(f"DELETE FROM {table} WHERE meeting_id=?", (meeting_id,))
        self.library.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
        # Publication payloads can contain derived content in future formats. A
        # minimal delete control row is the only per-meeting journal retained.
        self.library.execute(
            "DELETE FROM pending_operations WHERE meeting_id=? AND kind!='delete'", (meeting_id,)
        )

    def get_participant(self, participant_id: str) -> Participant | None:
        return self._get("participants", participant_id, Participant)

    def record_event(
        self, meeting_id: str, kind: str, occurred_at: str, payload: dict[str, object]
    ) -> None:
        """Keep event payloads bounded and independent of user/provider text."""
        self._require_transaction()
        meeting = self.get_meeting(meeting_id)
        if meeting is None:
            raise IntegrityFailure("Lifecycle event requires an existing meeting")
        if kind not in {
            "status_changed",
            "metadata_updated",
            "participant_linked",
            "speaker_assigned",
        }:
            raise IntegrityFailure("Unknown lifecycle event kind")
        if set(payload) - {"from", "to", "fields"}:
            raise IntegrityFailure("Unknown lifecycle event payload field")
        for name in ("from", "to"):
            value = payload.get(name)
            if value is not None:
                if not isinstance(value, str):
                    raise IntegrityFailure("Invalid lifecycle event status")
                try:
                    MeetingStatus(value)
                except (TypeError, ValueError) as exc:
                    raise IntegrityFailure("Invalid lifecycle event status") from exc
        if "fields" in payload:
            fields = payload["fields"]
            if not isinstance(fields, list) or any(
                not isinstance(value, str) or value not in {"title", "notes"} for value in fields
            ):
                raise IntegrityFailure("Invalid lifecycle event edited fields")
        self.library.execute(
            "INSERT INTO lifecycle_events VALUES (?,?,?,?,?,?)",
            (str(uuid4()), meeting_id, kind, occurred_at, meeting.duration_ms, json.dumps(payload)),
        )
