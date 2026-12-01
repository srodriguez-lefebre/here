"""Short explicit catalog transactions over one operation-owned connection."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeVar
from uuid import uuid4

from here.memory.database import IntegrityFailure, LibraryConnection, storage_error
from here.memory.models import (
    AudioAsset,
    Citation,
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
from here.memory.portable_package import _SHA256, _is_uuid

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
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


@dataclass(frozen=True, slots=True, kw_only=True)
class _PortableClaimCitation(Citation):
    ordinal: int


@dataclass(frozen=True, slots=True)
class _PortableClaim:
    id: str
    ordinal: int
    kind: str
    text: str
    owner_text: str | None
    due_text: str | None
    uncertainty: bool
    citations: tuple[_PortableClaimCitation, ...]


@dataclass(frozen=True, slots=True)
class _PortableAnswerCoverage:
    segments: int
    meetings: int
    truncated: bool
    degraded: bool


_PortableSourceInventory = tuple[tuple[str, str, str], ...]

# Imported scopes contain one boolean: whether the original question was present.
_PORTABLE_ANSWER_SCOPE_KEY = "portable_v1"
_PORTABLE_ANSWER_FIELDS = """
    id, mode, coverage_json, source_inventory_json,
    CASE
        WHEN json_type(scope_json,'$.portable_v1')='false' THEN NULL
        WHEN question='' AND json_type(scope_json,'$.meeting_id') IS NOT NULL THEN NULL
        ELSE question
    END AS question
"""


@dataclass(frozen=True, slots=True)
class _PortableAnswer:
    """The allowlisted format-1 answer document detached from storage."""

    id: str
    question: str | None
    mode: Literal["local", "provider"]
    coverage: _PortableAnswerCoverage
    source_inventory: _PortableSourceInventory
    claims: tuple[_PortableClaim, ...]


@dataclass(frozen=True, slots=True)
class _PortableExportRows:
    meetings: tuple[_PortableMeetingRows, ...]
    answers: tuple[_PortableAnswer, ...] = ()
    omitted_answer_ids: tuple[str, ...] = ()


def _citation_matches_text(citation: Citation, text: str) -> bool:
    """Match M3 citation coordinates against the original Unicode segment."""
    start, end, quote = citation.start_char, citation.end_char, citation.quote
    if quote is not None and (not isinstance(quote, str) or not quote):
        return False
    if start is None and end is None:
        return quote is None or quote in text
    return (
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(text)
        and (quote is None or quote == text[start:end])
    )


def _portable_source_inventory(document: object) -> _PortableSourceInventory | None:
    if (
        not isinstance(document, list)
        or not document
        or any(
            not isinstance(item, list)
            or len(item) != 3
            or any(not isinstance(value, str) for value in item)
            or not _is_uuid(item[0])
            or not _is_uuid(item[1])
            or _SHA256.fullmatch(item[2]) is None
            for item in document
        )
    ):
        return None
    inventory = tuple((meeting, revision, digest) for meeting, revision, digest in document)
    return inventory if inventory == tuple(sorted(set(inventory))) else None


def _portable_answer_coverage(document: object) -> _PortableAnswerCoverage | None:
    if not isinstance(document, dict):
        return None
    segments, meetings = document.get("segments"), document.get("meetings")
    truncated, degraded = document.get("truncated"), document.get("degraded")
    if (
        type(segments) is not int
        or type(meetings) is not int
        or segments < 0
        or meetings < 0
        or type(truncated) is not bool
        or type(degraded) is not bool
    ):
        return None
    return _PortableAnswerCoverage(segments, meetings, truncated, degraded)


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

    def _insert(self, table: str, value: DataclassInstance) -> None:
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

    def portable_answer_rows(
        self, ids: tuple[str, ...], suppressed: frozenset[str]
    ) -> tuple[tuple[_PortableAnswer, ...], tuple[str, ...]]:
        """Project the eligible answer documents and ID-only omissions in the R50 view."""
        if not self.connection.in_transaction:
            raise IntegrityFailure("Portable answers require an explicit read transaction")
        if (
            self.library.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='answers'"
            ).fetchone()
            is None
        ):
            return (), ()

        answers = []
        omitted = []
        selected = set(ids)
        rows = self.library.execute(
            f"""
            SELECT {_PORTABLE_ANSWER_FIELDS}
            FROM answers
            WHERE status IN ('completed','historical') AND EXISTS (
                SELECT 1 FROM json_each(answers.source_inventory_json) AS source
                WHERE CASE WHEN source.type='array'
                           THEN json_extract(source.value,'$[0]') END
                      IN (SELECT value FROM json_each(?))
            )
            ORDER BY id
            """,
            (json.dumps(ids),),
        )
        for row in rows:
            answer = self._project_portable_answer(row, suppressed)
            if answer is None:
                continue
            if any(meeting not in selected for meeting, _, _ in answer.source_inventory):
                omitted.append(answer.id)
            else:
                answers.append(answer)
        return tuple(answers), tuple(omitted)

    def _project_portable_answer(
        self, row: sqlite3.Row, suppressed: frozenset[str]
    ) -> _PortableAnswer | None:
        identity, question = row["id"], row["question"]
        if (
            not isinstance(identity, str)
            or not _is_uuid(identity)
            or (question is not None and not isinstance(question, str))
        ):
            return None
        try:
            inventory = _portable_source_inventory(json.loads(row["source_inventory_json"]))
            coverage = _portable_answer_coverage(json.loads(row["coverage_json"]))
        except (ValueError, TypeError, RecursionError):
            return None
        if (
            inventory is None
            or coverage is None
            or not self._portable_sources_available(inventory, suppressed)
        ):
            return None
        sources = {(meeting, revision) for meeting, revision, _ in inventory}
        claims = self._portable_answer_claims(identity, sources)
        if not claims:
            return None
        return _PortableAnswer(identity, question, row["mode"], coverage, inventory, claims)

    def portable_answer_status(
        self, answer: _PortableAnswer, suppressed: frozenset[str]
    ) -> Literal["new", "unchanged", "conflict"]:
        """Compare the durable projection, including claim identities and ordinal order."""
        if not self.connection.in_transaction:
            raise IntegrityFailure("Portable answers require an explicit catalog transaction")
        row = self.library.execute(
            f"SELECT status, {_PORTABLE_ANSWER_FIELDS} FROM answers WHERE id=?",
            (answer.id,),
        ).fetchone()
        if row is not None:
            if (
                row["status"] in {"completed", "historical"}
                and self._project_portable_answer(row, suppressed) == answer
            ):
                return "unchanged"
            return "conflict"
        if any(
            self.library.execute("SELECT 1 FROM claims WHERE id=?", (claim.id,)).fetchone()
            for claim in answer.claims
        ):
            return "conflict"
        return "new"

    def portable_answer_evidence_available(
        self, answer: _PortableAnswer, suppressed: frozenset[str]
    ) -> bool:
        self._require_transaction()
        if not self._portable_sources_available(answer.source_inventory, suppressed):
            return False
        for claim in answer.claims:
            for citation in claim.citations:
                row = self.library.execute(
                    "SELECT text FROM segments WHERE revision_id=? AND id=?",
                    (citation.revision_id, citation.segment_id),
                ).fetchone()
                if (
                    row is None
                    or not isinstance(row["text"], str)
                    or not _citation_matches_text(citation, row["text"])
                ):
                    return False
        return True

    def insert_portable_answer(self, answer: _PortableAnswer, created_at: str) -> None:
        """Write the checked display record and its relationships in the owner's transaction."""
        self._require_transaction()
        self.library.execute(
            """
            INSERT INTO answers (
                id,question,mode,prompt_version,schema_version,scope_json,coverage_json,
                source_inventory_json,status,created_at,cache_key
            ) VALUES (?,?,?,'','',?,?,?,'historical',?,'')
            """,
            (
                answer.id,
                answer.question if answer.question is not None else "",
                answer.mode,
                json.dumps({_PORTABLE_ANSWER_SCOPE_KEY: answer.question is not None}),
                json.dumps(asdict(answer.coverage)),
                json.dumps(answer.source_inventory),
                created_at,
            ),
        )
        self.connection.executemany(
            """
            INSERT INTO claims (id,answer_id,kind,text,owner_text,due_text,uncertainty,ordinal)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            [
                (
                    claim.id,
                    answer.id,
                    claim.kind,
                    claim.text,
                    claim.owner_text,
                    claim.due_text,
                    int(claim.uncertainty),
                    claim.ordinal,
                )
                for claim in answer.claims
            ],
        )
        self.connection.executemany(
            """
            INSERT INTO claim_citations (
                claim_id,meeting_id,revision_id,segment_id,quote,start_char,end_char,ordinal
            ) VALUES (?,?,?,?,?,?,?,?)
            """,
            [
                (
                    claim.id,
                    citation.meeting_id,
                    citation.revision_id,
                    citation.segment_id,
                    citation.quote,
                    citation.start_char,
                    citation.end_char,
                    citation.ordinal,
                )
                for claim in answer.claims
                for citation in claim.citations
            ],
        )

    def _portable_sources_available(
        self, inventory: _PortableSourceInventory, suppressed: frozenset[str]
    ) -> bool:
        for meeting_id, revision_id, content_hash in inventory:
            if (
                meeting_id in suppressed
                or self.library.execute(
                    """
                    SELECT 1 FROM transcript_revisions r JOIN meetings m ON m.id=r.meeting_id
                    WHERE m.id=? AND r.id=? AND r.content_hash=? AND m.status!='deleting'
                    """,
                    (meeting_id, revision_id, content_hash),
                ).fetchone()
                is None
            ):
                return False
        return True

    def _portable_answer_claims(
        self, answer_id: str, sources: set[tuple[str, str]]
    ) -> tuple[_PortableClaim, ...] | None:
        claims = []
        rows = self.library.execute(
            """
            SELECT id, ordinal, kind, text, owner_text, due_text, uncertainty
            FROM claims WHERE answer_id=? ORDER BY ordinal
            """,
            (answer_id,),
        )
        for row in rows:
            identity = row["id"]
            if (
                not isinstance(identity, str)
                or not _is_uuid(identity)
                or not isinstance(row["text"], str)
                or type(row["ordinal"]) is not int
                or any(
                    row[field] is not None and not isinstance(row[field], str)
                    for field in ("owner_text", "due_text")
                )
            ):
                return None
            citations = self._portable_claim_citations(identity, sources)
            if not citations:
                return None
            claims.append(
                _PortableClaim(
                    identity,
                    row["ordinal"],
                    row["kind"],
                    row["text"],
                    row["owner_text"],
                    row["due_text"],
                    bool(row["uncertainty"]),
                    citations,
                )
            )
        return tuple(claims)

    def _portable_claim_citations(
        self, claim_id: str, sources: set[tuple[str, str]]
    ) -> tuple[_PortableClaimCitation, ...] | None:
        citations = []
        rows = self.library.execute(
            """
            SELECT c.ordinal, c.meeting_id, c.revision_id, c.segment_id,
                   c.quote, c.start_char, c.end_char, s.text AS segment_text
            FROM claim_citations c
            LEFT JOIN segments s ON s.id=c.segment_id AND s.revision_id=c.revision_id
            WHERE c.claim_id=? ORDER BY c.ordinal
            """,
            (claim_id,),
        )
        for row in rows:
            fields = dict(row)
            segment_text = fields.pop("segment_text")
            citation = _PortableClaimCitation(**fields)
            if (
                (citation.meeting_id, citation.revision_id) not in sources
                or not isinstance(citation.segment_id, str)
                or not _is_uuid(citation.segment_id)
                or type(citation.ordinal) is not int
                or not isinstance(segment_text, str)
                or not _citation_matches_text(citation, segment_text)
            ):
                return None
            citations.append(citation)
        return tuple(citations)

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
