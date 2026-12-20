from __future__ import annotations

import re
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Concatenate, ParamSpec, cast
from uuid import UUID, uuid4

import soundfile as sf
from here import logging_setup
from here.application.contracts import LivePipeline
from here.audio.mix import materialize_normalized_session
from here.config import paths
from here.config.paths import get_data_dir
from here.config.settings import get_settings, require_provider_key, settings_operation
from here.memory.artifacts import (
    file_hash,
    publication_hashes,
    read_pending_intent,
    validate_pending_evidence,
    write_durable_json,
)
from here.memory.database import LibraryError
from here.memory.native_originals import NativeRetry
from here.memory.service import Conflict, IngestResult, MemoryService, OwnershipBusy
from here.output.metadata import (
    CaptureSourceMetadata,
    ChunkMetadata,
    ChunkMetadataDocument,
    ErrorMetadata,
    ErrorMetadataDocument,
    SessionEventMetadata,
    SessionEventMetadataDocument,
    SessionMetadata,
    SourceMetadata,
    build_session_metadata,
    capture_metadata,
    source_metadata,
)
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import (
    UnsafeSessionPath,
    session_artifact_path,
    staged_artifact_path,
    write_artifact_text,
)
from here.output.session_writer import (
    AUDIO_FILE,
    CHUNKS_FILE,
    ERRORS_FILE,
    EVENTS_FILE,
    METADATA_FILE,
    SessionArtifactPaths,
    create_session_dir,
    read_session_metadata,
    validate_session_artifacts,
    write_session_artifacts,
)
from here.recording.models import CaptureFailed, RecordedAudioSource, RecordingSession
from here.transcriber import transcribe_recording_session
from here.transcription.client import TranscriptionResult
from loguru import logger


class ProcessingCancelled(RuntimeError):
    def __init__(self, session_dir: Path) -> None:
        super().__init__("Processing cancelled; recoverable audio was preserved")
        self.session_dir = session_dir


class SessionProcessingFailed(RuntimeError):
    def __init__(self, message: str, session_dir: Path, *, recoverable: bool) -> None:
        super().__init__(message)
        self.session_dir = session_dir
        self.recoverable = recoverable


_OFFLINE_MODELS = {"audio_only": "none", "local": "whisper.cpp"}


def _confirmed_draft(session: RecordingSession) -> str | None:
    journal = getattr(session, "journal", None)
    if journal is None:
        return None
    path = session_artifact_path(journal.directory, "transcript.partial.txt")
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


class TranscriptionFailure(RuntimeError):
    def __init__(
        self,
        *,
        chunks: list[ChunkMetadata],
        errors: list[ErrorMetadata],
        live_pipeline_attempted: bool,
        fallback_used: bool,
    ) -> None:
        super().__init__("Transcription failed")
        self.chunks = chunks
        self.errors = errors
        self.live_pipeline_attempted = live_pipeline_attempted
        self.fallback_used = fallback_used


@dataclass(slots=True)
class TranscriptionOutcome:
    result: TranscriptionResult | None
    live_pipeline_attempted: bool
    live_pipeline_used: bool
    fallback_used: bool
    errors: list[ErrorMetadata]


def error_metadata(stage: str, exc: BaseException, *, retryable: bool = True) -> ErrorMetadata:
    cause = exc.__cause__ or exc.__context__
    return ErrorMetadata(
        stage=stage,
        type=type(exc).__name__,
        message=str(exc),
        cause_type=type(cause).__name__ if cause is not None else None,
        cause_message=str(cause) if cause is not None else None,
        retryable=retryable,
        occurred_at=datetime.now().astimezone(),
    )


def session_from_audio_file(audio_path: Path) -> RecordingSession:
    info = sf.info(audio_path)
    return RecordingSession(
        sources=[
            RecordedAudioSource(
                path=audio_path,
                sample_rate=info.samplerate,
                channels=info.channels,
                frames=info.frames,
                label=audio_path.stem,
                device_name=audio_path.name,
            )
        ]
    )


def session_audio_path(session_dir: Path, audio_file: str) -> Path:
    """Only persisted local filenames may select audio during recovery."""
    return session_artifact_path(session_dir, audio_file)


def _is_canonical_capture_id(capture_id: str) -> bool:
    """An optional session identity may locate a journal only as a canonical UUID."""
    try:
        identity = UUID(capture_id)
    except ValueError:
        return False
    return str(identity) == capture_id


def _check_capture_owner(root: Path, identity: str | None) -> None:
    if identity is None or not _is_canonical_capture_id(identity):
        return
    from here.recording.journal import CaptureJournal

    path = CaptureJournal.owner_path(root, identity)
    if path.exists():
        try:
            lease = FileLease(path, timeout=0, create=False)
        except LeaseBusy as exc:
            raise OwnershipBusy(str(exc)) from exc
        lease.close()


def _validated_recovery_source(
    audio_path: Path, expected: SourceMetadata | None = None
) -> RecordedAudioSource:
    info = sf.info(audio_path)
    if info.samplerate <= 0 or info.channels <= 0 or info.frames < 0:
        raise ValueError(f"Invalid recovery audio geometry: {audio_path.name}")
    if expected is not None and (info.samplerate, info.channels, info.frames) != (
        expected.sample_rate,
        expected.channels,
        expected.frames,
    ):
        raise ValueError(
            f"Recovery audio geometry disagrees with session metadata: {audio_path.name}"
        )
    return RecordedAudioSource(
        path=audio_path,
        sample_rate=info.samplerate,
        channels=info.channels,
        frames=info.frames,
        label=expected.label if expected is not None else audio_path.stem,
        device_name=expected.device_name if expected is not None else audio_path.name,
    )


def _declared_recovery_source(
    audio_path: Path, sources: list[RecordedAudioSource]
) -> RecordedAudioSource | None:
    """Match a guarded recovery path to the same file as a validated capture source."""
    # Windows Path equality folds case even in case-sensitive directories.
    return next(
        (
            source
            for source in sources
            if source.path == audio_path and audio_path.samefile(source.path)
        ),
        None,
    )


def _cleanup_capture_after_commit(cleanup: Callable[[], None], session_dir: Path) -> None:
    """Remove capture files after completed metadata commits, retaining cleanup failures.

    Only file/journal cleanup belongs here; live/native worker closure stays strict.
    Journal validation may reject residual paths or unreadable media before removal.
    """
    try:
        cleanup()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning(
            "Session metadata committed at {}; capture file cleanup failed; "
            "remaining capture files retained: {}",
            session_dir,
            exc,
        )


def _load_chunk_metadata(session_dir: Path) -> list[ChunkMetadata]:
    chunks_path = session_dir / CHUNKS_FILE
    if not chunks_path.exists():
        return []
    return ChunkMetadataDocument.model_validate_json(chunks_path.read_text(encoding="utf-8")).chunks


def _load_error_metadata(session_dir: Path) -> list[ErrorMetadata]:
    errors_path = session_dir / ERRORS_FILE
    if not errors_path.exists():
        return []
    return ErrorMetadataDocument.model_validate_json(errors_path.read_text(encoding="utf-8")).errors


def _cleanup_replaced_audio(
    session_dir: Path,
    previous: SessionMetadata | None,
    *,
    input_path: Path,
    current_audio: str,
) -> None:
    """Best-effort removal of one known derived file after final publication."""
    if previous is None or previous.recoverable_audio is None:
        return
    name = previous.recoverable_audio
    if re.fullmatch(r"audio(?:_[0-9a-f]{32})?\.wav", name) is None:
        logger.warning("Previous recoverable audio has an unknown name; retained: {}", name)
        return
    try:
        current = read_session_metadata(session_dir)
        if (
            current is None
            or current.status not in {"completed", "failed"}
            or current.session_id != previous.session_id
            or current.meeting_id != previous.meeting_id
            or current.recoverable_audio != current_audio
        ):
            raise ValueError("Final session metadata could not be confirmed")
        references = [*current.output_files, current_audio]
        references.extend(
            item.audio_file
            for item in (*previous.capture_sources, *current.capture_sources)
            if item.audio_file
        )
        protected = {
            input_path.absolute(),
            *((session_dir / item).absolute() for item in references),
        }
        candidate = session_artifact_path(session_dir, name)
        if candidate.absolute() in protected:
            return
        candidate.unlink(missing_ok=True)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning(
            "Session metadata committed; replaced audio retained because cleanup failed: {}: {}",
            name,
            exc,
        )


@dataclass(frozen=True, slots=True)
class _RetrySelection:
    session_dir: Path
    meeting_id: str
    capture_id: str | None


_retry_selection: ContextVar[_RetrySelection | None] = ContextVar(
    "here_retry_selection", default=None
)


@contextmanager
def selected_retry(session_dir: Path, meeting_id: str, capture_id: str | None) -> Iterator[None]:
    """Bind explicit CLI recovery authority to the controller's copied worker context."""
    token = _retry_selection.set(_RetrySelection(session_dir.absolute(), meeting_id, capture_id))
    try:
        yield
    finally:
        _retry_selection.reset(token)


_offline_recovery: ContextVar[bool] = ContextVar("here_offline_recovery", default=False)


@contextmanager
def offline_recovery() -> Iterator[None]:
    """Carry the local-only choice across asynchronous GUI recovery."""
    token = _offline_recovery.set(True)
    try:
        yield
    finally:
        _offline_recovery.reset(token)


def current_retry_selection() -> _RetrySelection | None:
    return _retry_selection.get()


P = ParamSpec("P")


def _catalog_producer(
    method: Callable[Concatenate[SessionProcessor, P], SessionArtifactPaths],
) -> Callable[Concatenate[SessionProcessor, P], SessionArtifactPaths]:
    """All application producers publish locally after compatibility artifacts commit."""

    @wraps(method)
    def publish(self: SessionProcessor, *args: P.args, **kwargs: P.kwargs) -> SessionArtifactPaths:
        self._catalog_result = None
        self._publication_id = str(uuid4())
        expected = None
        meeting_id = None
        selection = current_retry_selection() if method.__name__ == "retry" else None
        if selection is None and method.__name__ in {"retry", "transcribe_audio_path"}:
            path = cast(
                Path,
                args[0]
                if args
                else kwargs["session_dir" if method.__name__ == "retry" else "audio_path"],
            )
            directory = path if method.__name__ == "retry" else path.parent
            metadata = read_session_metadata(directory)
            meeting_id = metadata.meeting_id if metadata else None
            # A rejected recovery preflight must not create or mutate a catalog.
            # WAL readers can inspect an existing active revision while another
            # operation holds BEGIN IMMEDIATE; they do not need a write reservation.
            catalog_root = self._memory.data_dir if self._memory else get_data_dir()
            if (catalog_root / "library.sqlite3").exists():
                try:
                    parent = self._memory_service().retry_parent(directory, meeting_id)
                    if parent:
                        meeting_id, expected = parent
                except (LibraryError, OSError):
                    pass
            self._retry_meeting_id = meeting_id
            self._retry_revision = expected
        leases = ExitStack()
        try:
            if selection is not None:
                directory = cast(Path, args[0] if args else kwargs["session_dir"])
                self._retain_selected_retry(directory, selection, leases)
            artifacts = method(self, *args, **kwargs)
        except (SessionProcessingFailed, ProcessingCancelled) as exc:
            result = self.publish_memory(
                exc.session_dir,
                revision_of=self._retry_revision,
                status_only=bool(self._retry_revision and self._retry_meeting_id),
            )
            self._remember_catalog_result(exc.session_dir, result)
            raise
        else:
            if method.__name__ == "persist_capture_failure" and self._defer_capture_publication:
                return artifacts
            result = self.publish_memory(artifacts.session_dir, revision_of=self._retry_revision)
            self._remember_catalog_result(artifacts.session_dir, result)
            return artifacts
        finally:
            try:
                self._release_processing()
            finally:
                leases.close()
            self._retry_meeting_id = None
            self._retry_revision = None
            self._publication_id = None
            self._source_kind = "session"
            self._native_retry = None

    return publish


class SessionProcessor:
    """Owns recoverable persistence, live fallback, retries and session reprocessing."""

    def __init__(
        self,
        *,
        transcribe: Callable[..., TranscriptionResult] = transcribe_recording_session,
        retry_delays: Sequence[float] = (0.5, 1.0),
        sleeper: Callable[[float], None] = time.sleep,
        normalize: Callable[..., RecordingSession] | None = None,
        clock: Callable[[], datetime] | None = None,
        memory_service: MemoryService | None = None,
    ) -> None:
        self._normalize = normalize
        self._clock = clock or (lambda: datetime.now().astimezone())
        self._transcribe = transcribe
        self._retry_delays = tuple(retry_delays)
        self._sleeper = sleeper
        self._memory = memory_service
        self._owned_processing_id: str | None = None
        self._retry_meeting_id: str | None = None
        self._retry_revision: str | None = None
        self._publication_id: str | None = None
        self._source_kind = "session"
        self._catalog_result: tuple[Path, str, IngestResult] | None = None
        self._defer_capture_publication = False
        self._native_retry: NativeRetry | None = None
        self._pending_capture_origin: Callable[[], None] | None = None

    @contextmanager
    def _capture_failure_publication(self) -> Iterator[None]:
        """Let the controller seal its accepted cancellation before the first ingest."""
        previous = self._defer_capture_publication
        self._defer_capture_publication = True
        try:
            yield
        finally:
            self._defer_capture_publication = previous

    def _seal_publication(self, staged_metadata: Path, metadata: SessionMetadata) -> None:
        if metadata.status == "pending":
            return
        directory = staged_metadata.parent
        publication_id = self._publication_id
        revision_of, source_kind = self._retry_revision, self._source_kind
        status_only = bool(revision_of and metadata.status in {"failed", "cancelled"})
        if publication_id is None:
            # The capture-failure decorator has returned, but the controller's
            # locked cancellation cutover still belongs to the sealed operation.
            pending = read_pending_intent(directory, metadata.meeting_id)
            publication_id = pending.publication_id
            revision_of, source_kind = pending.revision_of, pending.source_kind
            status_only = pending.intent == "status"
        if publication_id is None:
            raise ValueError("Final output has no publication operation")
        hashes = publication_hashes(directory, metadata, staged_metadata=staged_metadata)
        if status_only and revision_of is not None and metadata.meeting_id is not None:
            hashes = self._seal_native_retry(
                staged_metadata, metadata, publication_id, revision_of, hashes
            )
        self._write_publication_intent(
            directory,
            metadata.meeting_id,
            revision_of,
            publication_id,
            source_kind,
            status_only=status_only,
            hashes=hashes,
        )

    def _prepare_native_retry(self, directory: Path) -> None:
        if self._retry_meeting_id is None or self._retry_revision is None:
            return
        from here.application.migration import native_retry_custody

        memory = self._memory_service()
        try:
            self._native_retry = memory._prepare_native_retry(
                directory,
                self._retry_meeting_id,
                self._retry_revision,
                native_retry_custody(memory, self._retry_meeting_id),
            )
        except (LibraryError, OSError, ValueError):
            # Compatibility retry remains available, but current bytes lack purge authority.
            self._native_retry = None

    def _seal_native_retry(
        self,
        staged: Path,
        metadata: SessionMetadata,
        publication_id: str,
        revision: str,
        hashes: dict[str, str],
    ) -> dict[str, str]:
        baseline = self._native_retry
        if baseline is None or metadata.meeting_id is None:
            return hashes
        try:
            retained = baseline.preserved_roles(hashes)
            candidate = {
                **hashes,
                **{
                    name: file_hash(session_artifact_path(staged.parent, name)) for name in retained
                },
            }
        except (OSError, ValueError):
            return hashes
        if not baseline.accepts(candidate):
            return hashes
        if retained:
            metadata.output_files.extend(retained)
            write_artifact_text(staged, metadata.model_dump_json(indent=2))
            hashes = publication_hashes(staged.parent, metadata, staged_metadata=staged)
        try:
            self._memory_service()._record_native_retry_seal(
                baseline, publication_id, metadata.meeting_id, revision, metadata.status, hashes
            )
        except (LibraryError, OSError, ValueError):
            logger.warning("Capture retry original custody could not be sealed")
        return hashes

    def _remember_catalog_result(self, directory: Path, result: IngestResult) -> None:
        try:
            digest = file_hash(session_artifact_path(directory, METADATA_FILE))
        except (OSError, ValueError):
            self._catalog_result = None
        else:
            self._catalog_result = (directory.absolute(), digest, result)

    def _take_catalog_result(self, directory: Path) -> IngestResult | None:
        publication, self._catalog_result = self._catalog_result, None
        if publication is None or publication[0] != directory.absolute():
            return None
        if file_hash(session_artifact_path(directory, METADATA_FILE)) != publication[1]:
            return None  # an explicit later metadata change needs its own publication
        return publication[2]

    def _memory_service(self) -> MemoryService:
        if self._memory is None:
            self._memory = MemoryService(get_data_dir())
        return self._memory

    def _verify_retry_selection(
        self, directory: Path, selection: _RetrySelection
    ) -> SessionMetadata:
        if directory.absolute() != selection.session_dir:
            raise Conflict("The selected recovery session changed directory")
        with self._memory_service().recovery_read_view(directory, selection.capture_id) as owner:
            if owner != selection.meeting_id:
                raise Conflict("The selected recovery session changed catalog identity")
            try:
                metadata = read_session_metadata(directory)
                if metadata is None or metadata.meeting_id != selection.capture_id:
                    raise Conflict("The selected recovery session changed capture identity")
                if metadata.status == "completed":
                    raise Conflict("The selected recovery session has already completed")
                marker = session_artifact_path(directory, "memory_pending.json")
                if marker.exists():
                    intent = read_pending_intent(directory, selection.capture_id)
                    if metadata.status == "pending" and intent.hashes is not None:
                        raise Conflict("The selected recovery session requires local recovery")
            except ValueError as exc:
                raise LibraryError("The selected recovery session cannot be verified") from exc
            return metadata

    def _retain_selected_retry(
        self, directory: Path, selection: _RetrySelection, leases: ExitStack
    ) -> None:
        from here.recording.journal import CaptureJournal

        self._verify_retry_selection(directory, selection)
        path = CaptureJournal.owner_path(directory.parent, selection.meeting_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            lease = FileLease(path, timeout=0)
        except LeaseBusy as exc:
            raise OwnershipBusy(str(exc)) from exc
        leases.callback(lease.close)
        self._verify_retry_selection(directory, selection)

        memory = self._memory_service()
        parent = memory.retry_parent(directory, selection.capture_id)
        if parent is None or parent[0] != selection.meeting_id:
            raise Conflict("The selected recovery session no longer has a catalog meeting")
        self._retry_meeting_id, self._retry_revision = parent

    def _claim_processing(self, meeting_id: str | None) -> None:
        selection = current_retry_selection()
        if selection is not None and self._retry_meeting_id != selection.meeting_id:
            raise Conflict("The selected recovery session changed its retry parent")
        if meeting_id is None or not _is_canonical_capture_id(meeting_id):
            meeting_id = self._retry_meeting_id
        if not meeting_id or not _is_canonical_capture_id(meeting_id):
            raise LibraryError("Processing requires a resolved canonical identity")
        try:
            self._memory_service().begin_processing(meeting_id)
        except OwnershipBusy:
            raise
        except (LibraryError, OSError):
            if selection is not None:
                self._memory_service().finish_capture(selection.meeting_id)
                raise
            # Compatibility artifacts remain the recovery authority when the
            # independent catalog cannot write its processing state.
            pass
        self._owned_processing_id = meeting_id

    def _resolve_retry(self, directory: Path, source_id: str | None) -> None:
        if self._retry_revision is None:
            if (selection := current_retry_selection()) is not None:
                self._verify_retry_selection(directory, selection)
            self._retry_meeting_id, self._retry_revision = self._memory_service().prepare_retry(
                directory, source_id
            )
        if self._retry_meeting_id is not None:
            self._source_kind = self._memory_service()._source_kind(self._retry_meeting_id)

    def _replay_pending(self, directory: Path) -> None:
        """Finish the prior local intent before a fresh explicit attempt changes evidence."""
        if not session_artifact_path(directory, "memory_pending.json").exists():
            return
        result = self.publish_memory(directory)
        if result.status == "rejected":
            raise LibraryError("Prior catalog intent remains uncertain; local recovery is pending")
        if self._retry_meeting_id is not None:
            self._retry_revision = self._memory_service().active_revision(self._retry_meeting_id)

    def _write_publication_intent(
        self,
        directory: Path,
        meeting_id: str | None,
        revision_of: str | None,
        publication_id: str,
        source_kind: str,
        *,
        status_only: bool = False,
        hashes: dict[str, str] | None = None,
    ) -> None:
        write_durable_json(
            session_artifact_path(directory, "memory_pending.json"),
            {
                "schema_version": 3 if hashes is not None else 2,
                "meeting_id": meeting_id,
                "revision_of": revision_of,
                "intent": "status" if status_only else "ingest",
                "publication_id": publication_id,
                "source_kind": source_kind,
                **({"hashes": hashes} if hashes is not None else {}),
            },
        )

    def _release_processing(self) -> None:
        identity, self._owned_processing_id = self._owned_processing_id, None
        if identity and self._memory is not None:
            self._memory.finish_capture(identity)

    def publish_memory(
        self, session_dir: Path, *, revision_of: str | None = None, status_only: bool = False
    ) -> IngestResult:
        try:
            metadata = read_session_metadata(session_dir)
            if metadata is None:
                raise ValueError("Session metadata is missing")
            marker = session_artifact_path(session_dir, "memory_pending.json")
            publication_id = self._publication_id or str(uuid4())
            source_kind = self._source_kind
            hashes = None
            pending = None
            if marker.exists():
                pending = read_pending_intent(session_dir, metadata.meeting_id)
                validate_pending_evidence(session_dir, metadata, pending)
                if revision_of is None:
                    revision_of, status_only = pending.revision_of, pending.intent == "status"
                publication_id = pending.publication_id or publication_id
                source_kind = pending.source_kind
                hashes = dict(pending.hashes) if pending.hashes is not None else None
            if revision_of is not None and (
                not isinstance(revision_of, str) or str(UUID(revision_of)) != revision_of
            ):
                raise ValueError("Invalid pending revision UUID")
            self._write_publication_intent(
                session_dir,
                metadata.meeting_id,
                revision_of,
                publication_id,
                source_kind,
                status_only=status_only,
                hashes=hashes,
            )
            if status_only:
                if revision_of is None:
                    raise ValueError("A state-only retry requires an expected active revision")
                result = self._memory_service().finish_attempt(
                    metadata.meeting_id,
                    metadata.status,
                    revision_of=revision_of,
                    native_result=(session_dir, pending) if pending is not None else None,
                )
            else:
                memory = self._memory_service()
                self._flush_capture_origin()
                self._pending_capture_origin = None
                with memory._publication(publication_id, source_kind):
                    result = (
                        memory.ingest_retry(session_dir, revision_of=revision_of)
                        if revision_of is not None
                        else memory.ingest_session(session_dir)
                    )
            if result.status != "rejected":
                session_artifact_path(session_dir, marker.name).unlink(missing_ok=True)
        except Exception as exc:
            result = IngestResult("rejected", warnings=(str(exc),))
        if result.status == "rejected":
            logger.warning(
                "Audio guardado; biblioteca pendiente de recuperación local: {}", session_dir
            )
        return result

    @_catalog_producer
    def transcribe_audio_path(
        self,
        audio_path: Path,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
    ) -> SessionArtifactPaths:
        """Transcribe an explicit file without taking ownership of its external origin."""
        from here.application.recovery import validate_recovery_audio

        require_provider_key()
        if not audio_path.exists():
            raise RuntimeError(f"Audio file does not exist: {audio_path}")

        settings = get_settings()
        transcription_model = (
            settings.ALT_TRANSCRIPTION_MODEL
            if use_alt_transcription_model
            else settings.TRANSCRIPTION_MODEL
        )
        completed_at = self._clock()
        existing_metadata = read_session_metadata(audio_path.parent)
        if existing_metadata is not None:
            _check_capture_owner(audio_path.parent.parent, existing_metadata.meeting_id)
            MemoryService.check_owner(
                self._memory.data_dir if self._memory else get_data_dir(),
                self._retry_meeting_id or existing_metadata.meeting_id,
            )
            session_artifact_path(audio_path.parent, audio_path.name)
            validate_recovery_audio(audio_path.parent, existing_metadata)
        source_session = session_from_audio_file(audio_path)
        source_session.meeting_id = (
            existing_metadata.meeting_id if existing_metadata else str(uuid4())
        )
        previous_chunks = _load_chunk_metadata(audio_path.parent) if existing_metadata else []
        previous_errors = _load_error_metadata(audio_path.parent) if existing_metadata else []

        if existing_metadata is not None:
            self._resolve_retry(audio_path.parent, existing_metadata.meeting_id)
        self._claim_processing(source_session.meeting_id)
        if existing_metadata is not None:
            self._replay_pending(audio_path.parent)
            if audio_path.name == existing_metadata.recoverable_audio:
                self._prepare_native_retry(audio_path.parent)

        if existing_metadata is not None:
            session_dir = audio_path.parent
            session_id = existing_metadata.session_id
        else:
            session_id, session_dir = create_session_dir(target_dir, completed_at)

        recoverable_audio = AUDIO_FILE
        if existing_metadata is not None:
            if audio_path.name == existing_metadata.recoverable_audio:
                recoverable_audio = audio_path.name
            else:
                # A managed raw input must not replace audio referenced by the old
                # completed manifest before pending publication has committed.
                recoverable_audio = f"audio_{uuid4().hex}.wav"
        recoverable_session: RecordingSession | None = None
        newly_owned_audio = False
        try:
            if audio_path.parent == session_dir and audio_path.name == recoverable_audio:
                recoverable_session = source_session
            else:
                recoverable_session = (self._normalize or materialize_normalized_session)(
                    source_session,
                    session_dir,
                    output_name=recoverable_audio,
                )
                newly_owned_audio = True
        except Exception as exc:
            if existing_metadata is not None:
                raise RuntimeError("Recoverable audio preparation failed") from exc
            errors = [
                *previous_errors,
                error_metadata("recoverable_audio", exc),
            ]
            artifacts = write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=source_session,
                capture_sources=existing_metadata.capture_sources
                if existing_metadata
                else capture_metadata(source_session),
                target_dir=target_dir,
                completed_at=existing_metadata.completed_at if existing_metadata else completed_at,
                transcription_model=transcription_model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=settings.CLEANUP_ENABLED,
                alt_model_used=use_alt_transcription_model,
                live_pipeline_attempted=existing_metadata.live_pipeline_attempted
                if existing_metadata
                else False,
                live_pipeline_used=existing_metadata.live_pipeline_used
                if existing_metadata
                else False,
                fallback_used=existing_metadata.fallback_used if existing_metadata else False,
                chunks=previous_chunks,
                errors=errors,
                status="failed",
                failure_stage="recoverable_audio",
                session_dir=session_dir,
                session_id=session_id,
            )
            raise SessionProcessingFailed(
                "Recoverable audio preparation failed", artifacts.session_dir, recoverable=False
            ) from exc

        self.publish_pending(
            recoverable_session,
            session_dir,
            session_id=session_id,
            completed_at=completed_at,
            recoverable_audio=recoverable_audio,
            use_alt_transcription_model=use_alt_transcription_model,
            capture_sources=existing_metadata.capture_sources
            if existing_metadata
            else capture_metadata(source_session),
            newly_owned_audio=newly_owned_audio,
        )
        try:
            result = self._transcribe(
                recoverable_session,
                use_alt_transcription_model=use_alt_transcription_model,
            )
        except Exception as exc:
            failed_chunks = previous_chunks + list(getattr(exc, "chunks", []))
            errors = [
                *previous_errors,
                error_metadata("offline_transcription", exc),
            ]
            artifacts = write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=recoverable_session,
                capture_sources=existing_metadata.capture_sources
                if existing_metadata
                else capture_metadata(source_session),
                target_dir=target_dir,
                completed_at=existing_metadata.completed_at if existing_metadata else completed_at,
                transcription_model=transcription_model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=settings.CLEANUP_ENABLED,
                alt_model_used=use_alt_transcription_model,
                live_pipeline_attempted=existing_metadata.live_pipeline_attempted
                if existing_metadata
                else False,
                live_pipeline_used=existing_metadata.live_pipeline_used
                if existing_metadata
                else False,
                fallback_used=existing_metadata.fallback_used if existing_metadata else False,
                chunks=failed_chunks,
                errors=errors,
                status="failed",
                failure_stage="offline_transcription",
                recoverable_audio=recoverable_audio,
                session_dir=session_dir,
                session_id=session_id,
            )
            _cleanup_replaced_audio(
                session_dir,
                existing_metadata,
                input_path=audio_path,
                current_audio=recoverable_audio,
            )
            raise SessionProcessingFailed(
                "Transcription failed", artifacts.session_dir, recoverable=True
            ) from exc

        artifacts = write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=recoverable_session,
            capture_sources=existing_metadata.capture_sources
            if existing_metadata
            else capture_metadata(source_session),
            target_dir=target_dir,
            transcript_text=result.final_text,
            raw_transcript_text=getattr(result, "raw_text", None),
            segments=getattr(result, "segments", None),
            completed_at=existing_metadata.completed_at if existing_metadata else completed_at,
            transcription_model=transcription_model,
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=settings.CLEANUP_ENABLED,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=existing_metadata.live_pipeline_attempted
            if existing_metadata
            else False,
            live_pipeline_used=existing_metadata.live_pipeline_used if existing_metadata else False,
            fallback_used=existing_metadata.fallback_used if existing_metadata else False,
            chunks=previous_chunks + list(getattr(result, "chunks", [])),
            status="completed",
            recoverable_audio=recoverable_audio,
            session_dir=session_dir,
            session_id=session_id,
        )
        _cleanup_replaced_audio(
            session_dir, existing_metadata, input_path=audio_path, current_audio=recoverable_audio
        )
        return artifacts

    def publish_pending(
        self,
        session: RecordingSession,
        session_dir: Path,
        *,
        session_id: str,
        completed_at: datetime,
        recoverable_audio: str,
        use_alt_transcription_model: bool = False,
        capture_sources: list[CaptureSourceMetadata] | None = None,
        newly_owned_audio: bool = False,
        offline_model: str | None = None,
    ) -> SessionMetadata:
        """Commit only the pending manifest, preserving all prior artifact bytes.

        Callers preparing different audio for an existing session must use a new
        owned filename so the old manifest remains coherent until this commit.
        """
        previous = read_session_metadata(session_dir)
        references = list(previous.output_files) if previous else [METADATA_FILE]
        references.append(recoverable_audio)
        provenance = (
            capture_sources
            if capture_sources is not None
            else (previous.capture_sources if previous else capture_metadata(session))
        )
        references.extend(item.audio_file for item in provenance if item.audio_file)
        validate_session_artifacts(session_dir, references)
        for source in session.sources:
            if getattr(source, "path", None) is not None:
                path = session_artifact_path(session_dir, source.path.name)
                if path.absolute() != source.path.absolute():
                    raise UnsafeSessionPath("Pending audio must belong to its session")
                _validated_recovery_source(path, source_metadata(source))
        for item in provenance:
            if item.audio_file:
                _validated_recovery_source(
                    session_artifact_path(session_dir, item.audio_file), item
                )
        settings = get_settings()
        metadata = build_session_metadata(
            session=session,
            session_id=previous.session_id if previous else session_id,
            completed_at=previous.completed_at if previous else completed_at,
            transcription_model=offline_model
            or (
                settings.ALT_TRANSCRIPTION_MODEL
                if use_alt_transcription_model
                else settings.TRANSCRIPTION_MODEL
            ),
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=not offline_model and settings.CLEANUP_ENABLED,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=previous.live_pipeline_attempted if previous else False,
            live_pipeline_used=previous.live_pipeline_used if previous else False,
            fallback_used=previous.fallback_used if previous else False,
            status="pending",
            recoverable_audio=recoverable_audio,
            started_at=previous.started_at if previous else None,
            total_paused_seconds=previous.total_paused_seconds if previous else 0.0,
            output_files=list(dict.fromkeys(references)),
            capture_sources=provenance,
        )
        if previous is not None:
            metadata.meeting_id = previous.meeting_id
        try:
            write_artifact_text(session_dir / METADATA_FILE, metadata.model_dump_json(indent=2))
        except Exception as publication_error:
            if newly_owned_audio:
                try:
                    # A failure can be reported after replace succeeded. Re-read
                    # authority before removing only this operation's new audio.
                    current = read_session_metadata(session_dir)
                    referenced = set(current.output_files) if current else set()
                    if current:
                        referenced.add(current.recoverable_audio)
                        referenced.update(item.audio_file for item in current.capture_sources)
                    if recoverable_audio not in referenced:
                        owned = session_artifact_path(session_dir, recoverable_audio)
                        _validated_recovery_source(owned)
                        owned.unlink()
                        if previous is None:
                            try:
                                session_dir.rmdir()  # succeeds only for an empty owned directory
                            except OSError:
                                pass
                except Exception as cleanup_error:
                    publication_error.add_note(
                        "Prepared audio retained because cleanup failed: "
                        f"{type(cleanup_error).__name__}"
                    )
            raise
        return metadata

    def _materialize(
        self, session: RecordingSession, directory: Path, *, output_name: str
    ) -> RecordingSession:
        normalize = self._normalize or materialize_normalized_session
        for source in session.sources:
            if getattr(source, "path", None) is not None:
                path = session_artifact_path(source.path.parent, source.path.name)
                _validated_recovery_source(path, source_metadata(source))
        result = normalize(session, directory, output_name=output_name)
        for source in result.sources:
            if getattr(source, "path", None) is not None:
                path = session_artifact_path(directory, source.path.name)
                if path.absolute() != source.path.absolute():
                    raise UnsafeSessionPath("Normalized source escaped the session")
                _validated_recovery_source(path, source_metadata(source))
        return result

    def _flush_capture_origin(self) -> None:
        if self._pending_capture_origin is not None:
            try:
                self._pending_capture_origin()
            except (LibraryError, OSError, ValueError):
                logger.warning("Capture original custody is pending")
            else:
                self._pending_capture_origin = None

    def _destination(
        self,
        session: RecordingSession,
        target_dir: Path,
        completed_at: datetime,
        *,
        recovery_owner: FileLease | None = None,
    ) -> tuple[str, Path]:
        self._pending_capture_origin = None
        journal = getattr(session, "journal", None)
        if journal is None:
            for source in session.sources:
                if getattr(source, "path", None) is not None:
                    path = session_artifact_path(source.path.parent, source.path.name)
                    _validated_recovery_source(path, source_metadata(source))
            return create_session_dir(target_dir, completed_at)
        current = journal.load(journal.root, journal.document.capture_id)
        if current.root != target_dir.absolute():
            raise UnsafeSessionPath("Capture root disagrees with processing destination")
        session.sources = current.recording_session().sources  # authoritative validated disk state
        directory = current.destination
        existing = read_session_metadata(directory)
        if existing is not None and existing.meeting_id != current.document.capture_id:
            raise UnsafeSessionPath("Destination belongs to another session")
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            validate_session_artifacts(directory)
        else:
            if recovery_owner is not None or current.document.state in {"closed", "interrupted"}:
                try:
                    self._pending_capture_origin = self._memory_service()._capture_origin_writer(
                        current.document.capture_id, directory, recovery_owner=recovery_owner
                    )
                    self._flush_capture_origin()
                except (LibraryError, OSError, ValueError):
                    logger.warning("Capture original custody could not be recorded")
        return current.document.started_at.strftime("%Y%m%d_%H%M%S"), directory

    def _capture_events(
        self, session: RecordingSession, events: list[SessionEventMetadata] | None
    ) -> list[SessionEventMetadata] | None:
        journal = getattr(session, "journal", None)
        if journal is None:
            return events
        current = journal.load(journal.root, journal.document.capture_id)
        return [
            *(events or []),
            *(SessionEventMetadata.model_validate(event) for event in current.document.events),
        ]

    def _preserve_sources(
        self, session: RecordingSession, session_dir: Path
    ) -> list[CaptureSourceMetadata]:
        validate_session_artifacts(
            session_dir, [f"source_{index:02d}.wav" for index in range(1, len(session.sources) + 1)]
        )
        for source in session.sources:
            if getattr(source, "path", None) is not None:
                path = session_artifact_path(source.path.parent, source.path.name)
                _validated_recovery_source(path, source_metadata(source))
        provenance = []
        for index, source in enumerate(session.sources, start=1):
            metadata = CaptureSourceMetadata(**source_metadata(source).model_dump())
            if getattr(source, "path", None) is not None and source.path.exists():
                name = f"source_{index:02d}.wav"
                with staged_artifact_path(session_dir / name) as staged:
                    shutil.copy2(source.path, staged)
                metadata.audio_file = name
            provenance.append(metadata)
        return provenance

    @_catalog_producer
    def persist_capture_failure(
        self,
        failure: CaptureFailed,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        events: list[SessionEventMetadata] | None = None,
        started_at: datetime | None = None,
        total_paused_seconds: float = 0.0,
        original_errors: list[ErrorMetadata] | None = None,
        _recovery_owner: FileLease | None = None,
    ) -> SessionArtifactPaths:
        settings = get_settings()
        completed_at = self._clock()
        session = failure.session
        offline_model = (
            _OFFLINE_MODELS.get(session.journal.document.offline_mode or "")
            if session.journal
            else None
        )
        session_id, session_dir = self._destination(
            session, target_dir, completed_at, recovery_owner=_recovery_owner
        )
        capture_events = self._capture_events(session, None) or []
        events = [*(events or []), *capture_events]
        provenance = self._preserve_sources(session, session_dir)
        errors = list(original_errors or [])
        if not errors:
            # Only the current validated journal owns original capture failures;
            # caller lifecycle events and IPC wrappers are not additional causes.
            errors = [
                ErrorMetadata(
                    stage="capture",
                    type=error_type,
                    message=message,
                    retryable=True,
                    occurred_at=event.occurred_at,
                )
                for event in capture_events
                if event.kind == "capture_error"
                and isinstance(error_type := event.details.get("error_type"), str)
                and error_type
                and isinstance(message := event.details.get("error_message"), str)
            ]
        if not errors:
            errors.append(error_metadata("capture", failure))
        recoverable_audio = None
        try:
            material = RecordingSession(
                [source for source in session.sources if source.frames > 0],
                meeting_id=session.meeting_id,
            )
            normalized = self._materialize(material, session_dir, output_name=AUDIO_FILE)
            recoverable_audio = AUDIO_FILE
        except UnsafeSessionPath:
            raise
        except Exception as exc:
            errors.append(error_metadata("recoverable_audio", exc))
            normalized = session
        artifacts = write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=normalized,
            raw_transcript_text=_confirmed_draft(session),
            target_dir=target_dir,
            completed_at=completed_at,
            transcription_model=offline_model
            or (
                settings.ALT_TRANSCRIPTION_MODEL
                if use_alt_transcription_model
                else settings.TRANSCRIPTION_MODEL
            ),
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=not offline_model and settings.CLEANUP_ENABLED,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=False,
            live_pipeline_used=False,
            fallback_used=False,
            errors=errors,
            status="failed",
            failure_stage="capture",
            recoverable_audio=recoverable_audio,
            session_dir=session_dir,
            session_id=session_id,
            events=events,
            started_at=started_at,
            total_paused_seconds=total_paused_seconds,
            capture_sources=provenance,
        )
        session.cleanup()
        return artifacts

    def mark_capture_failure_cancelled(
        self, artifacts: SessionArtifactPaths, *, events: list[SessionEventMetadata]
    ) -> None:
        """Finalize a recovery cancellation without losing the capture-error evidence."""
        extra_files = list(artifacts.metadata.output_files)
        extra_files.extend(
            source.audio_file for source in artifacts.metadata.capture_sources if source.audio_file
        )
        if artifacts.metadata.recoverable_audio:
            extra_files.append(artifacts.metadata.recoverable_audio)
        validate_session_artifacts(artifacts.session_dir, extra_files)
        metadata = artifacts.metadata.model_copy(
            update={"status": "cancelled", "failure_stage": "processing_cancelled"}
        )
        write_artifact_text(
            artifacts.session_dir / EVENTS_FILE,
            SessionEventMetadataDocument(events=events).model_dump_json(indent=2),
            encoding="utf-8",
        )
        with staged_artifact_path(artifacts.session_dir / METADATA_FILE) as staged:
            staged.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
            self._seal_publication(staged, metadata)
        artifacts.metadata = metadata

    def _offline_with_retries(
        self,
        session: RecordingSession,
        *,
        use_alt_transcription_model: bool,
        cancel_event: threading.Event,
        glossary: str = "",
    ) -> TranscriptionResult:
        last_error: Exception | None = None
        attempts = len(self._retry_delays) + 1
        for attempt in range(attempts):
            if cancel_event.is_set():
                raise InterruptedError("Processing cancelled")
            try:
                if self._transcribe is transcribe_recording_session:
                    return transcribe_recording_session(
                        session,
                        use_alt_transcription_model=use_alt_transcription_model,
                        glossary=glossary,
                        cancel_event=cancel_event,
                    )
                return self._transcribe(
                    session,
                    use_alt_transcription_model=use_alt_transcription_model,
                )
            except InterruptedError:
                raise
            except Exception as exc:
                if cancel_event.is_set():
                    raise InterruptedError("Processing cancelled") from exc
                last_error = exc
                if attempt < len(self._retry_delays):
                    self._sleeper(self._retry_delays[attempt])
        assert last_error is not None
        raise last_error

    def _transcribe_outcome(
        self,
        session: RecordingSession,
        *,
        use_alt_transcription_model: bool,
        live_controller: LivePipeline | None,
        cancel_event: threading.Event,
        mode: str,
        glossary: str,
    ) -> TranscriptionOutcome:
        if mode == "audio_only":
            return TranscriptionOutcome(None, False, False, False, [])
        live_chunks: list[ChunkMetadata] = []
        errors: list[ErrorMetadata] = []
        if live_controller is not None and not cancel_event.is_set():
            try:
                return TranscriptionOutcome(
                    result=live_controller.complete(),
                    live_pipeline_attempted=True,
                    live_pipeline_used=True,
                    fallback_used=False,
                    errors=[],
                )
            except Exception as exc:
                errors.append(error_metadata("live_transcription", exc))
                live_chunks = live_controller.chunk_metadata()

        if cancel_event.is_set():
            raise InterruptedError("Processing cancelled")

        if live_controller is not None and mode == "realtime" and paths.is_development():
            logging_setup.halo_log("realtime_fallback", mode="realtime")

        try:
            if mode == "local":
                from here.transcription.local_engine import transcribe_local

                result = transcribe_local(session.sources[0].path, cancel_event=cancel_event)
            else:
                result = self._offline_with_retries(
                    session,
                    use_alt_transcription_model=use_alt_transcription_model,
                    cancel_event=cancel_event,
                    glossary=glossary,
                )
        except InterruptedError:
            raise
        except Exception as exc:
            errors.append(error_metadata("offline_transcription", exc))
            raise TranscriptionFailure(
                chunks=live_chunks + list(getattr(exc, "chunks", [])),
                errors=errors,
                live_pipeline_attempted=live_controller is not None,
                fallback_used=live_controller is not None,
            ) from exc

        if live_chunks:
            result.chunks = live_chunks + list(getattr(result, "chunks", []))
        return TranscriptionOutcome(
            result=result,
            live_pipeline_attempted=live_controller is not None,
            live_pipeline_used=False,
            fallback_used=live_controller is not None,
            errors=errors,
        )

    @settings_operation
    @_catalog_producer
    def process(
        self,
        session: RecordingSession,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        live_controller: LivePipeline | None = None,
        cancel_event: threading.Event | None = None,
        events: list[SessionEventMetadata] | None = None,
        started_at: datetime | None = None,
        total_paused_seconds: float = 0.0,
        mode: str = "live",
        glossary: str = "",
    ) -> SessionArtifactPaths:
        cloud = mode not in {"audio_only", "local"}
        if not cloud and live_controller is not None:
            raise ValueError("Offline-only recording cannot use a live provider")
        if cloud and self._transcribe is transcribe_recording_session:
            require_provider_key()
        cancellation = cancel_event or threading.Event()
        completed_at = self._clock()
        settings = get_settings()
        transcription_model = (
            settings.ALT_TRANSCRIPTION_MODEL
            if use_alt_transcription_model
            else settings.TRANSCRIPTION_MODEL
        )
        if not cloud:
            transcription_model = _OFFLINE_MODELS[mode]
            use_alt_transcription_model = False
        cleanup_enabled = cloud and settings.CLEANUP_ENABLED
        session_id, session_dir = self._destination(session, target_dir, completed_at)
        events = self._capture_events(session, events)
        recoverable: RecordingSession | None = None

        try:
            recoverable = self._materialize(
                session,
                session_dir,
                output_name=AUDIO_FILE,
            )
        except UnsafeSessionPath:
            raise
        except Exception as exc:
            provenance = self._preserve_sources(session, session_dir)
            write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=session,
                target_dir=target_dir,
                completed_at=completed_at,
                transcription_model=transcription_model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=cleanup_enabled,
                alt_model_used=use_alt_transcription_model,
                live_pipeline_attempted=False,
                live_pipeline_used=False,
                fallback_used=False,
                errors=[error_metadata("recoverable_audio", exc)],
                status="failed",
                failure_stage="recoverable_audio",
                raw_transcript_text=_confirmed_draft(session),
                session_dir=session_dir,
                session_id=session_id,
                events=events,
                started_at=started_at,
                total_paused_seconds=total_paused_seconds,
                capture_sources=provenance,
            )
            if live_controller is not None:
                live_controller.abort()
            raise SessionProcessingFailed(
                "Recoverable audio preparation failed",
                session_dir,
                recoverable=any(source.audio_file and source.frames > 0 for source in provenance),
            ) from exc

        write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=recoverable,
            target_dir=target_dir,
            completed_at=completed_at,
            transcription_model=transcription_model,
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=cleanup_enabled,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=live_controller is not None,
            live_pipeline_used=False,
            fallback_used=False,
            status="pending",
            recoverable_audio=AUDIO_FILE,
            session_dir=session_dir,
            session_id=session_id,
            capture_sources=capture_metadata(session),
            events=events,
            started_at=started_at,
            total_paused_seconds=total_paused_seconds,
        )
        if cancellation.is_set():
            return self._persist_cancelled(
                original=session,
                recoverable=recoverable,
                target_dir=target_dir,
                session_dir=session_dir,
                session_id=session_id,
                completed_at=completed_at,
                transcription_model=transcription_model,
                use_alt_transcription_model=use_alt_transcription_model,
                live_controller=live_controller,
                events=events,
                started_at=started_at,
                total_paused_seconds=total_paused_seconds,
            )

        try:
            outcome = self._transcribe_outcome(
                recoverable,
                use_alt_transcription_model=use_alt_transcription_model,
                live_controller=live_controller,
                cancel_event=cancellation,
                mode=mode,
                glossary=glossary,
            )
        except InterruptedError:
            return self._persist_cancelled(
                original=session,
                recoverable=recoverable,
                target_dir=target_dir,
                session_dir=session_dir,
                session_id=session_id,
                completed_at=completed_at,
                transcription_model=transcription_model,
                use_alt_transcription_model=use_alt_transcription_model,
                live_controller=live_controller,
                events=events,
                started_at=started_at,
                total_paused_seconds=total_paused_seconds,
            )
        except TranscriptionFailure as exc:
            artifacts = write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=recoverable,
                capture_sources=capture_metadata(session),
                raw_transcript_text=_confirmed_draft(session),
                target_dir=target_dir,
                completed_at=completed_at,
                transcription_model=transcription_model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=cleanup_enabled,
                alt_model_used=use_alt_transcription_model,
                live_pipeline_attempted=exc.live_pipeline_attempted,
                live_pipeline_used=False,
                fallback_used=exc.fallback_used,
                chunks=exc.chunks,
                errors=exc.errors,
                status="failed",
                failure_stage="offline_transcription",
                recoverable_audio=AUDIO_FILE,
                session_dir=session_dir,
                session_id=session_id,
                events=events,
                started_at=started_at,
                total_paused_seconds=total_paused_seconds,
            )
            session.cleanup()
            if live_controller is not None:
                live_controller.cleanup()
            raise SessionProcessingFailed(
                "Transcription failed",
                artifacts.session_dir,
                recoverable=True,
            ) from exc

        if cancellation.is_set():
            return self._persist_cancelled(
                original=session,
                recoverable=recoverable,
                target_dir=target_dir,
                session_dir=session_dir,
                session_id=session_id,
                completed_at=completed_at,
                transcription_model=transcription_model,
                use_alt_transcription_model=use_alt_transcription_model,
                live_controller=live_controller,
                events=events,
                started_at=started_at,
                total_paused_seconds=total_paused_seconds,
            )

        if mode == "realtime" and outcome.live_pipeline_used:
            transcription_model = "gpt-live-transcribe"
            cleanup_enabled = False
            use_alt_transcription_model = False
        artifacts = write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=recoverable,
            capture_sources=capture_metadata(session),
            target_dir=target_dir,
            transcript_text=outcome.result.final_text if outcome.result is not None else None,
            raw_transcript_text=getattr(outcome.result, "raw_text", None),
            segments=getattr(outcome.result, "segments", None),
            completed_at=completed_at,
            transcription_model=transcription_model,
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=cleanup_enabled,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=outcome.live_pipeline_attempted,
            live_pipeline_used=outcome.live_pipeline_used,
            fallback_used=outcome.fallback_used,
            chunks=list(getattr(outcome.result, "chunks", [])),
            errors=outcome.errors,
            recoverable_audio=AUDIO_FILE,
            session_dir=session_dir,
            session_id=session_id,
            events=events,
            started_at=started_at,
            total_paused_seconds=total_paused_seconds,
        )
        _cleanup_capture_after_commit(session.cleanup, artifacts.session_dir)
        if live_controller is not None:
            live_controller.cleanup()
        return artifacts

    def _persist_cancelled(
        self,
        *,
        original: RecordingSession,
        recoverable: RecordingSession,
        target_dir: Path,
        session_dir: Path,
        session_id: str,
        completed_at: datetime,
        transcription_model: str,
        use_alt_transcription_model: bool,
        live_controller: LivePipeline | None,
        events: list[SessionEventMetadata] | None,
        started_at: datetime | None,
        total_paused_seconds: float,
    ) -> SessionArtifactPaths:
        settings = get_settings()
        if live_controller is not None:
            live_controller.abort()
            live_controller.cleanup()
        artifacts = write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=recoverable,
            capture_sources=capture_metadata(original),
            raw_transcript_text=_confirmed_draft(original),
            target_dir=target_dir,
            completed_at=completed_at,
            transcription_model=transcription_model,
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=transcription_model not in _OFFLINE_MODELS.values()
            and settings.CLEANUP_ENABLED,
            alt_model_used=use_alt_transcription_model,
            live_pipeline_attempted=live_controller is not None,
            live_pipeline_used=False,
            fallback_used=False,
            status="cancelled",
            failure_stage="processing_cancelled",
            recoverable_audio=AUDIO_FILE,
            session_dir=session_dir,
            session_id=session_id,
            events=events,
            started_at=started_at,
            total_paused_seconds=total_paused_seconds,
        )
        original.cleanup()
        raise ProcessingCancelled(artifacts.session_dir)

    @settings_operation
    @_catalog_producer
    def retry(
        self,
        session_dir: Path,
        *,
        cancel_event: threading.Event | None = None,
        transcribe_completed_audio: bool = False,
    ) -> SessionArtifactPaths:
        selection = current_retry_selection()
        if selection is not None:
            # The producer retains the native lease until its final publication.
            metadata = self._verify_retry_selection(session_dir, selection)
        else:
            validate_session_artifacts(session_dir)
            metadata = read_session_metadata(session_dir)
            _check_capture_owner(session_dir.parent, metadata.meeting_id if metadata else None)
        MemoryService.check_owner(
            self._memory.data_dir if self._memory else get_data_dir(),
            self._retry_meeting_id or (metadata.meeting_id if metadata else None),
        )
        if selection is not None:
            from here.application.recovery import validate_recovery_audio

            assert metadata is not None  # The scoped metadata verifier requires a manifest.
            try:
                audio_available = validate_recovery_audio(session_dir, metadata)
            except (OSError, ValueError, sf.LibsndfileError) as exc:
                raise LibraryError("The selected recovery audio cannot be verified") from exc
            if not audio_available:
                raise Conflict("The selected recovery session no longer has usable audio")
        # Recovery preserves offline consent across both journal-only crashes and
        # interrupted processing. Retrying an already completed audio-only recording
        # is the separate, explicit "transcribe later" command.
        offline_model = (
            metadata.transcription_model
            if metadata
            and metadata.status != "completed"
            and metadata.transcription_model in _OFFLINE_MODELS.values()
            else None
        )
        if (
            metadata
            and metadata.status == "completed"
            and metadata.transcription_model in _OFFLINE_MODELS.values()
            and not transcribe_completed_audio
        ):
            raise Conflict("This offline recording has already completed.")
        if _offline_recovery.get() and not offline_model:
            raise Conflict("Offline recovery changed. Refresh the recovery list.")
        if not offline_model and self._transcribe is transcribe_recording_session:
            require_provider_key()
        audio_file = (
            metadata.recoverable_audio if metadata and metadata.recoverable_audio else AUDIO_FILE
        )
        audio_path = session_audio_path(session_dir, audio_file)
        journal = None
        if (
            metadata is not None
            and metadata.meeting_id is not None
            and _is_canonical_capture_id(metadata.meeting_id)
        ):
            from here.recording.journal import CaptureJournal

            try:
                candidate_journal = CaptureJournal.load(session_dir.parent, metadata.meeting_id)
            except FileNotFoundError:
                pass
            else:
                # Copied metadata may share an ID with another capture's reservation.
                if candidate_journal.destination == session_dir.absolute():
                    candidate_journal.recording_session()
                    journal = candidate_journal
        raw_sources = []
        if metadata is not None:
            extra_files = list(metadata.output_files)
            extra_files.extend(
                source.audio_file for source in metadata.capture_sources if source.audio_file
            )
            if metadata.recoverable_audio:
                extra_files.append(metadata.recoverable_audio)
            validate_session_artifacts(session_dir, extra_files)
            for item in metadata.capture_sources:
                if item.audio_file:
                    actual = _validated_recovery_source(
                        session_audio_path(session_dir, item.audio_file), item
                    )
                    raw_sources.append(actual)
                    item.duration_seconds = actual.duration_seconds

        chunks_path = session_dir / CHUNKS_FILE
        errors_path = session_dir / ERRORS_FILE
        events_path = session_dir / EVENTS_FILE
        chunks = (
            ChunkMetadataDocument.model_validate_json(
                chunks_path.read_text(encoding="utf-8")
            ).chunks
            if chunks_path.exists()
            else []
        )
        errors = (
            ErrorMetadataDocument.model_validate_json(
                errors_path.read_text(encoding="utf-8")
            ).errors
            if errors_path.exists()
            else []
        )
        events = (
            SessionEventMetadataDocument.model_validate_json(
                events_path.read_text(encoding="utf-8")
            ).events
            if events_path.exists()
            else []
        )
        if audio_path.exists():
            if selection is not None and metadata is not None and not metadata.recoverable_audio:
                declared = _declared_recovery_source(audio_path, raw_sources)
                if declared is None:
                    raise Conflict("The selected recovery session no longer has usable audio")
                recovered_source = declared
            else:
                # Legacy multi-source manifests may describe the original inputs.
                expected = (
                    metadata.sources[0]
                    if metadata is not None
                    and metadata.recoverable_audio == audio_file
                    and len(metadata.sources) == 1
                    else None
                )
                recovered_source = _validated_recovery_source(audio_path, expected)
            if selection is not None and recovered_source.frames == 0:
                raise Conflict("The selected recovery session no longer has usable audio")
        else:
            raw_sources = [source for source in raw_sources if source.frames > 0]
            if not raw_sources:
                raise RuntimeError(f"Recoverable audio does not exist: {audio_path}")
            self._resolve_retry(session_dir, metadata.meeting_id if metadata else None)
            self._claim_processing(metadata.meeting_id if metadata else None)
            if selection is not None:
                self._verify_retry_selection(session_dir, selection)
            self._replay_pending(session_dir)
            self._prepare_native_retry(session_dir)
            self._materialize(RecordingSession(raw_sources), session_dir, output_name=audio_file)
            recovered_source = _validated_recovery_source(audio_path)
        source = RecordingSession(
            [recovered_source], meeting_id=metadata.meeting_id if metadata else None
        )
        cancellation = cancel_event or threading.Event()
        settings = get_settings()
        if self._owned_processing_id is None:
            if metadata is None:
                self._retry_meeting_id, self._retry_revision = (
                    self._memory_service()._reserve_audio_only(
                        session_dir, round(recovered_source.duration_seconds * 1000)
                    )
                )
                self._owned_processing_id = self._retry_meeting_id
                self._source_kind = "legacy_audio_only"
            else:
                self._resolve_retry(session_dir, source.meeting_id)
                self._claim_processing(source.meeting_id)
            if selection is not None:
                self._verify_retry_selection(session_dir, selection)
            self._replay_pending(session_dir)
            self._prepare_native_retry(session_dir)
        self.publish_pending(
            source,
            session_dir,
            session_id=metadata.session_id if metadata else session_dir.name,
            completed_at=metadata.completed_at if metadata else self._clock(),
            recoverable_audio=audio_file,
            use_alt_transcription_model=metadata.alt_model_used if metadata else False,
            capture_sources=metadata.capture_sources if metadata else None,
            offline_model=offline_model,
        )
        if metadata is None:
            self._write_publication_intent(
                session_dir,
                None,
                self._retry_revision,
                self._publication_id or str(uuid4()),
                self._source_kind,
            )
        model = offline_model or (
            settings.ALT_TRANSCRIPTION_MODEL
            if metadata and metadata.alt_model_used
            else settings.TRANSCRIPTION_MODEL
        )
        try:
            if offline_model == "none":
                result = None
            elif offline_model == "whisper.cpp":
                from here.transcription.local_engine import transcribe_local

                result = transcribe_local(recovered_source.path, cancel_event=cancellation)
            else:
                result = self._offline_with_retries(
                    source,
                    use_alt_transcription_model=metadata.alt_model_used if metadata else False,
                    cancel_event=cancellation,
                )
            if cancellation.is_set():
                raise InterruptedError("Processing cancelled")
        except InterruptedError as exc:
            events.append(
                SessionEventMetadata(
                    kind="processing_cancelled",
                    occurred_at=datetime.now().astimezone(),
                    recorded_duration_seconds=source.duration_seconds,
                    total_paused_seconds=metadata.total_paused_seconds if metadata else 0.0,
                    details={"recoverable": True},
                )
            )
            write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=source,
                capture_sources=metadata.capture_sources if metadata else None,
                target_dir=session_dir.parent,
                completed_at=metadata.completed_at if metadata else datetime.now().astimezone(),
                transcription_model=model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=not offline_model and settings.CLEANUP_ENABLED,
                alt_model_used=metadata.alt_model_used if metadata else False,
                live_pipeline_attempted=metadata.live_pipeline_attempted if metadata else False,
                live_pipeline_used=False,
                fallback_used=metadata.fallback_used if metadata else False,
                chunks=chunks,
                errors=errors,
                status="cancelled",
                failure_stage="processing_cancelled",
                recoverable_audio=audio_file,
                session_dir=session_dir,
                session_id=metadata.session_id if metadata else session_dir.name,
                events=events,
                started_at=metadata.started_at if metadata else None,
                total_paused_seconds=metadata.total_paused_seconds if metadata else 0.0,
            )
            raise ProcessingCancelled(session_dir) from exc
        except Exception as exc:
            failure = error_metadata("offline_transcription", exc)
            write_session_artifacts(
                before_metadata_commit=self._seal_publication,
                session=source,
                capture_sources=metadata.capture_sources if metadata else None,
                target_dir=session_dir.parent,
                completed_at=metadata.completed_at if metadata else datetime.now().astimezone(),
                transcription_model=model,
                cleanup_model=settings.CLEANUP_MODEL,
                cleanup_enabled=not offline_model and settings.CLEANUP_ENABLED,
                alt_model_used=metadata.alt_model_used if metadata else False,
                live_pipeline_attempted=metadata.live_pipeline_attempted if metadata else False,
                live_pipeline_used=False,
                fallback_used=metadata.fallback_used if metadata else False,
                chunks=chunks + list(getattr(exc, "chunks", [])),
                errors=[*errors, failure],
                status="failed",
                failure_stage="offline_transcription",
                recoverable_audio=audio_file,
                session_dir=session_dir,
                session_id=metadata.session_id if metadata else session_dir.name,
                events=events,
                started_at=metadata.started_at if metadata else None,
                total_paused_seconds=metadata.total_paused_seconds if metadata else 0.0,
            )
            raise SessionProcessingFailed(
                "Transcription failed",
                session_dir,
                recoverable=True,
            ) from exc

        artifacts = write_session_artifacts(
            before_metadata_commit=self._seal_publication,
            session=source,
            target_dir=session_dir.parent,
            transcript_text=result.final_text if result is not None else None,
            raw_transcript_text=getattr(result, "raw_text", None),
            segments=getattr(result, "segments", None),
            capture_sources=metadata.capture_sources if metadata else None,
            completed_at=metadata.completed_at if metadata else datetime.now().astimezone(),
            transcription_model=model,
            cleanup_model=settings.CLEANUP_MODEL,
            cleanup_enabled=not offline_model and settings.CLEANUP_ENABLED,
            alt_model_used=metadata.alt_model_used if metadata else False,
            live_pipeline_attempted=metadata.live_pipeline_attempted if metadata else False,
            live_pipeline_used=False,
            fallback_used=metadata.fallback_used if metadata else False,
            chunks=chunks + list(getattr(result, "chunks", [])),
            status="completed",
            recoverable_audio=audio_file,
            session_dir=session_dir,
            session_id=metadata.session_id if metadata else session_dir.name,
            events=events,
            started_at=metadata.started_at if metadata else None,
            total_paused_seconds=metadata.total_paused_seconds if metadata else 0.0,
        )

        if journal is not None:
            _cleanup_capture_after_commit(journal.discard, artifacts.session_dir)
        return artifacts
