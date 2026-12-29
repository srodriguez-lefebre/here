from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from here.application.capture_lock import CaptureLock
from here.application.contracts import EventListener, LivePipeline, Unsubscribe
from here.application.models import (
    ApplicationError,
    ApplicationEvent,
    ApplicationSnapshot,
    ApplicationState,
    AudioLevel,
    EventKind,
    StartRequest,
)
from here.application.processing import (
    ProcessingCancelled,
    SessionProcessingFailed,
    SessionProcessor,
    current_retry_selection,
    error_metadata,
)
from here.audio.models import ChunkingConfig
from here.config.paths import get_data_dir
from here.config.settings import (
    ProviderConfigurationError,
    require_provider_key,
    settings_operation,
)
from here.live_processing import LiveTranscriptionController
from here.memory.database import LibraryError
from here.memory.service import Conflict, InvalidInput, MemoryService, NotFound
from here.output.metadata import SessionEventMetadata
from here.output.ownership import LeaseBusy, owned_job, retain_for_job
from here.output.session_writer import SessionArtifactPaths, read_session_metadata
from here.recording.control import ControllableRecording, OpenedSource
from here.recording.journal import CaptureJournal
from here.recording.levels import SourceLevels, accumulate, block_levels
from here.recording.models import CaptureFailed
from here.recording.reservation import audio_reservation
from here.recording.service import start_recording
from here.transcription.service import TranscriptionPipelineError
from openai import APIError

BlockSink = Callable[[str, np.ndarray, int, int], None]
CaptureFactory = Callable[[StartRequest, BlockSink], ControllableRecording]
LiveFactory = Callable[[int, bool], LivePipeline]


class InvalidApplicationCommand(RuntimeError):
    pass


def _application_error_category(error: BaseException) -> str:
    while isinstance(error, (SessionProcessingFailed, TranscriptionPipelineError)):
        if error.__cause__ is None:
            break
        error = error.__cause__
    if isinstance(error, (ProviderConfigurationError, APIError)):
        return "provider"
    if isinstance(error, InvalidInput):
        return "invalid_input"
    if isinstance(error, (Conflict, NotFound, InvalidApplicationCommand, LeaseBusy)):
        return "conflict"
    return "io"


def _default_capture_factory(request: StartRequest, block_sink: BlockSink) -> ControllableRecording:
    return start_recording(
        request.source_mode.value,
        block_sink=block_sink,
        microphone_device_id=request.microphone_device_id,
        system_device_id=request.system_device_id,
        sessions_root=request.output_dir,
        offline_mode=request.mode if request.mode in {"audio_only", "local"} else None,
    )


class HereApplicationController:
    """Thread-safe application use case used directly by CLI and Qt adapters."""

    _STARTABLE = {
        ApplicationState.IDLE,
        ApplicationState.COMPLETED,
        ApplicationState.FAILED,
        ApplicationState.CANCELLED,
    }

    def __init__(
        self,
        *,
        capture_factory: CaptureFactory = _default_capture_factory,
        live_factory: LiveFactory | None = None,
        processor: SessionProcessor | None = None,
        memory_service: MemoryService | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capture_factory = capture_factory
        self._live_factory = live_factory
        self._memory = memory_service or MemoryService(get_data_dir())
        self._processor = processor or SessionProcessor(memory_service=self._memory)
        self._meeting_id: str | None = None
        self._retry_revision: str | None = None
        self._clock = clock
        self._monotonic = monotonic
        self._lock = threading.RLock()
        self._listeners: list[EventListener] = []
        self._snapshot = ApplicationSnapshot()
        self._capture: ControllableRecording | None = None
        self._live: LivePipeline | None = None
        self._request: StartRequest | None = None
        self._worker: threading.Thread | None = None
        self._completion: threading.Thread | None = None
        self._cancel_recording = False
        self._stop_requested = False
        self._processing_cancel = threading.Event()
        self._pause_started_at: datetime | None = None
        self._events: list[SessionEventMetadata] = []
        self._captured_seconds: dict[str, float] = {}
        self._pcm_frames: dict[str, int] = {}
        self._levels: SourceLevels = {}
        self._last_level_emitted = 0.0

    @property
    def memory_service(self) -> MemoryService:
        """Expose the actual application-owned catalog, including a custom root."""
        return self._memory

    @property
    def snapshot(self) -> ApplicationSnapshot:
        with self._lock:
            return self._snapshot

    def subscribe(self, listener: EventListener) -> Unsubscribe:
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def _emit(self, event: ApplicationEvent) -> None:
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                continue

    def _recorded_duration(self) -> float:
        return max(self._captured_seconds.values(), default=0.0)

    def _append_session_event(
        self,
        kind: str,
        *,
        details: dict[str, str | int | float | bool | None] | None = None,
    ) -> None:
        self._events.append(
            SessionEventMetadata(
                kind=kind,
                occurred_at=self._clock(),
                recorded_duration_seconds=self._recorded_duration(),
                total_paused_seconds=self._snapshot.total_paused_seconds,
                details=details or {},
            )
        )

    def _transition(
        self,
        state: ApplicationState,
        *,
        details: dict[str, str | int | float | bool | None] | None = None,
    ) -> None:
        with self._lock:
            previous = self._snapshot.state
            self._snapshot = replace(self._snapshot, state=state)
            event = ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=state,
                previous_state=previous,
                details=details or {},
            )
        self._emit(event)

    def start(self, request: StartRequest) -> None:
        with self._lock:
            if self._snapshot.state not in self._STARTABLE or not self._snapshot.worker_complete:
                raise InvalidApplicationCommand(
                    f"Cannot start while application is {self._snapshot.state.value}"
                )
            self._memory._register_sessions_root(request.output_dir)
            previous = self._snapshot.state
            started_at = self._clock()
            worker = threading.Thread(
                target=self._run_recording,
                daemon=True,
                name="here-application-job",
            )
            audio_reservation.acquire()
            self._request = request
            self._capture = None
            self._meeting_id = None
            self._live = None
            self._cancel_recording = False
            self._stop_requested = False
            self._processing_cancel.clear()
            self._pause_started_at = None
            self._events = []
            self._captured_seconds = {}
            self._pcm_frames = {}
            self._levels = {}
            self._last_level_emitted = 0.0
            self._snapshot = ApplicationSnapshot(
                state=ApplicationState.PREPARING,
                started_at=started_at,
                worker_complete=False,
            )
            event = ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=ApplicationState.PREPARING,
                previous_state=previous,
            )
            self._append_session_event("preparing")
            self._worker = worker
        self._emit(event)
        self._launch_worker(worker, release_audio=True)

    def _block_sink(self, label: str, data: np.ndarray, sample_rate: int, channels: int) -> None:
        del channels
        with self._lock:
            if self._cancel_recording or self._processing_cancel.is_set():
                return
            live = self._live
            # The helper keeps each WAV's sample rate fixed across device switches.
            # Match its integer timeline even when delayed PCM catches up to a tick.
            frames = self._pcm_frames.get(label, 0) + len(data)
            self._pcm_frames[label] = frames
        # A simultaneous pause/stop must not drop blocks already committed to disk.
        if live is not None:
            live.submit_block(label, data, sample_rate, data.shape[1] if data.ndim > 1 else 1)

        self._record_levels({label: block_levels(data)}, {label: frames / sample_rate}, pcm=True)

    def _record_levels(
        self, levels: SourceLevels, seconds: dict[str, float], *, pcm: bool = False
    ) -> None:
        now = self._monotonic()
        with self._lock:
            if self._cancel_recording or self._processing_cancel.is_set():
                return
            state = self._snapshot.state
            for label, (peak, rms) in levels.items():
                elapsed = seconds.get(label)
                if (
                    elapsed is None
                    or elapsed < 0
                    or not math.isfinite(elapsed)
                    or not math.isfinite(peak)
                    or not math.isfinite(rms)
                ):
                    continue
                if elapsed <= self._captured_seconds.get(label, -1.0):
                    continue
                self._captured_seconds[label] = elapsed
                if state is ApplicationState.RECORDING:
                    if pcm:
                        accumulate(self._levels, label, peak, rms)
                    else:
                        self._levels[label] = peak, rms
            if state is not ApplicationState.RECORDING or not self._levels:
                return
            if pcm and now - self._last_level_emitted < (1 / 15):
                return
            self._last_level_emitted = now
            combined = AudioLevel(
                source="combined",
                peak=max((level[0] for level in self._levels.values()), default=0.0),
                rms=max((level[1] for level in self._levels.values()), default=0.0),
            )
            source_levels = tuple(
                AudioLevel(source=src, peak=p, rms=r)
                for src, (p, r) in sorted(self._levels.items())
            )
            self._levels.clear()
        self._emit(
            ApplicationEvent(
                kind=EventKind.AUDIO_LEVEL,
                state=state,
                audio_level=combined,
                source_levels=source_levels,
            )
        )

    def _publish_text(self, text: str, final: bool) -> None:
        """Called on the transcription worker, never on the capture or GUI thread."""
        with self._lock:
            if self._cancel_recording or self._processing_cancel.is_set():
                return
            identity, request, state = self._meeting_id, self._request, self._snapshot.state
        saved = False
        if final and text.strip() and request is not None and identity:
            try:
                CaptureJournal.load(request.output_dir, identity).save_transcript(text)
                saved = True
            except (OSError, ValueError):
                # A busy scratch file must not abort audio or duplicate provider work.
                # The next confirmed update retries with the complete text.
                pass
        self._emit(
            ApplicationEvent(
                kind=EventKind.TRANSCRIPT_UPDATED,
                state=state,
                transcript_text=text,
                transcript_final=final,
                details={"checkpoint_saved": saved},
            )
        )

    def _start_pipeline(self, request: StartRequest, count: int) -> LivePipeline | None:
        if request.mode in {"audio_only", "local"}:
            return None
        if self._capture_factory is _default_capture_factory or self._live_factory is None:
            require_provider_key()
        if request.mode == "deferred":
            return None
        if self._live_factory is not None:
            return self._live_factory(count, request.use_alt_transcription_model)
        seconds = request.interval_seconds
        archive = LiveTranscriptionController(
            expected_source_count=count,
            use_alt_transcription_model=request.use_alt_transcription_model,
            chunking_config=ChunkingConfig(
                live_chunk_seconds=seconds,
                overlap_seconds=min(5, seconds // 10),
                silence_search_seconds=min(10, seconds / 10),
            ),
            glossary=request.glossary,
            on_text=None if request.mode == "realtime" else self._publish_text,
        )

        if request.mode != "realtime":
            return archive
        from here.transcription.dual_pipeline import DualRealtimePipeline
        from here.transcription.live_feed import LiveDictationFeed

        try:
            feed = LiveDictationFeed(
                expected_source_count=count,
                on_text=self._publish_text,
                glossary=request.glossary,
            )
        except Exception:
            # The optional live feed must never cost us the archive.
            from here import logging_setup

            logging_setup.halo_log("realtime_failed", mode="realtime")
            return archive
        return DualRealtimePipeline(archive=archive, live_feed=feed)

    @settings_operation
    @owned_job()
    def _run_recording(self) -> None:
        request = self._request
        assert request is not None
        capture_teardown_complete = False

        def finish_capture() -> None:
            if not capture_teardown_complete:
                return
            if (finished_identity := self._meeting_id) is not None:
                self._memory_action(
                    lambda: self._memory.finish_capture(
                        finished_identity, discard=self._cancel_recording
                    )
                )

        source_count = 2 if request.source_mode.value == "both" else 1
        try:
            # LIFO: native cleanup, catalog ownership, then capture exclusion.
            lease = CaptureLock(self._memory.data_dir).acquire()
            retain_for_job(lease.release)
            retain_for_job(finish_capture)
            live = self._start_pipeline(request, source_count)
            with self._lock:
                self._live = live
                if self._cancel_recording or self._processing_cancel.is_set():
                    self._abort_pipeline()
            capture = self._capture_factory(request, self._block_sink)
            if hasattr(capture, "on_levels"):
                capture.on_levels = self._record_levels
            if hasattr(capture, "on_sources_changed"):
                capture.on_sources_changed = lambda source, opened: self._sources_changed(
                    capture, source, opened, late=True
                )
            self._reserve_capture(getattr(capture, "meeting_id", None))
            with self._lock:
                self._capture = capture
                self._snapshot = replace(
                    self._snapshot, opened_sources=tuple(getattr(capture, "opened_sources", ()))
                )
                if self._cancel_recording:
                    capture.cancel()
                elif self._stop_requested:
                    capture.stop()
                else:
                    self._transition(
                        ApplicationState.RECORDING, details={"source_count": source_count}
                    )
                    self._append_session_event("recording", details={"source_count": source_count})

            session = capture.wait()
            if live is not None and (error := getattr(capture, "live_error", None)) is not None:
                live.invalidate(error)
            if not self._begin_processing():
                if live is not None:
                    live.abort()
                    live.cleanup()
                session.cleanup()
                self._transition(ApplicationState.CANCELLED, details={"recoverable": False})
                return

            artifacts = self._processor.process(
                session,
                request.output_dir,
                use_alt_transcription_model=request.use_alt_transcription_model,
                live_controller=live,
                mode=request.mode,
                glossary=request.glossary,
                cancel_event=self._processing_cancel,
                events=self._events,
                started_at=self._snapshot.started_at,
                total_paused_seconds=self._snapshot.total_paused_seconds,
            )
            self._persisted(artifacts.session_dir, recoverable=True)
            self._transition(ApplicationState.COMPLETED)
        except ProcessingCancelled as exc:
            self._persisted(exc.session_dir, recoverable=True)
            self._transition(ApplicationState.CANCELLED, details={"recoverable": True})
        except CaptureFailed as exc:
            with self._lock:
                live = self._live
                self._finish_pause()
                self._append_session_event(
                    "error", details={"stage": "capture", "type": type(exc).__name__}
                )
            if live is not None:
                live.abort()
                live.cleanup()
            if not self._begin_processing(details={"capture_failure": True}, startup_failure=exc):
                exc.session.cleanup()
                self._transition(ApplicationState.CANCELLED, details={"recoverable": False})
            else:
                try:
                    with (
                        self._processor._capture_failure_publication()
                        if isinstance(self._processor, SessionProcessor)
                        else nullcontext()
                    ):
                        artifacts = self._processor.persist_capture_failure(
                            exc,
                            request.output_dir,
                            use_alt_transcription_model=request.use_alt_transcription_model,
                            events=self._events,
                            started_at=self._snapshot.started_at,
                            total_paused_seconds=self._snapshot.total_paused_seconds,
                        )
                        self._finish_capture_failure(artifacts, exc)
                except Exception as persistence_error:
                    self._fail("capture_persistence", persistence_error)
        except SessionProcessingFailed as exc:
            with self._lock:
                live = self._live
            if live is not None:
                live.abort()
                live.cleanup()
            self._persisted(exc.session_dir, recoverable=exc.recoverable)
            self._fail("processing", exc)
        except Exception as exc:
            with self._lock:
                destructive_cancel = self._cancel_recording
                live = self._live
            if destructive_cancel:
                if live is not None:
                    live.abort()
                    live.cleanup()
                self._transition(ApplicationState.CANCELLED, details={"recoverable": False})
            else:
                if live is not None:
                    live.abort()
                    live.cleanup()
                self._fail("application_job", exc)
        finally:
            with self._lock:
                live = self._live
            if live is not None:
                live.abort()
                live.cleanup()
                wait_closed = getattr(live, "wait_closed", None)
                if wait_closed is not None:
                    wait_closed()
            with self._lock:
                self._capture = None
                self._live = None
            capture_teardown_complete = True

    def _launch_worker(self, worker: threading.Thread, *, release_audio: bool = False) -> None:
        # Start the observer first so a live worker always has a completion owner.
        launched = threading.Event()

        def finish(*, notify: bool = True) -> None:
            with self._lock:
                if release_audio:
                    audio_reservation.release()
                self._snapshot = replace(self._snapshot, worker_complete=True)
                event = ApplicationEvent(
                    kind=EventKind.WORKER_COMPLETED, state=self._snapshot.state
                )
            if notify:
                self._emit(event)

        def completed() -> None:
            launched.wait()
            if worker.ident is not None:
                worker.join()
                finish()

        try:
            observer = threading.Thread(target=completed, name="here-job-completion", daemon=True)
            observer.start()
            self._completion = observer
            worker.start()
        except Exception as exc:
            try:
                self._fail("worker_start", exc)
            finally:
                # The starting adapter still owns its launch lock here.
                # Its exception path observes worker_complete and closes admission.
                finish(notify=False)
            raise
        finally:
            launched.set()

    def _reserve_capture(self, identity: str | None) -> None:
        self._meeting_id = identity
        if identity is not None:
            started_at = self._snapshot.started_at
            self._memory_action(
                lambda: self._memory.begin_capture(
                    identity, started_at=started_at.isoformat() if started_at else None
                )
            )

    def _begin_processing(
        self,
        *,
        details: dict[str, str | int | float | bool | None] | None = None,
        startup_failure: CaptureFailed | None = None,
    ) -> bool:
        """Serialize accepted destructive cancellation against ownership handoff."""
        with self._lock:
            if self._cancel_recording:
                return False
            if self._meeting_id is None and startup_failure is not None:
                assert self._request is not None
                identity = startup_failure._take_startup_identity(self._request.output_dir)
                if identity is not None and identity not in self._memory._owners:
                    self._reserve_capture(identity)
            if (processing_identity := self._meeting_id) is not None:
                self._memory_action(
                    lambda: self._memory.set_status(processing_identity, "processing")
                )
            previous = self._snapshot.state
            self._snapshot = replace(self._snapshot, state=ApplicationState.PROCESSING)
            self._append_session_event("processing", details=details)
            event = ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=ApplicationState.PROCESSING,
                previous_state=previous,
                details=details or {},
            )
        self._emit(event)
        return True

    def _finish_capture_failure(self, artifacts: SessionArtifactPaths, exc: CaptureFailed) -> None:
        persisted = getattr(artifacts, "errors", None)
        metadata = next(
            (error for error in getattr(persisted, "errors", []) if error.stage == "capture"),
            None,
        )
        if metadata is None:
            metadata = error_metadata("capture", exc)
        error = ApplicationError(
            stage=metadata.stage,
            error_type=metadata.type,
            message=metadata.message,
            retryable=metadata.retryable,
            occurred_at=metadata.occurred_at,
            error_category=_application_error_category(exc),
        )
        with self._lock:
            cancelled = self._processing_cancel.is_set()
            if cancelled:
                self._processor.mark_capture_failure_cancelled(artifacts, events=self._events)
            previous = self._snapshot.state
            state = ApplicationState.CANCELLED if cancelled else ApplicationState.FAILED
            self._snapshot = replace(
                self._snapshot,
                state=state,
                session_id=artifacts.session_dir.name,
                session_dir=artifacts.session_dir,
                recoverable=True,
                last_error=None if cancelled else error,
            )
            events = [
                ApplicationEvent(
                    kind=EventKind.SESSION_PERSISTED,
                    state=previous,
                    session_dir=artifacts.session_dir,
                    details={"recoverable": True},
                )
            ]
            if not cancelled:
                events.append(
                    ApplicationEvent(
                        kind=EventKind.ERROR_RECORDED,
                        state=state,
                        previous_state=previous,
                        error=error,
                    )
                )
            events.append(
                ApplicationEvent(
                    kind=EventKind.STATE_CHANGED,
                    state=state,
                    previous_state=previous,
                    details={"recoverable": True} if cancelled else {},
                )
            )
        for event in events:
            self._emit(event)
            if event.kind is EventKind.SESSION_PERSISTED:
                self._ingest_persisted(artifacts.session_dir, previous)

    def _memory_action(self, action: Callable[[], object]) -> None:
        try:
            action()
        except Exception:
            # Capture and its journal remain authoritative if the library is busy.
            pass

    def _persisted(self, session_dir: Path, *, recoverable: bool) -> None:
        with self._lock:
            self._snapshot = replace(
                self._snapshot,
                session_id=session_dir.name,
                session_dir=session_dir,
                recoverable=recoverable,
            )
            state = self._snapshot.state
        self._emit(
            ApplicationEvent(
                kind=EventKind.SESSION_PERSISTED,
                state=state,
                session_dir=session_dir,
                details={"recoverable": recoverable},
            )
        )
        self._ingest_persisted(session_dir, state)

    def _ingest_persisted(self, session_dir: Path, state: ApplicationState) -> None:
        details: dict[str, str | int | float | bool | None]
        error_category = None
        try:
            result = (
                self._processor._take_catalog_result(session_dir)
                if isinstance(self._processor, SessionProcessor)
                else None
            )
            if result is None:
                if current_retry_selection() is not None:
                    raise LibraryError("Selected retry publication could not be verified")
                metadata = read_session_metadata(session_dir)
                result = SessionProcessor(memory_service=self._memory).publish_memory(
                    session_dir,
                    revision_of=self._retry_revision,
                    status_only=bool(
                        self._retry_revision
                        and metadata
                        and metadata.status in {"failed", "cancelled"}
                    ),
                )
            details = {"status": result.status, "meeting_id": result.meeting_id}
            if result.warnings:
                details["message"] = "; ".join(
                    str(getattr(item, "message", item)) for item in result.warnings
                )
            if result.status == "rejected":
                error_category = result.error_category or "io"
                details.update(
                    pending_recovery=True,
                    message="Audio guardado; biblioteca pendiente de recuperación local",
                )
        except Exception as exc:
            error_category = _application_error_category(exc)
            details = {
                "status": "rejected",
                "meeting_id": self._meeting_id,
                "pending_recovery": True,
                "message": "Audio guardado; biblioteca pendiente de recuperación local",
            }
        with self._lock:
            self._snapshot = replace(
                self._snapshot,
                memory_warning=(str(details["message"]) if details.get("message") else None),
                memory_error_category=error_category,
            )
        self._emit(
            ApplicationEvent(
                kind=EventKind.MEMORY_INGESTED,
                state=state,
                session_dir=session_dir,
                details=details,
            )
        )

    def _fail(self, stage: str, exc: BaseException) -> None:
        metadata = error_metadata(stage, exc)
        error = ApplicationError(
            stage=metadata.stage,
            error_type=metadata.type,
            message=metadata.message,
            retryable=metadata.retryable,
            occurred_at=metadata.occurred_at,
            error_category=_application_error_category(exc),
        )
        with self._lock:
            previous = self._snapshot.state
            self._snapshot = replace(
                self._snapshot,
                state=ApplicationState.FAILED,
                last_error=error,
            )
            self._append_session_event("error", details={"stage": stage, "type": error.error_type})
        self._emit(
            ApplicationEvent(
                kind=EventKind.ERROR_RECORDED,
                state=ApplicationState.FAILED,
                previous_state=previous,
                error=error,
            )
        )
        self._emit(
            ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=ApplicationState.FAILED,
                previous_state=previous,
            )
        )

    def switch_device(self, source: str, device_id: int | None) -> tuple[OpenedSource, ...]:
        if source not in {"microphone", "system audio"}:
            raise ValueError(f"Unknown audio source: {source}")
        active = {ApplicationState.RECORDING, ApplicationState.PAUSED}
        with self._lock:
            capture = self._capture
            if self._snapshot.state not in active or capture is None:
                raise InvalidApplicationCommand("Device switching requires active capture")
            switch = getattr(capture, "switch_device", None)
            if not callable(switch):
                raise InvalidApplicationCommand("Capture does not support device switching")

        # Keep stop and live audio delivery independent of the hardware open deadline.
        updated: tuple[OpenedSource, ...] = tuple(switch(source, device_id))
        return self._sources_changed(capture, source, updated, device_id=device_id)

    def _sources_changed(
        self,
        capture: ControllableRecording,
        source: str,
        updated: tuple[OpenedSource, ...],
        *,
        device_id: int | None = None,
        late: bool = False,
    ) -> tuple[OpenedSource, ...]:
        with self._lock:
            state = self._snapshot.state
            if self._capture is not capture or state not in {
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }:
                return updated
            # The helper can deliver a newer result before the waiting caller resumes.
            if hasattr(capture, "on_sources_changed"):
                latest = tuple(capture.opened_sources)
                if latest != updated and latest == self._snapshot.opened_sources:
                    return latest
                updated = latest
            opened = next(item for item in updated if item.label == source)
            if late:
                device_id = opened.device_index
            new_name = opened.device_name
            self._snapshot = replace(self._snapshot, opened_sources=updated)
            self._levels.pop(source, None)
            self._append_session_event(
                "device_switched",
                details={"source": source, "device_id": device_id, "device_name": new_name},
            )
        self._emit(
            ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=state,
                previous_state=state,
                details={"device_switched": source},
            )
        )
        return updated

    def pause(self) -> None:
        with self._lock:
            if self._snapshot.state is not ApplicationState.RECORDING or self._capture is None:
                raise InvalidApplicationCommand("Pause is only available while recording")
            self._capture.pause()
            self._levels.clear()
            self._pause_started_at = self._clock()
            self._append_session_event("paused")
        self._transition(ApplicationState.PAUSED)

    def _finish_pause(self) -> None:
        if self._pause_started_at is None:
            return
        paused_for = max(0.0, (self._clock() - self._pause_started_at).total_seconds())
        self._snapshot = replace(
            self._snapshot,
            total_paused_seconds=self._snapshot.total_paused_seconds + paused_for,
        )
        self._pause_started_at = None

    def resume(self) -> None:
        with self._lock:
            if self._snapshot.state is not ApplicationState.PAUSED or self._capture is None:
                raise InvalidApplicationCommand("Resume is only available while paused")
            self._capture.resume()
            self._finish_pause()
            self._append_session_event("resumed")
        self._transition(ApplicationState.RECORDING)

    def stop(self) -> None:
        with self._lock:
            state = self._snapshot.state
            if self._stop_requested or state in {
                ApplicationState.STOPPING,
                ApplicationState.PROCESSING,
            }:
                return
            if state not in {
                ApplicationState.PREPARING,
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }:
                raise InvalidApplicationCommand("Stop is only available during capture")
            self._stop_requested = True
            if state is ApplicationState.PAUSED:
                self._finish_pause()
            self._append_session_event("stopping")
            if self._capture is not None:
                self._capture.stop()
            self._transition(ApplicationState.STOPPING)

    def _abort_pipeline(self) -> None:
        # Nonblocking intent only. Joining the worker is reserved for teardown.
        request_abort = getattr(self._live, "request_abort", None)
        if request_abort is not None:
            request_abort()

    def cancel(self) -> None:
        with self._lock:
            state = self._snapshot.state
            if state in {
                ApplicationState.PREPARING,
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }:
                if state is ApplicationState.PAUSED:
                    self._finish_pause()
                self._cancel_recording = True
                self._abort_pipeline()
                self._append_session_event("recording_cancelled", details={"recoverable": False})
                if self._capture is not None:
                    self._capture.cancel()
                return
            if state in {ApplicationState.STOPPING, ApplicationState.PROCESSING}:
                self._processing_cancel.set()
                self._append_session_event("processing_cancelled", details={"recoverable": True})
                self._abort_pipeline()
                return
            raise InvalidApplicationCommand(f"Cannot cancel while application is {state.value}")

    def retry(self, session_dir: Path | None = None) -> None:
        with self._lock:
            if self._snapshot.has_active_work or not self._snapshot.worker_complete:
                raise InvalidApplicationCommand("Cannot retry while work is active")
            target = session_dir or self._snapshot.session_dir
            if target is None:
                raise InvalidApplicationCommand("No recoverable session is available")
            self._processing_cancel.clear()
            previous = self._snapshot.state
            self._snapshot = replace(
                self._snapshot,
                state=ApplicationState.PROCESSING,
                last_error=None,
                memory_warning=None,
                memory_error_category=None,
                worker_complete=False,
            )
            worker = threading.Thread(
                target=copy_context().run,
                args=(self._run_retry, target),
                daemon=True,
                name="here-application-retry",
            )
            self._worker = worker
        self._emit(
            ApplicationEvent(
                kind=EventKind.STATE_CHANGED,
                state=ApplicationState.PROCESSING,
                previous_state=previous,
                details={"retry": True},
            )
        )
        self._launch_worker(worker)

    def _run_retry(self, session_dir: Path) -> None:
        try:
            if current_retry_selection() is None:
                metadata = read_session_metadata(session_dir)
                try:
                    self._retry_revision = self._memory.active_revision(
                        metadata.meeting_id if metadata else None
                    )
                except Exception:
                    self._retry_revision = None
            artifacts = self._processor.retry(session_dir, cancel_event=self._processing_cancel)
            self._persisted(artifacts.session_dir, recoverable=True)
            self._transition(ApplicationState.COMPLETED, details={"retry": True})
        except ProcessingCancelled as exc:
            self._persisted(exc.session_dir, recoverable=True)
            self._transition(ApplicationState.CANCELLED, details={"recoverable": True})
        except SessionProcessingFailed as exc:
            self._persisted(exc.session_dir, recoverable=exc.recoverable)
            self._fail("retry", exc)
        except Exception as exc:
            self._fail("retry", exc)
        finally:
            self._retry_revision = None

    def wait_until_terminal(self, timeout: float | None = None) -> ApplicationSnapshot:
        with self._lock:
            worker = self._completion
        if worker is not None:
            worker.join(timeout)
            if worker.is_alive():
                raise TimeoutError("Timed out waiting for application job")
        return self.snapshot
