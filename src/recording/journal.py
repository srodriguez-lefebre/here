"""Owned capture storage. Checkpoints protect against process death, not power loss."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from here.output.ownership import FileLease
from here.output.paths import (
    LiveCheckpoint,
    UnsafeSessionPath,
    session_artifact_path,
    validate_session_directory,
    write_artifact_text,
)
from here.recording.models import RecordedAudioSource, RecordingSession
from pydantic import BaseModel, Field, ValidationError


class JournalSource(BaseModel):
    audio_file: str
    label: str
    device_name: str | None = None
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    frames: int = Field(default=0, ge=0)


class JournalDocument(BaseModel):
    schema_version: Literal[1] = 1
    capture_id: str
    destination: str
    started_at: datetime
    updated_at: datetime
    state: Literal["capturing", "interrupted", "closed"] = "capturing"
    offline_mode: Literal["audio_only", "local"] | None = None
    sources: list[JournalSource] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)


_MAX_GAPS_PER_SOURCE = 32
_STAGE_NAME = re.compile(r"\.journal\.json\.[a-z0-9_]{8}\.stage")
_PendingStage = tuple[str, int, int]


def _same_value(value: Any, snapshot: Any) -> bool:
    """Compare journal data without numeric coercion or third-party equality."""
    kind = type(value)
    if kind is not type(snapshot):
        return False
    if kind is dict:
        if len(value) != len(snapshot):
            return False
        for key, item in value.items():
            if type(key) is not str or key not in snapshot or not _same_value(item, snapshot[key]):
                return False
        return True
    if kind is list or kind is tuple:
        return len(value) == len(snapshot) and all(
            _same_value(a, b) for a, b in zip(value, snapshot)
        )
    if kind is float:
        return math.isfinite(value) and value == snapshot
    return (kind is str or kind is int or kind is bool or value is None) and value == snapshot


def _matches_capture_event(event: dict) -> bool:
    """Match the exact fields emitted by _new_event and the Windows readers."""
    if {key: type(value) for key, value in event.items()} != {
        "kind": str,
        "occurred_at": str,
        "recorded_duration_seconds": float,
        "details": dict,
    }:
        return False
    details: dict = event["details"]
    fields = {key: type(value) for key, value in details.items()}
    match event["kind"]:
        case "capture_stopped":
            return details == {"error_type": None, "error_message": None}
        case "capture_error":
            return fields == {"error_type": str, "error_message": str}
        case "paused" | "resumed":
            return fields == {"source": str, "frames": int}
        case "scheduling_gap":
            # Only merged gaps have a count. max(0, remaining) can emit integer zero.
            if fields.get("gap_count") is int:
                del fields["gap_count"]
            return fields == {
                "source": str,
                "gap_seconds": float,
                "inserted_silence_frames": int,
                "omitted_seconds": int if _same_value(details.get("omitted_seconds"), 0) else float,
            }
        case "device_switched":
            return fields == {
                "source": str,
                "previous_device": str,
                "device_name": str,
                "device_index": int,
                "device_sample_rate": int,
                "device_channels": int,
            }
        case _:
            return False


class _JournalCheckpoint(LiveCheckpoint):
    def __init__(self) -> None:
        super().__init__()
        self.protected: set[Path] = set()

    def pending_identity(self) -> _PendingStage | None:
        if self._pending is None:
            return None
        path, identity = self._pending
        return path.name, identity.st_dev, identity.st_ino

    def cleanup(self) -> bool:
        # Only LiveCheckpoint can unlink a known stage by its original identity.
        # Remember surviving paths even if cleanup forgets a replaced pending file
        # during an earlier checkpoint, before discard is requested.
        pending = self._pending
        cleaned = super().cleanup()
        if pending:
            path, _ = pending
            if not cleaned or path.exists():
                self.protected.add(path)
            else:
                self.protected.discard(path)
        return cleaned


class CaptureJournal:
    def __init__(self, root: Path, document: JournalDocument) -> None:
        self.root = root.absolute()
        self.document = document
        self._lock = threading.RLock()
        self._lifecycle = threading.Lock()
        self._live_closed = False
        self._discarded = False
        self._io = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._readers = 0
        self._worker: threading.Thread | None = None
        self._pending = False
        self._failure: Exception | None = None
        self._validated: list[dict] = []
        self._gaps: dict[str, tuple[int, int, float]] = {}
        self._unflushed: dict[str, list[dict]] = {}
        self._live_checkpoint = _JournalCheckpoint()
        self._inherited_stages: frozenset[str] = frozenset()
        self._inherited_pending: _PendingStage | None = None
        self._owner: FileLease | None = None
        self.validate()

    @property
    def protected_stages(self) -> frozenset[str]:
        """Carry exclusions across helper exit and session reloads, never paths to delete."""
        return self._inherited_stages.union(path.name for path in self._live_checkpoint.protected)

    def stage_report(self) -> dict:
        # An original still held open at helper exit may become removable when
        # Windows releases the handles. Its name alone must never authorize removal.
        pending = self._live_checkpoint.pending_identity()
        protected = self.protected_stages
        if pending is not None:
            protected = protected.difference([pending[0]])
        return {"protected_stages": sorted(protected), "pending_stage": pending}

    @property
    def directory(self) -> Path:
        return self.root / ".captures" / self.document.capture_id

    @property
    def destination(self) -> Path:
        self.validate()
        return self.root / self.document.destination

    def validate(self) -> None:
        with self._lock:
            self._validate_events()
        self._validate_paths(self.document)

    @staticmethod
    def _validated_copy(event: dict) -> dict:
        from here.output.metadata import SessionEventMetadata

        # Validate the actual private copy that will be published. In particular,
        # the mutable details dictionary must not alias the public document.
        owned = deepcopy(event)
        SessionEventMetadata.model_validate(owned)
        # Metadata allows booleans in generic details. A WAV frame count must
        # actually be an integer, and the snapshot must survive JSON encoding.
        details = owned.get("details", {})
        if "frames" in details and type(details["frames"]) is not int:
            raise ValidationError.from_exception_data(
                "SessionEventMetadata",
                [{"type": "int_type", "loc": ("details", "frames"), "input": details["frames"]}],
            )
        if not _same_value(event, owned):
            raise ValidationError.from_exception_data(
                "SessionEventMetadata",
                [
                    {
                        "type": "value_error",
                        "loc": (),
                        "input": event,
                        "ctx": {"error": ValueError("Expected finite journal values")},
                    }
                ],
            )
        return owned

    def _validate_events(self) -> None:
        events = self.document.events
        if _same_value(events, self._validated):
            return
        # Public lists and dictionaries may be edited through base class methods.
        # Compare their contents, revalidating only new or changed records.
        validated: list[dict] = []
        gaps: dict[str, tuple[int, int, float]] = {}
        for index, event in enumerate(events):
            if index < len(self._validated) and _same_value(event, self._validated[index]):
                record = self._validated[index]
            else:
                record = self._validated_copy(event)
            validated.append(record)
            if record["kind"] == "scheduling_gap":
                source = record.get("details", {}).get("source")
                if isinstance(source, str):
                    count = gaps[source][0] if source in gaps else 0
                    gaps[source] = count + 1, index, record["recorded_duration_seconds"]
        self._validated = validated
        self._gaps = gaps

    def _store_event(self, event: dict, index: int | None = None) -> None:
        owned = self._validated_copy(event)
        if index is None:
            self.document.events.append(event)
            self._validated.append(owned)
        else:
            self.document.events[index] = event
            self._validated[index] = owned

    def _validate_paths(self, document: JournalDocument) -> None:
        if str(UUID(document.capture_id)) != document.capture_id:
            raise UnsafeSessionPath("Invalid capture identity")
        directory = self.root / ".captures" / document.capture_id
        validate_session_directory(directory)
        # Validate a directory name using the filename rules before directory checks.
        name = document.destination
        expected_name = f"{document.started_at:%Y%m%d_%H%M%S}_{document.capture_id}"
        if name != expected_name:
            raise UnsafeSessionPath("Capture destination disagrees with reserved identity")
        session_artifact_path(self.root / ".captures", name)
        if name.startswith("."):
            raise UnsafeSessionPath("Invalid capture destination")
        validate_session_directory(self.root / name)
        session_artifact_path(directory, "journal.json")
        names = [item.audio_file for item in document.sources]
        if len(names) != len(set(names)):
            raise UnsafeSessionPath("Duplicate capture source")
        for name in names:
            session_artifact_path(directory, name)

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        owned: bool = False,
        offline_mode: Literal["audio_only", "local"] | None = None,
    ) -> CaptureJournal:
        now = datetime.now().astimezone()
        identity = str(uuid4())
        journal = cls(
            root,
            JournalDocument(
                capture_id=identity,
                offline_mode=offline_mode,
                destination=f"{now:%Y%m%d_%H%M%S}_{identity}",
                started_at=now,
                updated_at=now,
            ),
        )
        if owned:
            path = cls.owner_path(root, identity)
            path.parent.mkdir(parents=True, exist_ok=True)
            journal._owner = FileLease(path)
        try:
            journal.directory.mkdir(parents=True)
            journal._publish()
        except BaseException:
            journal.release_ownership()
            raise
        return journal

    @staticmethod
    def owner_path(root: Path, capture_id: str) -> Path:
        if str(UUID(capture_id)) != capture_id:
            raise UnsafeSessionPath("Invalid capture identity")
        return session_artifact_path(root / ".capture_owners", f"{capture_id}.lock")

    def release_ownership(self) -> None:
        if self._owner is not None:
            self._owner.close()

    @classmethod
    def load(
        cls,
        root: Path,
        capture_id: str,
        *,
        protected_stages: Iterable[str] = (),
        pending_stage: _PendingStage | None = None,
    ) -> CaptureJournal:
        if str(UUID(capture_id)) != capture_id:
            raise UnsafeSessionPath("Invalid capture identity")
        path = session_artifact_path(root / ".captures" / capture_id, "journal.json")
        document = JournalDocument.model_validate_json(path.read_text(encoding="utf-8"))
        if document.capture_id != capture_id:
            raise UnsafeSessionPath("Capture identity disagrees with directory")
        journal = cls(root, document)
        journal._inherited_stages = frozenset(
            name
            for name in protected_stages
            if isinstance(name, str) and _STAGE_NAME.fullmatch(name)
        )
        journal._inherited_pending = pending_stage
        return journal

    def _publish(self, *, live: bool = False) -> None:
        # Serialize disk writers before taking a snapshot. An older live update
        # can never replace a newer synchronous close. Readers never take _io.
        with self._io:
            with self._lock:
                if self._discarded or (live and self._live_closed):
                    return
                self._validate_events()
                self.document.updated_at = datetime.now().astimezone()
                snapshot = self.document.model_copy(
                    update={
                        "sources": [item.model_copy() for item in self.document.sources],
                        "events": self._validated.copy(),
                    }
                )
            self._validate_paths(snapshot)
            path = self.root / ".captures" / snapshot.capture_id / "journal.json"
            content = snapshot.model_dump_json(indent=2)
            if live:
                self._live_checkpoint.publish(path, content)
            else:
                self._live_checkpoint.cleanup()
                write_artifact_text(path, content)

    def _start_reader(self) -> None:
        with self._lifecycle, self._changed:
            if self._live_closed:
                raise RuntimeError("Capture has ended")
            if not self._readers:
                worker = threading.Thread(
                    target=self._publish_live, name="capture-journal", daemon=True
                )
                worker.start()
                self._worker = worker
            self._readers += 1

    def _stop_reader(self) -> None:
        with self._lifecycle:
            self._readers -= 1
            if not self._readers:
                self._stop_publisher()

    def _stop_publisher(self, *, final: bool = False, discard: bool = False) -> None:
        # Serialize joins with reader registration and terminal operations. The
        # worker itself never takes _lifecycle and may still need _lock or _io.
        with self._changed:
            if final:
                self._live_closed = True
            if discard:
                self._discarded = True
            worker, self._worker = self._worker, None
            self._pending = False  # The final synchronous checkpoint supersedes it.
            self._changed.notify()
        if worker is not None:
            worker.join()

    def _publish_live(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._pending or self._worker is not threading.current_thread()
                )
                if self._worker is not threading.current_thread():
                    return
                self._pending = False
            try:
                self._publish(live=True)
            except Exception as exc:
                with self._lock:
                    self._failure = exc
                return

    def _request_live(self) -> None:
        with self._changed:
            if self._failure is not None:
                raise self._failure
            if self._live_closed:
                return
            if self._worker is not None:
                self._pending = True
                self._changed.notify()
                return
        # Standalone writers have no device loop or publisher lifetime.
        self._publish(live=True)

    def open_writer(
        self, *, label: str, sample_rate: int, channels: int, device_name: str | None = None
    ) -> CaptureWriter:
        with self._lifecycle:
            if self._live_closed:
                raise RuntimeError("Capture has ended")
            item = JournalSource(
                audio_file=f"source_{len(self.document.sources) + 1:02d}.wav",
                label=label,
                sample_rate=sample_rate,
                channels=channels,
                device_name=device_name,
            )
            with self._lock:
                self.document.sources.append(item)
            self._publish()
            return CaptureWriter(self, item)

    def _new_event(self, kind: str, details: dict, elapsed: float = 0.0) -> dict:
        return {
            "kind": kind,
            "occurred_at": datetime.now().astimezone().isoformat(),
            # A gap uses its own WAV timeline, even if another reader is ahead.
            "recorded_duration_seconds": elapsed
            or max((item.frames / item.sample_rate for item in self.document.sources), default=0.0),
            "details": details,
        }

    def event(self, kind: str, *, _elapsed: float = 0.0, **details: object) -> None:
        with self._lock:
            self._validate_events()
            event = self._new_event(kind, details, _elapsed)
            live = self.document.state == "capturing"
            if kind == "scheduling_gap" and isinstance(details.get("source"), str):
                source = str(details["source"])
                if live and self._readers and _elapsed:
                    # A checkpoint from the other reader must not advertise
                    # silence that is still beyond this WAV's readable header.
                    from here.output.metadata import SessionEventMetadata

                    SessionEventMetadata.model_validate(event)
                    pending = self._unflushed.setdefault(source, [])
                    if len(pending) == _MAX_GAPS_PER_SOURCE:
                        pending[-1] = self._combined_gap(pending[-1], event)
                    else:
                        pending.append(event)
                    return
                self._record_gap(event, source)
            else:
                self._store_event(event)
        if live and kind != "paused":
            self._request_live()
        else:
            self._publish(live=live)

    @staticmethod
    def _combined_gap(first: dict, event: dict) -> dict:
        totals = first["details"].copy()
        for key in ("gap_seconds", "inserted_silence_frames", "omitted_seconds"):
            totals[key] = totals.get(key, 0) + event["details"][key]
        totals["gap_count"] = totals.get("gap_count", 1) + event["details"].get("gap_count", 1)
        return {**first, "details": totals}

    def _record_gap(self, event: dict, source: str) -> None:
        # Interleaved sources have independent bursts. Retain the first timestamp
        # and exact totals, rolling overflow into the last per-source summary.
        elapsed = event["recorded_duration_seconds"]
        count, index, last = self._gaps.get(source, (0, -1, float("-inf")))
        # Keep distinct frame positions: even one real block between two gaps
        # matters when recovering the length of the initial silent prefix.
        if count >= _MAX_GAPS_PER_SOURCE or elapsed == last:
            self._store_event(self._combined_gap(self._validated[index], event), index)
        else:
            index = len(self._validated)
            self._store_event(event)
            count += 1
        self._gaps[source] = count, index, elapsed

    def _header_updated(self, source: JournalSource, frames: int) -> None:
        with self._lock:
            source.frames = frames
            if source.label in self._unflushed:
                self._validate_events()
                for gap in self._unflushed.pop(source.label):
                    self._record_gap(gap, source.label)

    def finish(self, error: BaseException | None = None) -> None:
        with self._lifecycle:
            self._stop_publisher(final=True)
            # Only after join is it safe to decide whether capture succeeded.
            failure = self._failure
            causes = [error if error is not None else failure]
            if error is not None and failure is not None and error is not failure:
                # The caller already owns the primary capture error. Persist both
                # in one checkpoint without replacing it with a secondary error.
                causes.append(failure)
            with self._lock:
                self._validate_events()
                self.document.state = "interrupted" if causes[0] is not None else "closed"
                for cause in causes:
                    details = {
                        "error_type": type(cause).__name__ if cause is not None else None,
                        "error_message": str(cause) if cause is not None else None,
                    }
                    kind = "capture_error" if cause is not None else "capture_stopped"
                    self._store_event(self._new_event(kind, details))
            self._publish()
            if failure is not None and error is None:
                raise failure

    def _startup_identity(self, root: Path, session: RecordingSession) -> str | None:
        """Verify finalized PCM against the originating parent-owned native lease."""
        owner = self._owner
        journal = session.journal
        identity = self.document.capture_id
        if (
            self.root != root.absolute()
            or owner is None
            or owner.stream.closed
            or journal is None
            or journal.root != self.root
            or session.meeting_id != identity
        ):
            return None
        path = self.owner_path(self.root, identity)
        if owner.path != path or not os.path.samestat(
            os.fstat(owner.stream.fileno()), path.lstat()
        ):
            return None
        current = self.recording_session()
        if (
            current.journal is None
            or current.journal.document.state != "interrupted"
            or current.journal.document != journal.document
            or current.sources != session.sources
            or not any(source.frames > 0 for source in current.sources)
        ):
            return None
        return identity

    def recording_session(self) -> RecordingSession:
        current = self.load(
            self.root,
            self.document.capture_id,
            protected_stages=self.protected_stages,
            pending_stage=self._inherited_pending,
        )
        sources = []
        for item in current.document.sources:
            path = session_artifact_path(current.directory, item.audio_file)
            if not path.exists() and item.frames == 0:
                continue
            info = sf.info(path)
            if (info.samplerate, info.channels) != (
                item.sample_rate,
                item.channels,
            ) or info.frames < item.frames:
                raise ValueError("Capture WAV geometry disagrees with journal")
            # A kill after the header update but before journal replace can leave more
            # valid frames than advertised. The actual closed/readable WAV is evidence.
            sources.append(
                RecordedAudioSource(
                    path, info.samplerate, info.channels, info.frames, item.label, item.device_name
                )
            )
        return RecordingSession(sources, journal=current, meeting_id=current.document.capture_id)

    def save_transcript(self, cumulative_text: str) -> None:
        """Atomically replace the last confirmed draft in this capture's private directory."""
        write_artifact_text(
            session_artifact_path(self.directory, "transcript.partial.txt"), cumulative_text
        )

    def discard(self) -> None:
        with self._lifecycle:
            self._stop_publisher(final=True, discard=True)
            # Also wait for synchronous publishers before removing any artifacts.
            with self._io:
                self._discard_files()

    def _discard_files(self) -> None:
        if not self.directory.exists():
            return
        current = self.load(self.root, self.document.capture_id)
        # Check all entries before deleting any; unknown files are preserved.
        current.recording_session()
        files = [
            session_artifact_path(current.directory, source.audio_file)
            for source in current.document.sources
        ]
        files.append(session_artifact_path(current.directory, "transcript.partial.txt"))
        files.append(session_artifact_path(current.directory, "journal.json"))
        self._live_checkpoint.cleanup()
        protected = self.protected_stages
        # A killed helper leaves no in-memory identity. A tempfile name alone
        # cannot establish ownership, even inside the capture directory.
        stages = [
            session_artifact_path(current.directory, entry.name)
            for entry in current.directory.iterdir()
            if _STAGE_NAME.fullmatch(entry.name) and entry.name not in protected
        ]
        for stage in stages:
            current._discard_orphan(stage, self._inherited_pending)
        for path in files:
            path.unlink(missing_ok=True)
        try:
            current.directory.rmdir()
        except OSError:
            pass

    def _discard_orphan(self, stage: Path, pending: _PendingStage | None) -> None:
        try:
            with stage.open("rb") as stream:
                identity = os.fstat(stream.fileno())
                if (
                    pending
                    and pending[0] == stage.name
                    and (identity.st_dev != pending[1] or identity.st_ino != pending[2])
                ):
                    return
                text = stream.read().decode("utf-8")
                candidate = JournalDocument.model_validate_json(text, strict=True, extra="forbid")
            if (
                candidate.capture_id != self.document.capture_id
                or candidate.destination != self.document.destination
                or candidate.model_fields_set != JournalDocument.model_fields.keys()
                or not self._matches_stage_events(candidate)
            ):
                return
            if candidate.state != "capturing" and not self._matches_finish(candidate):
                return
            # Both publishers use indent=2. Path.write_text translates LF to CRLF on Windows.
            canonical = candidate.model_dump_json(indent=2)
            if text != canonical and text != canonical.replace("\n", os.linesep):
                return
            # JournalDocument leaves event schemas and managed paths to the journal.
            CaptureJournal(self.root, candidate)
        except (OSError, ValueError):
            return
        path = session_artifact_path(self.directory, stage.name)
        if identity.st_ino and os.path.samestat(identity, path.lstat()):
            path.unlink()

    def _matches_stage_events(self, candidate: JournalDocument) -> bool:
        # An older journal may contain other event formats. Only trust those
        # verbatim, and never exempt terminal events in a finish() snapshot.
        recorded = self.document.events
        for index, event in enumerate(candidate.events):
            if _matches_capture_event(event):
                continue
            if candidate.state != "capturing" and event.get("kind") in (
                "capture_stopped",
                "capture_error",
            ):
                return False
            if index < len(recorded) and _same_value(event, recorded[index]):
                continue
            if not any(_same_value(event, previous) for previous in recorded):
                return False
        return True

    def _matches_finish(self, candidate: JournalDocument) -> bool:
        """Recognize finish() interrupted between writing the stage and replacing the journal."""
        current = self.document
        expected = "capture_stopped" if candidate.state == "closed" else "capture_error"
        return (
            current.state == "capturing"
            and candidate.started_at == current.started_at
            and candidate.updated_at.tzinfo is not None
            and current.updated_at.tzinfo is not None
            and candidate.updated_at >= current.updated_at
            and bool(candidate.events)
            and candidate.events[-1].get("kind") == expected
        )


class CaptureWriter:
    """write/checkpoint/close are serialized on the source's capture thread."""

    def __init__(self, journal: CaptureJournal, source: JournalSource) -> None:
        self.journal = journal
        self.source = source
        self.path = session_artifact_path(journal.directory, source.audio_file)
        self._writer = sf.SoundFile(
            self.path,
            mode="w",
            samplerate=source.sample_rate,
            channels=source.channels,
            subtype="PCM_16",
        )
        self._frames = 0
        self._checkpoint_at = time.monotonic()
        self._reading = False

    def start_reader(self) -> None:
        self.journal._start_reader()
        self._reading = True

    def write(self, block: np.ndarray) -> None:
        session_artifact_path(self.journal.directory, self.source.audio_file)
        self._writer.write(block)
        self._frames += len(block)
        if time.monotonic() - self._checkpoint_at >= 0.5:
            self.checkpoint(live=True)

    def _update_header(self) -> None:
        session_artifact_path(self.journal.directory, self.source.audio_file)
        self._writer.flush()
        # libsndfile 1.2.2 sndfile.h: SFC_UPDATE_HEADER_NOW = 0x1060.
        # SoundFile exposes sf_command via its FFI but not this enum constant.
        # The documented success return is zero (not SF_TRUE).
        result = sf._snd.sf_command(self._writer._file, 0x1060, sf._ffi.NULL, 0)
        if result != 0 or sf._snd.sf_error(self._writer._file):
            raise OSError("WAV header checkpoint failed")
        self._writer.flush()
        self.journal._header_updated(self.source, self._frames)
        self._checkpoint_at = time.monotonic()

    def checkpoint(self, *, live: bool = False, publish: bool = True) -> None:
        self._update_header()
        if not live:
            self.journal._publish()
            if self.journal._failure is not None:
                raise self.journal._failure
        elif publish:
            self.journal._request_live()

    def close(self) -> None:
        if self._writer.closed:
            return
        try:
            try:
                self._update_header()
            finally:
                if self._reading:
                    self.journal._stop_reader()
                    self._reading = False
            self.journal._publish()
            if self.journal._failure is not None:
                raise self.journal._failure
        finally:
            self._writer.close()
