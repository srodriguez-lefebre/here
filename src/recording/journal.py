"""Owned capture storage. Checkpoints protect against process death, not power loss."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal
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
from pydantic import BaseModel, Field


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


def _invalidate(operation):
    """External edits invalidate the validation cache, including same-size edits."""

    def mutate(self, *args, **kwargs):
        self.history.dirty = True
        return operation(self, *args, **kwargs)

    return mutate


class _EventFields(dict):
    def __init__(self, fields: dict, history: _History):
        super().__init__(fields)
        self.history = history

    __setitem__ = _invalidate(dict.__setitem__)
    __delitem__ = _invalidate(dict.__delitem__)
    __ior__ = _invalidate(dict.__ior__)
    clear = _invalidate(dict.clear)
    pop = _invalidate(dict.pop)
    popitem = _invalidate(dict.popitem)
    setdefault = _invalidate(dict.setdefault)
    update = _invalidate(dict.update)


class _History(list[dict]):
    """Keep the public mutable list/dict contract. Internal writes replace whole records."""

    dirty = False

    def __init__(self) -> None:
        super().__init__()
        # Only validated, privately owned records may enter a disk snapshot.
        self.records: list[dict] = []

    @property
    def history(self) -> _History:
        return self

    __setitem__ = _invalidate(list.__setitem__)
    __delitem__ = _invalidate(list.__delitem__)
    __iadd__ = _invalidate(list.__iadd__)
    __imul__ = _invalidate(list.__imul__)
    append = _invalidate(list.append)
    clear = _invalidate(list.clear)
    extend = _invalidate(list.extend)
    insert = _invalidate(list.insert)
    pop = _invalidate(list.pop)
    remove = _invalidate(list.remove)
    reverse = _invalidate(list.reverse)
    sort = _invalidate(list.sort)

    def store(self, event: dict, index: int | None = None) -> None:
        from here.output.metadata import SessionEventMetadata

        SessionEventMetadata.model_validate(event)
        record = _EventFields(event, self)
        owned = event.copy()
        if "details" in event:
            dict.__setitem__(record, "details", _EventFields(event["details"], self))
            owned["details"] = event["details"].copy()
        if index is None:
            super().append(record)
            self.records.append(owned)
        else:
            super().__setitem__(index, record)
            self.records[index] = owned


_MAX_GAPS_PER_SOURCE = 32


class CaptureJournal:
    def __init__(self, root: Path, document: JournalDocument) -> None:
        self.root = root.absolute()
        self.document = document
        self._lock = threading.RLock()
        self._io = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._readers = 0
        self._worker: threading.Thread | None = None
        self._pending = False
        self._failure: Exception | None = None
        self._history = _History()
        self._gaps: dict[str, tuple[int, int, float]] = {}
        self._unflushed: dict[str, list[dict]] = {}
        self._live_checkpoint = LiveCheckpoint()
        self._owner: FileLease | None = None
        self.validate()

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

    def _validate_events(self) -> None:
        if self.document.events is self._history and not self._history.dirty:
            return
        history = _History()
        gaps: dict[str, tuple[int, int, float]] = {}
        for event in self.document.events:
            history.store(event)
            if event["kind"] == "scheduling_gap":
                source = event.get("details", {}).get("source")
                if isinstance(source, str):
                    count = gaps[source][0] if source in gaps else 0
                    gaps[source] = count + 1, len(history) - 1, float("-inf")
        self._history = history
        self.document.events = history
        self._gaps = gaps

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
    def load(cls, root: Path, capture_id: str) -> CaptureJournal:
        if str(UUID(capture_id)) != capture_id:
            raise UnsafeSessionPath("Invalid capture identity")
        path = session_artifact_path(root / ".captures" / capture_id, "journal.json")
        document = JournalDocument.model_validate_json(path.read_text(encoding="utf-8"))
        if document.capture_id != capture_id:
            raise UnsafeSessionPath("Capture identity disagrees with directory")
        return cls(root, document)

    def _publish(self, *, live: bool = False) -> None:
        # Serialize disk writers before taking a snapshot. An older live update
        # can never replace a newer synchronous close. Readers never take _io.
        with self._io:
            with self._lock:
                self._validate_events()
                self.document.updated_at = datetime.now().astimezone()
                snapshot = self.document.model_copy(
                    update={
                        "sources": [item.model_copy() for item in self.document.sources],
                        "events": self._history.records.copy(),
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
        with self._changed:
            if not self._readers:
                worker = threading.Thread(
                    target=self._publish_live, name="capture-journal", daemon=True
                )
                worker.start()
                self._worker = worker
            self._readers += 1

    def _stop_reader(self) -> None:
        with self._changed:
            self._readers -= 1
            if self._readers:
                return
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
            if self._worker is not None:
                self._pending = True
                self._changed.notify()
                return
        # Standalone writers have no device loop or publisher lifetime.
        self._publish(live=True)

    def open_writer(
        self, *, label: str, sample_rate: int, channels: int, device_name: str | None = None
    ) -> CaptureWriter:
        with self._lock:
            item = JournalSource(
                audio_file=f"source_{len(self.document.sources) + 1:02d}.wav",
                label=label,
                sample_rate=sample_rate,
                channels=channels,
                device_name=device_name,
            )
            self.document.sources.append(item)
        self._publish()
        return CaptureWriter(self, item)

    def event(self, kind: str, *, _elapsed: float = 0.0, **details: object) -> None:
        with self._lock:
            self._validate_events()
            # Gaps are positioned on their own WAV timeline, even if a second
            # reader has already advanced its header beyond this block.
            elapsed = _elapsed or max(
                (item.frames / item.sample_rate for item in self.document.sources), default=0.0
            )
            event = {
                "kind": kind,
                "occurred_at": datetime.now().astimezone().isoformat(),
                "recorded_duration_seconds": elapsed,
                "details": details,
            }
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
                self._history.store(event)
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
            self._history.store(self._combined_gap(self._history[index], event), index)
        else:
            index = len(self._history)
            self._history.store(event)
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
        with self._lock:
            self.document.state = "interrupted" if error else "closed"
        self.event(
            "capture_error" if error else "capture_stopped",
            error_type=type(error).__name__ if error else None,
            error_message=str(error) if error else None,
        )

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
        current = self.load(self.root, self.document.capture_id)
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
        for path in files:
            path.unlink(missing_ok=True)
        try:
            current.directory.rmdir()
        except OSError:
            pass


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
