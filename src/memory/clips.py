"""Offline import, verified WAV resolution and privacy-preserving frame selection."""

from __future__ import annotations

import math
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from here.memory.artifacts import file_hash, managed_path
from here.memory.models import Meeting, MeetingPatch, Segment
from here.memory.service import MemoryService
from here.output.session_writer import write_session_artifacts
from here.recording.models import RecordedAudioSource, RecordingSession
from here.transcription.client import TranscriptionResult, resolve_transcription_models
from here.transcription.service import transcribe_recording_session

type Frames = list[tuple[int, int]]
type Times = Iterable[tuple[float, float]]


@dataclass(frozen=True)
class Source:
    meeting: Meeting
    path: Path
    rate: int
    frames: int
    peaks: tuple[float, ...]
    segments: tuple[Segment, ...]

    @property
    def duration(self) -> float:
        return self.frames / self.rate


def load_audio(root: Path, meeting_id: str) -> Source:
    service = MemoryService(root)
    detail = service.get_meeting(meeting_id)
    active = detail.meeting.active_revision_id
    revision = next((r for r in detail.revisions if r.id == active), None)
    path: Path | None
    # An audio-only recording keeps its original asset when the first transcript
    # deduplicates the WAV. Require the explicit revision link after that point.
    standalone = len(detail.audio_assets) == 1 and (
        (active is None and not detail.revisions)
        or (
            revision is not None
            and detail.audio_assets[0].relative_path == f"meetings/{meeting_id}/audio.wav"
            and [
                link.asset_id for link in detail.revision_audio_assets if link.revision_id == active
            ]
            == [detail.audio_assets[0].id]
        )
    )
    if standalone:
        asset = detail.audio_assets[0]
        relative = PurePosixPath(asset.relative_path)
        if (
            asset.meeting_id != meeting_id
            or asset.status != "available"
            or relative.parts[:2] != ("meetings", meeting_id)
            or relative.suffix.lower() != ".wav"
        ):
            raise ValueError("Invalid audio-only reference")
        path = managed_path(root, asset.relative_path)
        if path.stat().st_size != asset.size_bytes or file_hash(path) != asset.sha256:
            raise ValueError("Modified audio-only source")
    elif revision is not None:
        with service._read_operation() as repo:
            path = service._citation_audio(repo, revision)
    else:
        raise ValueError("Missing audio authority")
    if not path:
        raise ValueError("Missing or unverified audio")
    with sf.SoundFile(path) as wav:
        if not wav.frames:
            raise ValueError("Empty audio")
        step = math.ceil(wav.frames / 480)
        peaks = tuple(
            float(np.max(np.abs(block))) for block in wav.blocks(blocksize=step, dtype="float32")
        )
        return Source(
            detail.meeting,
            path,
            wav.samplerate,
            wav.frames,
            peaks,
            tuple(s for s in detail.segments if s.revision_id == active and s.start_ms is not None),
        )


def public_frames(rate: int, frames: int, requested: Times, private: Times) -> Frames:
    """Union requests and subtract private samples, rounding redactions outwards."""

    def union(spans: Times, redact: bool) -> Frames:
        result: Frames = []
        for a, b in sorted(spans):
            if not 0 <= a < b or not math.isfinite(b):
                raise ValueError("Invalid interval")
            start = (math.floor if redact else math.ceil)(a * rate)
            end = min(frames, (math.ceil if redact else math.floor)(b * rate))
            if end <= start:
                continue
            if result and start <= result[-1][1]:
                result[-1] = result[-1][0], max(end, result[-1][1])
            else:
                result.append((start, end))
        return result

    kept = union(requested, False)
    for start, end in union(private, True):
        kept = [(x, y) for a, b in kept for x, y in ((a, min(start, b)), (max(a, end), b)) if x < y]
    if not kept:
        raise ValueError("No public audio")
    return kept


def write_clip(path: Path, destination: Path, spans: Frames) -> None:
    with sf.SoundFile(path) as source, TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder) / "clip.wav"
        with sf.SoundFile(staged, "w", source.samplerate, source.channels) as output:
            for start, end in spans:
                if not 0 <= start < end <= source.frames:
                    raise ValueError("Invalid frame range")
                source.seek(start)
                for block in source.blocks(blocksize=65536, frames=end - start, dtype="float32"):
                    output.write(block)
        with staged.open("rb+") as handle:
            os.fsync(handle.fileno())
        if os.name == "nt":
            staged.rename(destination)
        else:
            os.link(staged, destination)


def _session(path: Path, mid: str) -> RecordingSession:
    info = sf.info(path)
    return RecordingSession(
        [RecordedAudioSource(path, info.samplerate, info.channels, info.frames, "audio")],
        meeting_id=mid,
    )


def _publish(
    root: Path,
    wav: Path,
    model: str,
    started: datetime,
    meeting: Meeting | None = None,
    result: TranscriptionResult | None = None,
) -> str:
    mid = meeting.id if meeting else str(uuid4())
    # Naive import times leave unknown capture dates unspecified in the catalog.
    ended = datetime.now()
    if meeting and meeting.completed_at:
        ended = datetime.fromisoformat(meeting.completed_at)
    if meeting and meeting.started_at:
        started = datetime.fromisoformat(meeting.started_at)
    write_session_artifacts(
        session=_session(wav, mid),
        target_dir=wav.parent.parent,
        session_dir=wav.parent,
        started_at=started,
        completed_at=ended,
        transcription_model=model,
        cleanup_model="",
        cleanup_enabled=False,
        alt_model_used=False,
        live_pipeline_attempted=False,
        live_pipeline_used=False,
        fallback_used=False,
        recoverable_audio=wav.name,
        raw_transcript_text=result.raw_text if result else None,
        transcript_text=result.final_text if result else None,
        segments=result.segments or None if result else None,
        chunks=result.chunks if result else None,
        total_paused_seconds=meeting.paused_ms / 1000 if meeting else 0,
    )
    service = MemoryService(root)
    publication = service.ingest_session(
        wav.parent, revision_of=meeting.active_revision_id if meeting else None
    )
    if publication.status == "rejected" or publication.meeting_id != mid:
        raise ValueError("Could not publish audio")
    if meeting and not meeting.title:
        # The normal session importer uses the source folder as its default
        # title. Never expose the temporary folder or overwrite a concurrent edit.
        saved = service.get_meeting(mid).meeting
        if saved.title == wav.parent.name:
            service.update_meeting(mid, MeetingPatch(title=""), saved.row_version)
    return mid


def import_audio(root: Path, path: Path) -> str:
    if (
        path.drive.startswith("\\\\")
        or any(p.is_symlink() or p.is_junction() for p in (path, *path.parents))
        or not path.is_file()
    ):
        raise ValueError("Only regular files can be imported")
    started = datetime.now()
    with TemporaryDirectory() as folder:
        wav = Path(folder) / "audio.wav"
        with sf.SoundFile(path) as source:
            if not source.frames or source.channels > 8:
                raise ValueError("Unsupported audio")
            with sf.SoundFile(wav, "w", source.samplerate, source.channels) as output:
                for block in source.blocks(blocksize=65536, dtype="float32"):
                    output.write(block)
        mid = _publish(root, wav, "local-import", started)
    service = MemoryService(root)
    service.update_meeting(
        mid, MeetingPatch(title=path.stem), service.get_meeting(mid).meeting.row_version
    )
    return mid


def transcribe_audio(root: Path, source: Source, spans: Frames, local: bool) -> str:
    """Only a complete, uncut recording can become a timed catalog revision."""
    started = datetime.now()
    full = spans == [(0, source.frames)]
    with TemporaryDirectory() as folder:
        wav = Path(folder) / "audio.wav"
        if full:
            shutil.copyfile(source.path, wav)
        else:
            write_clip(source.path, wav, spans)
        if local:
            from importlib import import_module

            model = "whisper.cpp"
            result = import_module("here.transcription.local_engine").transcribe_local(wav)
        else:
            model, _, _ = resolve_transcription_models(
                transcription_model=None, cleanup_model=None, skip_cleanup=True
            )
            result = transcribe_recording_session(
                _session(wav, source.meeting.id), transcription_model=model, skip_cleanup=True
            )
        if full:
            _publish(root, wav, model, started, source.meeting, result)
        return str(result.final_text)
