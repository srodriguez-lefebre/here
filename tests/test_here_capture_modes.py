"""Recording modes with real journal, session writer and catalog on synthetic PCM."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.application import (
    ApplicationState,
    EventKind,
    HereApplicationController,
    SourceMode,
    StartRequest,
)
from here.application.processing import SessionProcessor
from here.application.recovery import RecoveryService
from here.memory.models import MeetingStatus
from here.memory.service import MemoryService
from here.output.session_writer import read_session_metadata
from here.recording.journal import CaptureJournal
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment


def test_capture_mode_defaults_preserve_live_recording(tmp_path):
    request = StartRequest(output_dir=tmp_path)
    assert (request.mode, request.interval_seconds, request.glossary) == ("live", 300, "")
    assert request.source_mode is SourceMode.BOTH


@pytest.mark.parametrize("mode", ["live", "realtime", "audio_only", "deferred", "local"])
def test_capture_modes_accept_custom_interval_and_glossary(tmp_path, mode):
    for seconds in (15, 187, 900):
        request = StartRequest(
            output_dir=tmp_path, mode=mode, interval_seconds=seconds, glossary="Here, Montevideo"
        )
        assert request.mode == mode
        assert request.interval_seconds == seconds
        assert request.glossary == "Here, Montevideo"


def test_capture_request_rejects_unknown_mode_and_out_of_range_intervals(tmp_path):
    with pytest.raises(ValueError):
        StartRequest(output_dir=tmp_path, mode="unknown")
    for seconds in (14, 901):
        with pytest.raises(ValueError):
            StartRequest(output_dir=tmp_path, mode="live", interval_seconds=seconds)


@pytest.mark.parametrize(
    ("mode", "default_pipeline"),
    [("live", False), ("deferred", False), ("audio_only", False), ("audio_only", True)],
    ids=["default-live", "after-stop", "audio-only", "audio-only-with-default-provider-guards"],
)
def test_capture_mode_controls_when_transcription_runs_and_publishes_local_audio(
    tmp_path, monkeypatch, mode, default_pipeline
):
    root = tmp_path / "data"
    sessions = root / "sessions"
    memory = MemoryService(root, sessions_root=sessions)
    request = StartRequest(output_dir=sessions, source_mode=SourceMode.MICROPHONE)
    if mode != "live":
        request = StartRequest(output_dir=sessions, source_mode=SourceMode.MICROPHONE, mode=mode)
    attempts: list[object] = []
    calls = []
    ready, stopped = Event(), Event()

    def forbidden(*args, **kwargs):
        attempts.append("provider or network")
        raise AssertionError("This recording must stay inside the synthetic test")

    for target in (
        "socket.socket.connect",
        "here.live_processing.build_client",
        "here.transcription.client.build_client",
        "here.transcription.service.build_client",
    ):
        monkeypatch.setattr(target, forbidden)
    if mode == "audio_only":
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr("here.application.controller.require_provider_key", forbidden)
        monkeypatch.setattr("here.application.processing.require_provider_key", forbidden)

    def capture(start, sink):
        journal = CaptureJournal.create(start.output_dir)

        def wait():
            block = np.full((1600, 1), 1800, dtype=np.int16)
            writer = journal.open_writer(label="microphone", sample_rate=16000, channels=1)
            try:
                writer.write(block)
            finally:
                writer.close()
            sink("microphone", block, 16000, 1)
            ready.set()
            assert stopped.wait(10), "Test did not release the synthetic capture"
            journal.finish()
            return journal.recording_session()

        return SimpleNamespace(meeting_id=journal.document.capture_id, wait=wait, stop=stopped.set)

    def transcript(route):
        calls.append((route, stopped.is_set()))
        text = f"Synthetic {route} transcript"
        return TranscriptionResult(text, text, segments=[TranscriptSegment(text)])

    def live_factory(*args, **kwargs):
        calls.append(("live", stopped.is_set()))
        return SimpleNamespace(
            submit_block=lambda *args: calls.append(("block", stopped.is_set())),
            complete=lambda: transcript("live completion"),
            abort=lambda: None,
            cleanup=lambda: None,
        )

    def offline(session, **kwargs):
        assert session.sources[0].path.is_file()
        return transcript("offline")

    if default_pipeline:
        controller = HereApplicationController(capture_factory=capture, memory_service=memory)
    else:
        processor = SessionProcessor(
            memory_service=memory, transcribe=offline, sleeper=lambda delay: attempts.append(delay)
        )
        controller = HereApplicationController(
            capture_factory=capture,
            live_factory=live_factory,
            processor=processor,
            memory_service=memory,
        )
    # Unblock promptly if the worker rejects capture before opening a writer.
    controller.subscribe(
        lambda event: ready.set() if event.kind is EventKind.WORKER_COMPLETED else None
    )
    controller.start(request)
    try:
        assert ready.wait(10)
        assert controller.snapshot.state is ApplicationState.RECORDING, (
            controller.snapshot.last_error
        )
        assert calls == ([("live", False), ("block", False)] if mode == "live" else [])
        controller.stop()
    finally:
        stopped.set()
        terminal = controller.wait_until_terminal(20)

    assert terminal.worker_complete and terminal.state is ApplicationState.COMPLETED
    assert terminal.last_error is None and terminal.memory_error_category is None
    directory = terminal.session_dir
    assert directory is not None and directory.parent == sessions
    metadata = read_session_metadata(directory)
    assert metadata is not None and metadata.meeting_id is not None
    assert metadata.status == "completed" and metadata.failure_stage is None
    assert metadata.live_pipeline_attempted == metadata.live_pipeline_used == (mode == "live")
    assert not metadata.fallback_used
    audio = directory / "audio.wav"
    assert sf.info(audio).duration == pytest.approx(0.1)
    assert not (directory / "errors.json").exists()
    reopened = MemoryService(root, sessions_root=sessions)
    detail = reopened.get_meeting(metadata.meeting_id)
    assert detail.meeting.status is MeetingStatus.COMPLETED
    assert any(
        (root / item.relative_path).read_bytes() == audio.read_bytes()
        for item in detail.audio_assets
    )
    if mode == "audio_only":
        assert all(item.provider == "none" for item in detail.revisions)
        assert not detail.segments and not any(item.raw_text for item in detail.revisions)
        assert not (directory / "transcript.txt").exists()
        assert not RecoveryService(sessions, memory_service=reopened).discover()
        assert not calls
    else:
        route = "live completion" if mode == "live" else "offline"
        assert [s.text for s in detail.segments] == [f"Synthetic {route} transcript"]
        assert calls[-1] == (route, True)
        assert len(calls) == (3 if mode == "live" else 1)
    assert not attempts
