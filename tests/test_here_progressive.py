"""End-to-end checks with disposable capture roots, synthetic PCM and no external I/O."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from here.application.controller import HereApplicationController
from here.application.models import (
    ApplicationEvent,
    ApplicationState,
    EventKind,
    SourceMode,
    StartRequest,
)
from here.application.processing import SessionProcessor
from here.application.recovery import RecoveryService
from here.memory.service import MemoryService
from here.output.session_writer import read_session_metadata
from here.recording.journal import CaptureJournal
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment
from here.ui.contract import ApplicationUiAdapter


def journal_at(root, mode=None):
    journal = CaptureJournal.create(root, offline_mode=mode)
    writer = journal.open_writer(label="mic", sample_rate=16000, channels=1)
    writer.write(np.ones((16000, 1), dtype=np.int16) * 430)
    writer.close()
    return journal


def transcript(text):
    return TranscriptionResult(text, text, segments=[TranscriptSegment(text)])


def test_capture_options_reach_default_pipeline_and_atomic_checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "sessions"
    store = MemoryService(tmp_path, sessions_root=root)
    journal = journal_at(root)
    path = journal.directory / "transcript.partial.txt"
    ready = threading.Event()
    stop = threading.Event()
    events: list[ApplicationEvent] = []
    options = {}

    def live(**kwargs):
        options.update(kwargs)
        return SimpleNamespace(
            complete=lambda: transcript("Cerremos el contrato. El viernes."),
            abort=lambda: None,
            cleanup=lambda: None,
        )

    def wait():
        ready.set()
        assert stop.wait(12)
        journal.finish()
        return journal.recording_session()

    monkeypatch.setattr("here.application.controller.LiveTranscriptionController", live)
    controller = HereApplicationController(
        memory_service=store,
        capture_factory=lambda *args: SimpleNamespace(
            meeting_id=journal.document.capture_id, wait=wait, stop=stop.set
        ),
    )
    adapter = ApplicationUiAdapter(controller, root, memory_service=store)
    adapter.capture_options = lambda: dict(
        project_id="private", mode="live", interval_seconds=45, glossary="Runaris"
    )
    adapter.subscribe(events.append)
    adapter.start_recording(SourceMode.MICROPHONE)
    try:
        assert ready.wait(8)
        assert options["chunking_config"].live_chunk_seconds == 45
        assert options["glossary"] == "Runaris"
        send = options["on_text"]
        send("Cerremos el contrato.", True)
        assert path.read_text(encoding="utf-8") == "Cerremos el contrato."
        send("Cerremos el contrato. El lunes.", False)
        assert path.read_text(encoding="utf-8") == "Cerremos el contrato."
        send("Cerremos el contrato. El viernes.", True)
        assert path.read_text(encoding="utf-8") == "Cerremos el contrato. El viernes."
        assert len(list(journal.directory.glob("*.txt"))) == 1
        adapter.stop_and_process()
    finally:
        stop.set()
        result = controller.wait_until_terminal(20)
    assert result.state is ApplicationState.COMPLETED
    assert not path.exists() and not journal.directory.exists()
    updates = [e for e in events if e.kind is EventKind.TRANSCRIPT_UPDATED]
    assert [e.transcript_final for e in updates] == [True, False, True]
    assert "contrato" not in repr(updates)
    assert result.session_dir
    assert "contrato" not in (result.session_dir / "events.json").read_text(encoding="utf-8")
    assert "viernes" in (result.session_dir / "transcript.txt").read_text(encoding="utf-8-sig")


def test_disallowed_draft_does_not_touch_outside_content(tmp_path):
    journal = journal_at(tmp_path / "sessions")
    outside = tmp_path / "outside"
    outside.write_text("untouched", encoding="utf-8")
    (journal.directory / "transcript.partial.txt").hardlink_to(outside)
    with pytest.raises(ValueError):
        journal.save_transcript("secret")
    with pytest.raises(ValueError):
        journal.discard()
    assert outside.read_text(encoding="utf-8") == "untouched"
    assert (journal.directory / "journal.json").is_file()


@pytest.mark.parametrize("mode", ["audio_only", "local"])
def test_interrupted_offline_capture_recovers_without_provider(tmp_path, monkeypatch, mode):
    root = tmp_path / "sessions"
    store = MemoryService(tmp_path, sessions_root=root)
    journal = journal_at(root, mode)
    journal.finish(RuntimeError("interrupted capture"))
    service = RecoveryService(root, memory_service=store)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def forbidden(*a, **k):
        pytest.fail("Unexpected network or credential check")

    monkeypatch.setattr("here.application.processing.require_provider_key", forbidden)
    monkeypatch.setattr("here.ui.contract.require_provider_key", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    if mode == "local":
        monkeypatch.setattr(
            "here.transcription.local_engine.transcribe_local",
            lambda *_a, **_k: transcript("Modelo local"),
        )
    controller = HereApplicationController(memory_service=store)
    adapter = ApplicationUiAdapter(controller, root, memory_service=store)
    (candidate,) = service.discover()
    adapter.retry_candidate(candidate)
    result = controller.wait_until_terminal(20)
    assert result.state is ApplicationState.COMPLETED, result.last_error
    assert result.session_dir
    info = read_session_metadata(result.session_dir)
    assert info and info.transcription_model == ("none" if mode == "audio_only" else "whisper.cpp")
    assert not info.cleanup_enabled
    assert not service.discover()
    recovered = store.get_meeting(journal.document.capture_id)
    assert bool(recovered.segments) == (mode == "local")
    assert recovered.audio_assets


def test_audio_only_can_be_explicitly_transcribed_later_without_losing_original(tmp_path):
    root = tmp_path / "sessions"
    store = MemoryService(tmp_path, sessions_root=root)
    journal = journal_at(root)
    journal.finish()
    processor = SessionProcessor(
        memory_service=store, transcribe=lambda *_a, **_k: transcript("Primer texto")
    )
    paths = processor.process(journal.recording_session(), root, mode="audio_only")
    before = store.get_meeting(journal.document.capture_id)
    assert not before.segments
    audio = (paths.session_dir / "audio.wav").read_bytes()
    from here.memory.service import Conflict

    with pytest.raises(Conflict):
        processor.retry(paths.session_dir)
    processor.retry(paths.session_dir, transcribe_completed_audio=True)
    after = store.get_meeting(journal.document.capture_id)
    assert after.segments[0].text == "Primer texto"
    assert (paths.session_dir / "audio.wav").read_bytes() == audio
    assert after.audio_assets[0].sha256 == before.audio_assets[0].sha256


def test_cancel_capture_cuts_off_late_blocks_before_hardware_finishes(tmp_path):
    memory = MemoryService(tmp_path, sessions_root=tmp_path / "sessions")
    journal = journal_at(tmp_path / "sessions")
    waiting, release, aborted = threading.Event(), threading.Event(), threading.Event()
    late = []

    def capture(request, sink):
        def wait():
            waiting.set()
            assert release.wait(10)
            sink("mic", np.ones((160, 1)), 16000, 1)
            journal.finish()
            return journal.recording_session()

        return SimpleNamespace(wait=wait, cancel=lambda: None)

    live = SimpleNamespace(
        submit_block=lambda *_: late.append("block"),
        request_abort=aborted.set,
        cleanup=lambda: None,
        abort=lambda: None,
    )
    core = HereApplicationController(
        memory_service=memory, capture_factory=capture, live_factory=lambda *_: live
    )
    core.start(StartRequest(output_dir=tmp_path / "sessions", mode="realtime"))
    try:
        assert waiting.wait(5)
        core.cancel()
        assert aborted.is_set()
    finally:
        release.set()
        assert core.wait_until_terminal(15).state is ApplicationState.CANCELLED
    assert not late


def test_cancel_deferred_stops_before_more_uploads_or_cleanup(tmp_path, monkeypatch):
    from here.audio.models import ChunkingConfig, ChunkWindow
    from here.transcription import service

    journal = journal_at(tmp_path / "sessions")
    journal.finish()
    cancelled = threading.Event()
    calls = []

    def provider(*a, **kw):
        calls.append("one upload")
        cancelled.set()
        return "A transcription."

    monkeypatch.setattr(service, "build_client", lambda: object())
    monkeypatch.setattr(service, "transcribe_audio_file", provider)
    monkeypatch.setattr(service, "finalize_transcription", lambda **kw: pytest.fail("cleanup"))
    monkeypatch.setattr(
        service,
        "plan_chunk_windows",
        lambda *args: [ChunkWindow(1, 0, 8000), ChunkWindow(2, 8000, 16000)],
    )
    with pytest.raises(InterruptedError):
        service.transcribe_recording_session(
            journal.recording_session(), chunking_config=ChunkingConfig(), cancel_event=cancelled
        )
    assert calls == ["one upload"]


def test_confirmed_draft_survives_interruption_failed_retry_and_final_replacement(tmp_path):
    from here.application.processing import SessionProcessingFailed

    root = tmp_path / "sessions"
    store = MemoryService(tmp_path, sessions_root=root)
    journal = journal_at(root)
    journal.save_transcript("Primera parte confirmada.")
    journal.finish(RuntimeError("power off"))
    recovery = RecoveryService(root, memory_service=store)
    (candidate,) = recovery.discover()
    directory = recovery.materialize(candidate)
    raw = directory / "raw_transcript.txt"
    assert raw.read_text(encoding="utf-8-sig") == "Primera parte confirmada."
    assert not (directory / "transcript.txt").exists()

    def fail(*args, **kwargs):
        raise RuntimeError("simulated provider failure")

    with pytest.raises(SessionProcessingFailed):
        SessionProcessor(memory_service=store, transcribe=fail, sleeper=lambda _: None).retry(
            directory
        )
    assert raw.read_text(encoding="utf-8-sig") == "Primera parte confirmada."
    SessionProcessor(
        memory_service=store, transcribe=lambda *_a, **_k: transcript("Versión completa.")
    ).retry(directory)
    assert raw.read_text(encoding="utf-8-sig") == "Versión completa."


def test_stale_recovery_cannot_upload_completed_offline_recording(tmp_path):
    root = tmp_path / "sessions"
    store = MemoryService(tmp_path, sessions_root=root)
    journal = journal_at(root, "audio_only")
    journal.finish(RuntimeError("Synthetic interruption"))
    recovery = RecoveryService(root, memory_service=store)
    (candidate,) = recovery.discover()
    directory = recovery.materialize(candidate)
    SessionProcessor(memory_service=store).retry(directory)
    from here.memory.service import Conflict

    with pytest.raises(Conflict):
        recovery.materialize(candidate)


def test_live_upload_splits_large_intervals_and_publishes_cumulative_text(monkeypatch):
    import soundfile as sf  # type: ignore[import-untyped]
    from here import live_processing
    from here.audio.models import ChunkingConfig

    calls = []
    updates = []

    def respond(client, path, model, *, prompt):
        calls.append((sf.info(path).frames, prompt))
        return f"Parte {len(calls)}"

    monkeypatch.setattr(live_processing, "build_client", lambda: object())
    monkeypatch.setattr(live_processing, "transcribe_audio_file", respond)
    live = live_processing.LiveTranscriptionController(
        expected_source_count=1,
        glossary="Here, Runaris",
        transcription_model="gpt-4o-transcribe",
        skip_cleanup=True,
        chunking_config=ChunkingConfig(
            live_chunk_seconds=900, max_chunk_bytes=16000, overlap_seconds=0
        ),
        on_text=lambda text, final: updates.append((text, final)),
    )
    try:
        live.submit_block("mic", np.ones((16000, 1), dtype=np.int16) * 430, 16000, 1)
        result = live.complete()
    finally:
        live.abort()
        live.wait_closed()
    assert [size for size, _ in calls] == [8000, 8000]
    assert calls[0][1] == "Here, Runaris"
    assert updates == [("Parte 1", True), ("Parte 1\nParte 2", True)]
    assert result.raw_text == updates[-1][0]


def test_cleanup_does_not_replay_a_failed_request_after_cancellation():
    import httpx2 as httpx
    from here.transcription.client import cleanup_transcript
    from openai import InternalServerError, OpenAI

    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(500, json={"error": {"message": "synthetic"}})

    with OpenAI(
        api_key="synthetic",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        with pytest.raises(InternalServerError):
            cleanup_transcript(client, "Texto de prueba", "cleanup")
    assert calls == ["POST"]
