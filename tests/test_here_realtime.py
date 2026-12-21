"""Exercise the Realtime protocol with synthetic PCM and an in-memory socket."""

from __future__ import annotations

import base64
import json
import queue
import threading

import numpy as np
import pytest
from here import logging_setup
from here.config.settings import ProviderConfigurationError
from here.transcription import realtime
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.http11 import Response

_TRANSCRIPT = "conversation.item.input_audio_transcription."
_APPEND = "input_audio_buffer.append"
_COMMIT = "input_audio_buffer.commit"


class Socket:
    def __init__(self):
        self.messages: queue.Queue[str] = queue.Queue()
        self.sent = []
        self.closed = threading.Event()
        self.connected = threading.Event()
        self.calls = []
        self.audio = bytearray()
        self.commits = []
        self.reply = self.default_reply
        self.receive("session.created")

    def connect(self, uri, **options):
        self.calls.append((uri, options))
        self.connected.set()
        return self

    def receive(self, kind, **fields):
        self.messages.put(json.dumps({"type": kind, **fields}))

    def acknowledge(self, item):
        self.receive("input_audio_buffer.committed", item_id=item)

    def transcript(self, item, text, *, final=True):
        kind = "completed" if final else "delta"
        self.receive(
            _TRANSCRIPT + kind,
            item_id=item,
            content_index=0,
            **({"transcript": text} if final else {"delta": text}),
        )

    def default_reply(self, message):
        if message["type"] == _COMMIT:
            item = f"item-{len(self.commits)}"
            self.acknowledge(item)
            self.transcript(item, "Confirmado")

    def send(self, text):
        message = json.loads(text)
        kind = message["type"]
        self.sent.append(message)
        if kind == "session.update":
            self.receive("session.updated", session=message["session"])
            return
        if kind == _APPEND:
            self.audio.extend(base64.b64decode(message["audio"], validate=True))
        if kind == _COMMIT:
            self.commits.append(len(self.audio))
        self.reply(message)

    def recv(self, timeout=None):
        assert timeout is not None
        try:
            return self.messages.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None

    def close(self):
        self.closed.set()


@pytest.fixture
def wire(monkeypatch):
    socket = Socket()
    monkeypatch.setattr(realtime, "require_provider_key", lambda: "synthetic-only")
    monkeypatch.setattr(realtime, "connect", socket.connect)
    return socket


@pytest.fixture
def diagnostics(monkeypatch):
    events = []
    monkeypatch.setattr(
        logging_setup, "halo_log", lambda event, **fields: events.append((event, fields))
    )
    return events


def _assert_failure(events, reason, status=None):
    assert events == [
        ("realtime_failed", {"mode": "realtime", "reason": reason, "http_status": status})
    ]


@pytest.fixture
def create(wire):
    workers = []

    def start(count=1, callback=lambda text, confirmed: None, **options):
        live = realtime.RealtimeTranscriber(
            expected_source_count=count, on_text=callback, **options
        )
        workers.append(live)
        return live

    yield start
    for worker in workers:
        worker.abort()
        worker.wait_closed()
        worker.cleanup()


def _feed(worker, frames=4800, value=1200):
    worker.submit_block("microphone", np.full(frames, value, dtype=np.int16), 24000, 1)


def test_key_guard_runs_before_the_worker_and_no_connection_on_an_empty_abort(
    wire, create, monkeypatch
):
    worker = create()
    worker.request_abort()
    worker.wait_closed()
    assert not wire.calls

    def missing_key():
        raise ProviderConfigurationError("missing synthetic credential")

    monkeypatch.setattr(realtime, "require_provider_key", missing_key)
    with pytest.raises(ProviderConfigurationError):
        create()
    assert not wire.calls


def test_manual_commit_pcm_and_authoritative_text_replace_provisional_deltas(wire, create):
    updates = []
    partial = threading.Event()

    def callback(text, confirmed):
        updates.append((text, confirmed))
        if not confirmed:
            partial.set()

    def reply(event):
        if event["type"] == _APPEND and not partial.is_set():
            wire.transcript("a", "provisorio", final=False)
        if event["type"] == _COMMIT:
            wire.transcript("a", "Literal <a>.", final=True)
            wire.acknowledge("a")

    wire.reply = reply
    worker = create(callback=callback)
    _feed(worker, 4800)
    assert partial.wait(2)
    result = worker.complete()
    assert wire.closed.is_set()
    assert len(wire.calls) == 1
    uri, options = wire.calls[0]
    assert uri == "wss://api.openai.com/v1/realtime?intent=transcription"
    assert options["additional_headers"]["Authorization"] == "Bearer synthetic-only"
    assert options["open_timeout"] and options["close_timeout"]
    update = wire.sent[0]
    assert update["type"] == "session.update" and update["session"]["type"] == "transcription"
    settings = update["session"]["audio"]["input"]
    assert settings["format"] == {"type": "audio/pcm", "rate": 24000}
    assert settings["transcription"] == {"model": "gpt-live-transcribe"}
    assert settings["turn_detection"] is None
    assert wire.commits == [9600]
    assert updates[-1] == ("Literal <a>.", True)
    assert all("provisorio" not in text for text, done in updates if done)
    assert result.raw_text == result.final_text == "Literal <a>."
    assert [s.text for s in result.segments] == [result.raw_text]
    assert all(s.start is None and s.end is None and s.speaker is None for s in result.segments)
    assert worker.chunk_metadata() == result.chunks
    assert len(result.chunks) == 1 and result.chunks[0].duration_seconds == 0.2
    assert worker.complete() == result and len(wire.commits) == 1


@pytest.mark.parametrize(
    ("glossary", "terms"),
    [
        ("Runaris, AC-42; Nueva   York\r\n<invalid>\nAC-42", ["Runaris", "AC-42", "Nueva York"]),
        ("\n\r, ;<invalid> ;bad>", []),
        ("Primero, " + "x" * 601 + ", último", ["Primero"]),
    ],
)
def test_glossary_is_optional_and_supplies_only_safe_literal_keywords(
    glossary, terms, wire, create
):
    worker = create(glossary=glossary)
    _feed(worker)
    result = worker.complete()
    settings = wire.sent[0]["session"]["audio"]["input"]["transcription"]
    expected = {"model": "gpt-live-transcribe"}
    if terms:
        expected["keywords"] = terms
    assert settings == expected
    assert result.final_text == "Confirmado" and "Runaris" not in repr(result.chunks)


def test_language_hint_is_sent_with_glossary(wire, create):
    worker = create(language="es", glossary="Runaris")
    _feed(worker)
    assert worker.complete().final_text == "Confirmado"
    assert wire.sent[0]["session"]["audio"]["input"]["transcription"] == {
        "model": "gpt-live-transcribe",
        "language": "es",
        "keywords": ["Runaris"],
    }


@pytest.mark.parametrize("language", ["ES", "es ", "es-UY", "éñ", "e1", "zz", None])
def test_invalid_language_fails_before_connecting(language, wire, create):
    with pytest.raises(ValueError):
        create(language=language)
    assert not wire.calls


@pytest.mark.parametrize("echo", ["fr", "en"])
def test_language_must_be_accepted_before_audio_leaves(echo, wire, create, diagnostics):
    receive = wire.receive

    def mismatch(kind, **fields):
        if kind == "session.updated":
            transcription = fields["session"]["audio"]["input"]["transcription"]
            transcription.pop("language", None)
            if echo:
                transcription["language"] = echo
        receive(kind, **fields)

    wire.receive = mismatch
    worker = create(language="es")
    _feed(worker)
    with pytest.raises(RuntimeError):
        worker.complete()
    assert [event["type"] for event in wire.sent] == ["session.update"]
    _assert_failure(diagnostics, "invalid_response")


def test_session_must_accept_manual_transcription_before_any_audio_leaves(
    wire, create, diagnostics
):
    sent = []

    def mismatch(text):
        message = json.loads(text)
        sent.append(message["type"])
        assert message["type"] == "session.update"
        session = message["session"]
        session["audio"]["input"]["turn_detection"] = {"type": "server_vad"}
        wire.receive("session.updated", session=session)

    wire.send = mismatch
    worker = create()
    _feed(worker)
    with pytest.raises(RuntimeError):
        worker.complete()
    assert wire.closed.is_set() and sent == ["session.update"]
    _assert_failure(diagnostics, "invalid_response")


def test_observer_error_does_not_retry_an_already_transcribed_recording(wire, create):
    def unavailable(text, confirmed):
        raise RuntimeError("synthetic observer failure")

    worker = create(callback=unavailable)
    _feed(worker)
    result = worker.complete()
    assert result.final_text == "Confirmado" and len(wire.commits) == 1


def test_continuous_speech_commits_before_stop_and_drains_the_tail(wire, create):
    checkpoint = threading.Event()
    worker = create(callback=lambda text, done: checkpoint.set() if done else None)
    for _ in range(22):
        _feed(worker, 24000)
    assert checkpoint.wait(2)
    result = worker.complete()
    assert [c.duration_seconds for c in result.chunks] == [18, 4]
    assert wire.commits == [18 * 48000, 22 * 48000]


@pytest.mark.parametrize("level", [0, 200, 400])
def test_silent_capture_finishes_without_audio_events(level, wire, create):
    worker = create()
    _feed(worker, 16 * 24000, level)
    result = worker.complete()
    assert not any(event["type"] in {_APPEND, _COMMIT} for event in wire.sent)
    assert not result.final_text and not result.chunks and not result.segments


def test_preroll_retains_actual_pcm_and_offsets_across_gaps(wire, create):
    worker = create()
    _feed(worker, 16 * 24000, 0)
    for level in (20, 40, 60):
        _feed(worker, 2400, level)
    _feed(worker, 24000)
    _feed(worker, 11 * 2400, 0)
    _feed(worker, 4800)
    chunks = worker.complete().chunks
    assert [(c.start_seconds, c.end_seconds) for c in chunks] == [(16, 18.2), (18.2, 18.6)]
    pcm = np.frombuffer(wire.audio, dtype="<i2")
    np.testing.assert_array_equal(pcm[:7200], np.repeat([20, 40, 60], 2400))
    assert wire.commits == [22 * 4800, 26 * 4800]


def test_stereo_and_mono_are_aligned_at_24khz_across_irregular_blocks(wire, create):
    worker = create(2)
    # 44100 Hz and 48000 Hz, split on nonintegral resampling boundaries.
    for i in range(0, 48000, 941):
        start, end = i * 44100 // 48000, min(44100, (i + 941) * 44100 // 48000)
        stereo = np.tile(np.array([1000, 3000], dtype=np.int16), (end - start, 1))
        mic = np.full((min(941, 48000 - i), 1), 6000, dtype=np.int16)
        worker.submit_block("system audio", stereo, 44100, 2)
        worker.submit_block("microphone", mic, 48000, 1)
        stereo[:] = mic[:] = 0
    result = worker.complete()
    pcm = np.frombuffer(wire.audio, dtype="<i2")
    assert pcm.shape == (24000,)
    np.testing.assert_allclose(pcm, 4000, atol=1)
    assert result.chunks[0].source_count == 2
    assert all(
        0 < len(base64.b64decode(event["audio"])) <= 9600
        for event in wire.sent
        if event["type"] == _APPEND
    )


@pytest.mark.parametrize(("mic", "system"), [(24000, 24000), (44100, 48000)])
def test_pause_preserves_unpaired_samples_and_resumed_audio_stays_aligned(
    mic, system, wire, create, monkeypatch
):
    monkeypatch.setattr(realtime, "_PAUSE_SECONDS", 0.1)
    paused = threading.Event()
    worker = create(2, lambda text, done: paused.set() if done else None)

    def submit(label, rate, blocks, level):
        worker.submit_block(label, np.full(rate * blocks // 20, level, np.int16), rate, 1)

    submit("microphone", mic, 2, 1000)
    submit("system", system, 1, 3000)
    assert paused.wait(2)
    submit("microphone", mic, 1, 5000)
    submit("system", system, 2, 7000)
    result = worker.complete()

    assert [c.start_seconds for c in result.chunks] == [0, 0.05]
    assert [c.end_seconds for c in result.chunks] == [0.05, 0.15]
    pcm = np.frombuffer(wire.audio, dtype="<i2")
    assert len(pcm) == 4800  # The first 50 ms turn has 50 ms of wire-only minimum padding.
    np.testing.assert_array_equal(pcm[:1200], 2000)
    np.testing.assert_array_equal(pcm[1200:2400], 0)
    np.testing.assert_array_equal(pcm[2400:3600], 4000)
    np.testing.assert_array_equal(pcm[3600:], 6000)


def test_reversed_completions_publish_only_contiguous_confirmed_turns(wire, create, monkeypatch):
    updates = []
    monkeypatch.setattr(realtime, "_TURN_FRAMES", 4800)

    def reply(event):
        if event["type"] == _COMMIT:
            wire.acknowledge(str(len(wire.commits)))
            if len(wire.commits) == 2:
                wire.transcript("2", "dos")
                wire.transcript("1", "uno")

    wire.reply = reply
    worker = create(callback=lambda *update: updates.append(update))
    _feed(worker, 9600)
    result = worker.complete()
    assert result.raw_text.split() == ["uno", "dos"]
    assert [text.split() for text, done in updates if done] == [["uno"], ["uno", "dos"]]
    assert [c.start_seconds for c in result.chunks] == [0, 0.2]
    assert [c.end_seconds for c in result.chunks] == [0.2, 0.4]


def test_buffered_draft_resumes_with_confirmed_prefix_and_late_delta_is_ignored(
    wire, create, monkeypatch
):
    updates = []
    monkeypatch.setattr(realtime, "_TURN_FRAMES", 4800)

    def reply(event):
        if event["type"] == _COMMIT:
            if len(wire.commits) == 1:
                wire.acknowledge("a")
            else:
                wire.transcript("b", "pro", final=False)
                wire.transcript("b", "visional", final=False)
                wire.receive("input_audio_buffer.committed", item_id="b", previous_item_id="a")
                wire.transcript("a", "Uno")
                wire.transcript("a", "tarde", final=False)
                wire.transcript("b", "Dos")

    wire.reply = reply
    worker = create(callback=lambda *update: updates.append(update))
    _feed(worker, 9600)
    assert worker.complete().raw_text == "Uno\nDos"
    assert updates == [("Uno", True), ("Uno\nprovisional", False), ("Uno\nDos", True)]


def test_short_tail_is_padded_only_on_the_wire_and_float_pcm_does_not_wrap(wire, create):
    worker = create()
    signal = np.array([-1.25, 0, 0.5, 1], dtype=np.float32)
    worker.submit_block("system", signal, 24000, 1)
    result = worker.complete()
    pcm = np.frombuffer(wire.audio, dtype="<i2")
    assert len(pcm) == 2400 and not np.any(pcm[4:])
    assert pcm[:4].tolist() == [-32768, 0, 16384, 32767]
    assert result.chunks[0].end_seconds == pytest.approx(4 / 24000)


def test_rotation_keeps_confirmed_prefix_and_offsets_even_when_server_reuses_id(
    wire, create, monkeypatch
):
    second = Socket()
    connections = iter([wire, second])
    monkeypatch.setattr(realtime, "connect", lambda *a, **kw: next(connections).connect(*a, **kw))
    monkeypatch.setattr(realtime, "_ROTATE_SECONDS", 0)
    updates = []
    worker = create(callback=lambda *update: updates.append(update))
    _feed(worker)
    assert wire.closed.wait(2)
    monkeypatch.setattr(realtime, "_ROTATE_SECONDS", 2700)
    _feed(worker)
    result = worker.complete()
    assert wire.commits == second.commits == [9600] and second.closed.is_set()
    assert updates == [("Confirmado", True), ("Confirmado\nConfirmado", True)]
    assert [chunk.start_seconds for chunk in result.chunks] == [0, 0.2]


def test_confirmed_empty_noise_turn_does_not_discard_valid_speech(wire, create, monkeypatch):
    monkeypatch.setattr(realtime, "_TURN_FRAMES", 4800)

    def reply(event):
        if event["type"] == _COMMIT:
            item = str(len(wire.commits))
            wire.acknowledge(item)
            wire.transcript(item, "" if item == "1" else "Voz")

    wire.reply = reply
    worker = create()
    _feed(worker, 9600)
    result = worker.complete()
    assert result.raw_text == "Voz" and len(result.chunks) == 2
    assert len(result.segments) == 1 and result.segments[0].chunk_index == 2


def test_idle_and_silence_commit_while_capture_is_open(wire, create, monkeypatch):
    monkeypatch.setattr(realtime, "_PAUSE_SECONDS", 0.15)
    confirmed = threading.Event()
    worker = create(callback=lambda text, done: confirmed.set() if done else None)
    _feed(worker, 6000)
    assert confirmed.wait(2)  # No more blocks during pause.
    confirmed.clear()
    monkeypatch.setattr(realtime, "_PAUSE_SECONDS", 20)
    _feed(worker, 24000)
    _feed(worker, 24000, 0)
    assert confirmed.wait(2)  # No provider-side VAD required.
    result = worker.complete()
    assert [(c.start_seconds, c.end_seconds) for c in result.chunks] == [(0, 0.25), (0.25, 2.15)]
    assert wire.commits == [12000, 103200]


@pytest.mark.parametrize("status", [403, 429, 99, 600, "private-id"])
def test_handshake_failure_logs_only_a_valid_http_status(create, diagnostics, monkeypatch, status):
    def connect(*args, **kwargs):
        headers = Headers({"x-request-id": "private-id"})
        raise InvalidStatus(Response(status, "private reason", headers, b"private response"))

    monkeypatch.setattr(realtime, "connect", connect)
    worker = create()
    _feed(worker)
    with pytest.raises(RuntimeError, match="Live transcription failed"):
        worker.complete()
    _assert_failure(diagnostics, "api_error", status if status in (403, 429) else None)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (TimeoutError("private endpoint"), "timeout"),
        (ConnectionClosedError(None, None), "connection_error"),
        (OSError("private host"), "connection_error"),
        (RuntimeError("private context"), "worker_error"),
    ],
)
def test_websocket_failure_logs_only_a_fixed_reason(
    create, diagnostics, monkeypatch, error, reason
):
    def connect(*args, **kwargs):
        raise error

    monkeypatch.setattr(realtime, "connect", connect)
    worker = create()
    _feed(worker)
    with pytest.raises(RuntimeError, match="Live transcription failed"):
        worker.complete()
    _assert_failure(diagnostics, reason)


@pytest.mark.parametrize("failure", ["server", "failed", "unknown", "empty", "no-final"])
def test_errors_and_unacknowledged_text_force_fallback_without_leaking_payload(
    failure, wire, create, monkeypatch, diagnostics
):
    monkeypatch.setattr(realtime, "_RESPONSE_TIMEOUT", 0.15)
    updates = []

    def reply(event):
        if event["type"] != _COMMIT:
            return
        wire.acknowledge("correct")
        if failure == "server":
            wire.receive("error", error={"message": "synthetic-only private-context"})
        elif failure == "failed":
            wire.receive(_TRANSCRIPT + "failed", item_id="correct", content_index=0)
        elif failure == "unknown":
            wire.transcript("unmatched", "private-context")
        elif failure == "empty":
            wire.transcript("correct", "")

    wire.reply = reply
    worker = create(callback=lambda *update: updates.append(update))
    _feed(worker)
    with pytest.raises(RuntimeError) as caught:
        worker.complete()
    assert not any(done for _, done in updates)
    assert wire.closed.is_set()
    evidence = str(caught.value) + str(caught.value.__cause__) + repr(worker.chunk_metadata())
    assert "private-context" not in evidence and "synthetic-only" not in evidence
    reason = {"server": "api_error", "failed": "api_error", "empty": "invalid_response"}
    _assert_failure(diagnostics, reason.get(failure, "timeout"))


def test_cancel_in_progress_does_not_wait_for_the_provider_or_publish_more_text(
    wire, create, diagnostics
):
    sent = threading.Event()
    updates = []
    wire.reply = lambda message: sent.set()
    worker = create(callback=lambda *update: updates.append(update))
    _feed(worker)
    assert sent.wait(2)
    worker.request_abort()
    wire.transcript("late", "late response")
    assert wire.closed.wait(2)
    with pytest.raises(RuntimeError):
        worker.complete()
    assert not updates
    assert not diagnostics


def _delay_startup(wire, monkeypatch, stage):
    entered, release = threading.Event(), threading.Event()
    original = wire.connect if stage == "connect" else wire.receive

    def delayed(*args, **kwargs):
        if stage == "connect" or args[0] == "session.updated":
            entered.set()
            if not release.wait(4):
                raise TimeoutError
        return original(*args, **kwargs)

    if stage == "connect":
        monkeypatch.setattr(realtime, "connect", delayed)
    else:
        monkeypatch.setattr(wire, "receive", delayed)
    return entered, release


@pytest.mark.parametrize("stage", ["connect", "session.updated"])
def test_slow_startup_preserves_dual_windows_capture(wire, create, diagnostics, monkeypatch, stage):
    entered, release = _delay_startup(wire, monkeypatch, stage)
    worker = create(2)
    # Five seconds of 1024-frame stereo callbacks, ordered by source frame clock.
    blocks = sorted(
        (block / rate, rate, label, value)
        for rate, label, value in ((44100, "microphone", 2000), (48000, "system", 6000))
        for block in range(1, rate * 5 // 1024 + 1)
    )
    try:
        for index, (_, rate, label, value) in enumerate(blocks):
            if index == 10:
                assert entered.wait(2)
            worker.submit_block(label, np.full((1024, 2), value, np.int16), rate, 2)
        assert not wire.audio
    finally:
        release.set()
    result = worker.complete()
    assert result.final_text == "Confirmado"
    assert len(result.chunks) == 1 and result.chunks[0].source_count == 2
    pcm = np.frombuffer(wire.audio, dtype="<i2")
    assert len(pcm) == round((44100 * 5 // 1024) * 1024 * 24000 / 44100)
    np.testing.assert_allclose(pcm[: 234 * 512], 4000, atol=1)
    assert not diagnostics


@pytest.mark.parametrize("bound", ["blocks", "bytes"])
def test_startup_overflow_reports_once_before_stop(wire, create, diagnostics, monkeypatch, bound):
    monkeypatch.setattr(realtime, "_STARTUP_BLOCK_LIMIT", 64)
    entered, release = _delay_startup(wire, monkeypatch, "connect")
    worker = create()
    # Leave no residual input queued when the first 100 ms opens the connection.
    _feed(worker, 2400)
    try:
        assert entered.wait(2)
        frames, limit = (480, 64) if bound == "blocks" else (1024 * 1024, 8)
        for _ in range(limit):
            _feed(worker, frames)
        assert not worker._cancel.is_set()
        for _ in range(3):
            _feed(worker, frames)
        assert worker._queued_bytes <= 16 * 1024 * 1024
    finally:
        release.set()
    worker._worker.join(timeout=1)
    _assert_failure(diagnostics, "queue_overflow")
    with pytest.raises(RuntimeError, match="Live transcription failed"):
        worker.complete()
    assert not wire.commits
    _assert_failure(diagnostics, "queue_overflow")


def test_cancelled_capture_does_not_poison_two_following_saves(
    wire, create, diagnostics, monkeypatch
):
    next_wires = (Socket(), Socket())
    sockets = iter((wire, *next_wires))
    monkeypatch.setattr(realtime, "connect", lambda *args, **kwargs: next(sockets))
    sent = threading.Event()
    wire.reply = lambda event: sent.set()
    cancelled = create()
    _feed(cancelled)
    assert sent.wait(2)
    cancelled.request_abort()
    assert wire.closed.wait(2)
    with pytest.raises(RuntimeError):
        cancelled.complete()
    for connection in next_wires:
        worker = create()
        _feed(worker)
        assert worker.complete().final_text == "Confirmado"
        assert connection.closed.is_set() and connection.commits == [9600]
    assert not diagnostics


def test_backpressure_never_blocks_capture_or_accepts_incomplete_audio(wire, create):
    sending, release = threading.Event(), threading.Event()

    def stall(_event):
        sending.set()
        release.wait(4)

    wire.reply = stall
    worker = create()
    _feed(worker)
    assert sending.wait(2)
    filled = threading.Event()

    def fill():
        for _ in range(300):
            _feed(worker, 480)
        filled.set()

    producer = threading.Thread(target=fill)
    producer.start()
    try:
        assert filled.wait(1)
    finally:
        release.set()
        producer.join(2)
    with pytest.raises(RuntimeError):
        worker.complete()
    assert not wire.commits


def test_cancel_during_final_drain_interrupts_a_stalled_send(wire, create):
    stalled, shutdown, finished = threading.Event(), threading.Event(), threading.Event()

    class Network:
        def shutdown(self, how):
            shutdown.set()

    def stall(event):
        if event["type"] == _COMMIT:
            stalled.set()
            shutdown.wait(4)

    wire.socket = Network()
    wire.reply = stall
    worker = create()
    _feed(worker)

    def close():
        with pytest.raises(RuntimeError):
            worker.complete()
        finished.set()

    consumer = threading.Thread(target=close)
    consumer.start()
    try:
        assert stalled.wait(2)
        worker.request_abort()
        assert finished.wait(1)
        assert shutdown.is_set() and wire.closed.is_set()
    finally:
        shutdown.set()
        consumer.join(2)


def test_invalidation_and_missing_or_extra_sources_reject_the_live_timeline(wire, create):
    invalidated = create()
    invalidated.invalidate(RuntimeError("sensitive worker details"))
    with pytest.raises(RuntimeError, match="live|Live"):
        invalidated.complete()
    incomplete = create(2)
    _feed(incomplete)
    with pytest.raises(RuntimeError):
        incomplete.complete()
    unexpected = create()
    _feed(unexpected, 200)
    unexpected.submit_block("extra", np.zeros(200, dtype=np.int16), 24000, 1)
    with pytest.raises(RuntimeError):
        unexpected.complete()
    assert not wire.calls


def test_controller_sets_spanish_hint(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from here.application import controller
    from here.transcription import live_feed
    from here.transcription.dual_pipeline import DualRealtimePipeline

    monkeypatch.setattr(controller, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(live_feed, "require_provider_key", lambda: "synthetic-test-key")
    core = controller.HereApplicationController(memory_service=Mock())
    request = controller.StartRequest(tmp_path, mode="realtime", glossary="Nácar")
    monkeypatch.setattr(controller, "LiveTranscriptionController", Mock())
    pipeline = core._start_pipeline(request, 2)
    assert isinstance(pipeline, DualRealtimePipeline)
    feed = pipeline._feed
    assert isinstance(feed, live_feed.LiveDictationFeed)
    assert feed.expected == 2 and feed.on_text == core._publish_text
    assert feed.transcription["language"] == "es"
    assert feed.transcription["model"] == "gpt-live-transcribe"
    assert request.glossary in feed.transcription["prompt"]
    pipeline.request_abort()
    assert feed._stop.is_set()
    pipeline.wait_closed()


@pytest.mark.parametrize(
    ("mic", "system", "expected"), [(1200, 0, 1200), (0, 1200, 1200), (32000, 30000, 31000)]
)
def test_adaptive_gain_follows_each_packet(wire, create, mic, system, expected):
    worker = create(2)
    for first, second in [(mic, system), (6000, 2000), (mic, system)]:
        _feed(worker, 2400, first)
        worker.submit_block("system", np.full(2400, second, dtype=np.int16), 24000, 1)
    worker.complete()
    np.testing.assert_allclose(
        np.frombuffer(wire.audio, dtype="<i2"), np.repeat([expected, 4000, expected], 2400), atol=1
    )


def test_semantic_server_commit_gates_silence_and_preserves_timeline(wire, create):
    def reply(event):
        if event["type"] == _APPEND and len(wire.audio) == 10 * 4800:
            wire.acknowledge("first")
            wire.transcript("first", "Primero")
        else:
            wire.default_reply(event)

    wire.reply = reply
    worker = create(
        model="gpt-4o-transcribe",
        turn_detection="semantic_vad",
        language="es",
        prompt="Reunión",
        glossary="Runaris, <bad>, AC-42, " + "x" * 600,
    )
    _feed(worker, 24000, 0)
    _feed(worker, 4800)
    _feed(worker, 72000, 0)
    _feed(worker, 4800)
    result = worker.complete()
    settings = wire.sent[0]["session"]["audio"]["input"]
    assert settings["turn_detection"] == {"type": "semantic_vad", "eagerness": "medium"}
    transcription = settings["transcription"]
    assert transcription["model"] == "gpt-4o-transcribe" and transcription["language"] == "es"
    prompt = transcription["prompt"]
    assert all(term in prompt for term in ("Reunión", "Runaris", "AC-42"))
    assert "bad" not in prompt and len(prompt) <= 600 and "keywords" not in transcription
    assert [s.text for s in result.segments] == ["Primero", "Confirmado"]
    assert [(c.start_seconds, c.end_seconds) for c in result.chunks] == [(0.7, 1.7), (3.9, 4.4)]
    assert wire.commits == [15 * 4800]


@pytest.mark.parametrize("field", ["model", "turn_detection"])
def test_semantic_echo_required_before_audio(wire, create, field):
    receive = wire.receive

    def mismatch(kind, **fields):
        if kind == "session.updated":
            settings = fields["session"]["audio"]["input"]
            if field == "model":
                settings["transcription"]["model"] = "gpt-live-transcribe"
            else:
                settings[field] = {"type": "server_vad"}
        receive(kind, **fields)

    wire.receive = mismatch
    worker = create(model="gpt-4o-transcribe", turn_detection="semantic_vad")
    _feed(worker)
    with pytest.raises(RuntimeError):
        worker.complete()
    assert not wire.audio


def test_semantic_finish_pads_only_short_wire_audio(wire, create):
    worker = create(model="gpt-4o-mini-transcribe", turn_detection="semantic_vad")
    _feed(worker, 1200)
    result = worker.complete()
    assert wire.commits == [4800]
    assert result.chunks[0].duration_seconds == 0.05


@pytest.mark.parametrize("resumed", [False, True])
def test_server_boundary_in_flight_during_semantic_fallback(wire, create, resumed):
    def reply(event):
        if event["type"] != _COMMIT:
            return
        wire.receive("input_audio_buffer.speech_stopped", item_id="a", audio_end_ms=800)
        wire.acknowledge("a")
        if resumed:
            wire.acknowledge("b")
            wire.transcript("b", "Dos")
        else:
            wire.receive(
                "error",
                error={
                    "code": "input_audio_buffer_commit_empty",
                    "event_id": event.get("event_id"),
                },
            )
        wire.transcript("a", "Uno")

    wire.reply = reply
    worker = create(model="gpt-4o-transcribe", turn_detection="semantic_vad")
    _feed(worker, 7200)
    _feed(worker, 12000, 0)
    if resumed:
        _feed(worker, 4800)
    result = worker.complete()
    assert [s.text for s in result.segments] == (["Uno", "Dos"] if resumed else ["Uno"])
    assert [c.duration_seconds for c in result.chunks] == ([0.8, 0.2] if resumed else [0.8])


def test_crossed_semantic_fallback_discards_only_silent_remainder(wire, create):
    updates = []

    def reply(event):
        if event["type"] != _COMMIT:
            return
        if len(wire.commits) == 1:
            wire.receive("input_audio_buffer.speech_stopped", item_id="a", audio_end_ms=800)
            wire.acknowledge("a")
            wire.receive("input_audio_buffer.committed", item_id="b", previous_item_id="a")
            wire.transcript("b", "")
            wire.transcript("a", "Uno")
        else:
            wire.receive("input_audio_buffer.committed", item_id="c", previous_item_id="b")
            wire.transcript("b", "Ruido", final=False)
            wire.transcript("c", "Tres")

    wire.reply = reply
    worker = create(
        model="gpt-4o-transcribe",
        turn_detection="semantic_vad",
        callback=lambda text, confirmed: updates.append((text, confirmed)),
    )
    _feed(worker, 7200)
    _feed(worker, 36000, 0)
    _feed(worker, 7200)
    result = worker.complete()
    assert updates == [("Uno", True), ("Uno\nTres", True)]
    assert [s.text for s in result.segments] == ["Uno", "Tres"]
    assert [(c.start_seconds, c.end_seconds) for c in result.chunks] == [(0, 0.8), (1.8, 2.1)]
