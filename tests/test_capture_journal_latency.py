"""Scheduling evidence must not turn a single device stall into lost PCM."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.output.metadata import SessionEventMetadata
from here.output.paths import LiveCheckpoint
from here.recording import journal, windows
from here.recording.journal import CaptureJournal
from pydantic import ValidationError

RATE = 48_000
CHUNK = 1024
PERIOD = CHUNK / RATE
SOURCES = ("microphone", "system audio")


def test_busy_live_publication_never_owns_the_readers_or_overwrites_close(tmp_path, monkeypatch):
    # Exercise actual lock contention independently of the host's scheduler.
    clock = threading.local()
    monkeypatch.setattr(windows, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    capture = CaptureJournal.create(tmp_path)
    writers = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    publishing, release = threading.Event(), threading.Event()
    reached = [threading.Event(), threading.Event()]
    publish = LiveCheckpoint.publish
    attempts = []

    def blocked(self, path, content):
        attempts.append(content)
        publishing.set()
        assert release.wait(10)
        publish(self, path, content)

    monkeypatch.setattr(LiveCheckpoint, "publish", blocked)
    errors: list[Exception] = []

    def record(index):
        clock.now = 0.0
        stop = threading.Event()
        writer = writers[index]
        count = 0

        def read(frames, **kwargs):
            nonlocal count
            clock.now += PERIOD
            count += 1
            if count == 2:
                assert publishing.wait(3)
            writer._checkpoint_at -= 1
            if count == 12:
                stop.set()
            return np.full(frames, count, np.int16).tobytes()

        def delivered(*args):
            if count == 12:
                reached[index].set()

        windows._capture_windows_stream_to_file(
            SimpleNamespace(get_read_available=lambda: CHUNK, read=read),
            chunk=CHUNK,
            sample_rate=RATE,
            channels=1,
            writer=writer,
            stop_event=stop,
            errors=errors,
            label=SOURCES[index],
            written_frames=[0],
            block_sink=delivered,
        )

    readers = [threading.Thread(target=record, args=(i,)) for i in range(2)]
    for reader in readers:
        reader.start()
    try:
        assert publishing.wait(3)
        assert all(done.wait(2) for done in reached)
        assert all(reader.is_alive() for reader in readers)
    finally:
        release.set()
        for reader in readers:
            reader.join(5)
    assert not errors and not any(reader.is_alive() for reader in readers)
    assert 1 <= len(attempts) <= 2
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.state == "closed"
    for source, writer in zip(saved.document.sources, writers, strict=True):
        assert source.frames == sf.info(writer.path).frames == 12 * CHUNK


def test_external_edit_during_publication_cannot_corrupt_snapshot(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    validate = capture._validate_paths

    def edit(document):
        validate(document)
        capture.document.events[0]["details"]["frames"] = []

    monkeypatch.setattr(capture, "_validate_paths", edit)
    capture._publish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.events[0]["details"]["frames"] == 0
    with pytest.raises(ValidationError):
        capture.validate()


def test_other_channel_cannot_publish_gap_ahead_of_the_wav_header(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    mic, system = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    mic.start_reader()
    try:
        mic.write(np.ones(CHUNK, np.int16))
        mic.checkpoint()
        mic.write(np.zeros(CHUNK, np.int16))
        capture.event(
            "scheduling_gap",
            source=SOURCES[0],
            _elapsed=2 * PERIOD,
            inserted_silence_frames=CHUNK,
            gap_seconds=PERIOD,
            omitted_seconds=0,
        )
        system.write(np.ones(CHUNK, np.int16))
        system.checkpoint()
        saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
        assert saved.document.sources[0].frames == CHUNK
        assert not saved.document.events
    finally:
        mic.close()
        system.close()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.sources[0].frames == 2 * CHUNK
    assert saved.document.events[0]["details"]["inserted_silence_frames"] == CHUNK


@pytest.mark.parametrize("other_ahead", [False, True])
def test_two_gaps_around_real_pcm_preserve_the_initial_silence_boundary(tmp_path, other_ahead):
    capture = CaptureJournal.create(tmp_path)
    if other_ahead:
        other = capture.open_writer(label=SOURCES[1], sample_rate=RATE, channels=1)
        other.write(np.ones(10 * CHUNK, np.int16))
        other.close()
    writer = capture.open_writer(label=SOURCES[0], sample_rate=RATE, channels=1)
    writer.start_reader()
    try:
        for i in range(2):
            if i:
                writer.write(np.ones(CHUNK, np.int16))
            writer.write(np.zeros(CHUNK, np.int16))
            capture.event(
                "scheduling_gap",
                source=SOURCES[0],
                _elapsed=(2 * i + 1) * PERIOD,
                inserted_silence_frames=CHUNK,
                gap_seconds=PERIOD,
                omitted_seconds=0,
            )
    finally:
        writer.close()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert [e["details"]["inserted_silence_frames"] for e in saved.document.events] == [
        CHUNK,
        CHUNK,
    ]


def test_close_checkpoints_tail_before_waiting_for_slow_journal(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    busy, release, draining = threading.Event(), threading.Event(), threading.Event()
    stop = capture._stop_reader

    def hold(*args):
        busy.set()
        assert release.wait(5)

    def drain():
        draining.set()
        stop()

    monkeypatch.setattr(LiveCheckpoint, "publish", hold)
    monkeypatch.setattr(capture, "_stop_reader", drain)
    writer.start_reader()
    block = np.arange(CHUNK, dtype=np.int16)
    writer.write(block)
    writer.checkpoint(live=True)
    assert busy.wait(2)
    writer.write(-block)
    closer = threading.Thread(target=writer.close)
    closer.start()
    try:
        assert draining.wait(2)
        recovered = capture.recording_session().sources[0]
        assert recovered.frames == 2 * CHUNK
        pcm, _ = sf.read(recovered.path, dtype="int16")
        np.testing.assert_array_equal(pcm, np.concatenate((block, -block)))
    finally:
        release.set()
        closer.join(3)
    assert not closer.is_alive()


def test_one_dual_reader_stall_does_not_feed_back_into_more_silence(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    local = threading.local()
    # Give each reader its own deterministic timeline. Both still compete for
    # the same journal and have to reach the next device read together.
    clock = SimpleNamespace(
        perf_counter=lambda: local.now,
        monotonic=lambda: getattr(local, "now", 0.0),
    )
    monkeypatch.setattr(windows, "time", clock)
    monkeypatch.setattr(journal, "time", clock)
    writers = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    rendezvous = threading.Barrier(2, timeout=5)
    publish = LiveCheckpoint.publish
    charges = [0, 0]

    def slow_publish(self, *args, **kwargs):
        if hasattr(local, "reader"):
            charges[local.reader] += 1
            local.now += 0.040
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(LiveCheckpoint, "publish", slow_publish)
    errors: list[Exception] = []
    delivered: dict[str, list[np.ndarray]] = {source: [] for source in SOURCES}

    def record(index):
        local.reader = index
        local.now = 0.0
        local.reads = 0
        stop = threading.Event()

        def read(frames, **kwargs):
            rendezvous.wait()
            local.reads += 1
            local.now += PERIOD
            if local.reads == 4:
                local.now += 1.5 * PERIOD
            if local.reads == 48:
                stop.set()
            return np.full(frames, 100 * index + local.reads, np.int16).tobytes()

        windows._capture_windows_stream_to_file(
            SimpleNamespace(get_read_available=lambda: CHUNK, read=read),
            chunk=CHUNK,
            sample_rate=RATE,
            channels=1,
            writer=writers[index],
            stop_event=stop,
            errors=errors,
            label=SOURCES[index],
            written_frames=[0],
            start_time=0.0,
            block_sink=lambda label, data, *_: delivered[label].append(data.copy()),
        )

    readers = [threading.Thread(target=record, args=(i,)) for i in range(2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(15)
        assert not reader.is_alive()
    assert not errors
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    gaps = [e["details"] for e in saved.document.events if e["kind"] == "scheduling_gap"]
    silence = [sum(not np.any(block) for block in delivered[label]) for label in SOURCES]
    assert (silence, len(gaps), charges) == ([1, 1], 2, [0, 0])
    assert {gap["source"]: gap["inserted_silence_frames"] for gap in gaps} == dict.fromkeys(
        SOURCES, CHUNK
    )
    for i, writer in enumerate(writers):
        expected = np.repeat(np.insert(np.arange(1, 49) + 100 * i, 4, 0), CHUNK)
        wav, rate = sf.read(writer.path, dtype="int16")
        assert rate == RATE
        assert saved.document.sources[i].frames == len(expected)
        np.testing.assert_array_equal(wav, expected)
        np.testing.assert_array_equal(np.concatenate(delivered[SOURCES[i]]).ravel(), expected)


@pytest.mark.parametrize("spacing", [0.0, 1.0])
def test_gap_storm_bounds_journal_without_losing_source_totals(tmp_path, monkeypatch, spacing):
    capture = CaptureJournal.create(tmp_path)
    with monkeypatch.context() as patch:
        # Isolate event accounting from disk latency, then really persist/reload.
        patch.setattr(capture, "_publish", lambda **kwargs: None)
        for i in range(2000):
            capture.event(
                "scheduling_gap",
                _elapsed=i * spacing,
                source=SOURCES[i % 2],
                inserted_silence_frames=CHUNK,
                gap_seconds=PERIOD + 0.001,
                omitted_seconds=0.001,
            )
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    events = saved.document.events
    assert events[-1]["kind"] == "capture_stopped"
    assert len(events) < 100
    assert (saved.directory / "journal.json").stat().st_size < 64 * 1024
    for source in SOURCES:
        gaps = [e["details"] for e in events[:-1] if e["details"]["source"] == source]
        assert sum(g["inserted_silence_frames"] for g in gaps) == 1000 * CHUNK
        assert sum(g["gap_seconds"] for g in gaps) == pytest.approx(1000 * (PERIOD + 0.001))
        assert sum(g["omitted_seconds"] for g in gaps) == pytest.approx(1.0)


def test_checkpoints_do_not_revalidate_unchanged_history(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    capture.document.events *= 2000
    capture.validate()
    capture._publish()
    capture = CaptureJournal.load(tmp_path, capture.document.capture_id)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    validate = SessionEventMetadata.model_validate
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return validate(*args, **kwargs)

    monkeypatch.setattr(SessionEventMetadata, "model_validate", staticmethod(counted))
    try:
        capture.event("resumed", source="microphone", frames=0)
        writer.checkpoint()
    finally:
        writer.close()
    capture.validate()
    assert calls == 1


@pytest.mark.parametrize("mutation", ["append", "replace", "nested"])
def test_external_event_edits_are_revalidated(tmp_path, mutation):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    events = capture.document.events
    if mutation == "append":
        events.append({})
    elif mutation == "replace":
        events[0] = {}
    else:
        events[0]["details"]["frames"] = []
    with pytest.raises(ValidationError):
        capture.validate()
