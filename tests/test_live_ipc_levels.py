"""A slow PCM consumer must not interrupt per-source signal monitoring."""

import io
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from here.audio_helper import OwnedHelper, _encode
from here.recording import helper_worker, windows
from here.recording.journal import CaptureJournal

MIC = "microphone"
SYSTEM = "system audio"
CHUNK = 1024
RATE = 48_000


def test_parent_buffers_dual_audio_burst_before_consumer_starts():
    script = """
import json, sys
sys.stdin.buffer.readline()
for i in range(180):
    print(json.dumps({"kind": "block", "offset": i}))
print(json.dumps({"kind": "result", "value": "complete"}))
"""
    helper = OwnedHelper("capture", {}, command=[sys.executable, "-c", script])
    assert helper.result(10) == "complete"
    assert not helper.dropped
    assert helper.messages.maxsize == 512
    assert [helper.messages.get_nowait()["offset"] for _ in range(180)] == list(range(180))


def _capture_with_blocked_sender(tmp_path, monkeypatch, burst):
    journal = CaptureJournal.create(tmp_path)
    parameters = {"sessions_root": str(tmp_path), "capture_id": journal.document.capture_id}
    release = threading.Event()
    ticks: list[dict] = []
    blocks: list[dict] = []
    silence = np.zeros((CHUNK, 1), dtype=np.int16)

    def emit(message):
        if message["kind"] == "block":
            assert release.wait(5)
            blocks.append(message)
        elif message["kind"] == "tick":
            ticks.append(message)
            release.set()

    # Drive real helper tick boundaries without sleeping or opening an audio device.
    def capture(*, block_sink, **kwargs):
        def next_interval(_timeout):
            if not ticks:
                for _ in range(burst // 2):
                    for source in (MIC, SYSTEM):
                        block_sink(source, silence, RATE, 1)
            elif len(ticks) == 1:
                stereo = np.tile(np.array([-32768, 0], dtype=np.int16), (CHUNK, 1))
                block_sink(MIC, stereo, RATE, 2)
                block_sink(SYSTEM, silence, RATE, 1)
            elif len(ticks) == 2:
                block_sink(MIC, silence, RATE, 1)
                block_sink(SYSTEM, np.full_like(silence, 8192), RATE, 1)
            else:
                return True
            return False

        return SimpleNamespace(
            opened_sources=(),
            _done_event=SimpleNamespace(wait=next_interval),
            stop=lambda: None,
            wait=lambda: None,
        )

    monkeypatch.setattr(windows, "_ThreadedWindowsRecording", capture)
    monkeypatch.setattr(
        helper_worker, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO()))
    )
    result = helper_worker._capture(parameters, emit)
    return result, ticks, blocks


def test_child_buffers_short_dual_audio_catchup_without_losing_pcm(tmp_path, monkeypatch):
    result, _, blocks = _capture_with_blocked_sender(tmp_path, monkeypatch, 180)
    assert not result["live_dropped"]
    for source in (MIC, SYSTEM):
        offsets = [b["offset"] for b in blocks if b["label"] == source]
        assert offsets == list(range(0, 92 * CHUNK, CHUNK))


def test_child_reports_fresh_signal_and_duration_on_every_tick_after_overflow(
    tmp_path, monkeypatch
):
    result, ticks, blocks = _capture_with_blocked_sender(tmp_path, monkeypatch, 600)
    assert result["live_dropped"]
    assert len(blocks) < 600
    assert len(ticks) == 3
    for i, tick in enumerate(ticks):
        frames = (300 + i) * CHUNK
        assert tick["live_dropped"]
        assert tick["counts"] == {MIC: frames, SYSTEM: frames}
        for source in (MIC, SYSTEM):
            assert tick["recorded_seconds"][source] == pytest.approx(frames / RATE)
    assert ticks[1]["levels"][MIC] == pytest.approx([1.0, 2**-0.5])
    assert ticks[1]["levels"][SYSTEM] == pytest.approx([0.0, 0.0])
    assert ticks[2]["levels"][MIC] == pytest.approx([0.0, 0.0])
    assert ticks[2]["levels"][SYSTEM] == pytest.approx([0.25, 0.25])


@pytest.mark.parametrize("source,other", [(MIC, SYSTEM), (SYSTEM, MIC)])
@pytest.mark.parametrize("succeeds", [True, False])
def test_switch_clears_only_replaced_device_levels_before_next_tick(
    tmp_path, monkeypatch, source, other, succeeds
):
    journal = CaptureJournal.create(tmp_path)
    command = {"command": "switch_device", "source": source, "device_id": 9, "request_id": 1}
    stdin = SimpleNamespace(buffer=io.BytesIO(_encode(command)))
    monkeypatch.setattr(helper_worker, "sys", SimpleNamespace(stdin=stdin))
    switched = threading.Event()
    reports: list[dict] = []
    ticks: list[dict] = []

    def emit(message):
        if message["kind"] == "switch_result":
            reports.append(message)
            switched.set()
        elif message["kind"] == "tick":
            ticks.append(message)

    def capture(*, block_sink, **kwargs):
        silence = np.zeros((CHUNK, 1), dtype=np.int16)
        block_sink(other, np.full_like(silence, 8192), RATE, 1)

        def run_switch():
            # One last loud block arrives while the old device is still active.
            block_sink(source, np.full_like(silence, 16384), RATE, 1)
            if not succeeds:
                raise OSError("synthetic device unavailable")

        def next_interval(_timeout):
            if ticks:
                return True
            assert switched.wait(3)
            block_sink(source, silence, RATE, 1)
            return False

        return SimpleNamespace(
            opened_sources=(),
            _done_event=SimpleNamespace(wait=next_interval),
            prepare_switch=lambda label, index: run_switch,
            stop=lambda: None,
            wait=lambda: None,
        )

    monkeypatch.setattr(windows, "_ThreadedWindowsRecording", capture)
    parameters = {"sessions_root": str(tmp_path), "capture_id": journal.document.capture_id}
    helper_worker._capture(parameters, emit)
    assert reports[0]["ok"] is succeeds
    (tick,) = ticks
    assert tick["counts"] == {source: 2 * CHUNK, other: CHUNK}
    assert tick["levels"][other] == pytest.approx([0.25, 0.25])
    expected = 0.0 if succeeds else 0.5
    assert tick["levels"][source] == pytest.approx([expected, expected])
