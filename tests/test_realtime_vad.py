"""Exercise turn boundaries synchronously, before idle or shutdown can force a commit."""

from unittest.mock import Mock

import numpy as np
import pytest
from here.transcription import realtime
from test_here_realtime import _feed as feed_worker
from test_here_realtime import create as create
from test_here_realtime import wire as wire


@pytest.fixture
def stream(monkeypatch):
    owner = Mock(spec=realtime.RealtimeTranscriber)
    owner._connection = Mock()
    owner._streaming = Mock()
    stream = realtime._Stream(owner, "synthetic-only")
    monkeypatch.setattr(stream, "poll", lambda: None)
    return stream


def _feed(stream, packets, level=1200):
    packet = np.full(2400, level / 32768, dtype=np.float32)
    for _ in range(packets):
        stream.append(packet)


def _tone(rms, *, modulated=False, frequency=60):
    t = np.arange(2400) / 24000
    signal = np.sin(2 * np.pi * frequency * t)
    if modulated:
        signal *= 1 + 0.6 * np.sin(2 * np.pi * 8 * t)
    return (signal * rms / np.sqrt(np.mean(signal**2))).astype(np.float32)


@pytest.mark.parametrize("level", [0.010, 0.012])
def test_quiet_speech_commits_on_pause(stream, level):
    packet = _tone(level, modulated=True, frequency=180)
    for _ in range(30):
        stream.append(packet)
    assert stream.voiced
    _feed(stream, 6, 0)
    assert len(stream.pending) == 1 and stream.pending[0].start == 0


def test_stationary_hum_after_digital_silence_stays_local(stream):
    _feed(stream, 30, 0)
    for _ in range(180):
        stream.append(_tone(0.009))
    assert not stream.has_signal and not stream.pending
    stream.owner._connection.send.assert_not_called()


def test_stationary_hum_allows_pause_commit(stream):
    _feed(stream, 10)
    for _ in range(100):
        stream.append(_tone(0.012))
    assert len(stream.pending) == 1 and not stream.voiced
    assert stream.turn_start < 2 * 24000


def test_quiet_speech_after_hum_does_not_train_the_floor(stream):
    for _ in range(50):
        stream.append(_tone(0.009))
    floor = stream.noise_floor
    for _ in range(30):
        stream.append(_tone(0.010, modulated=True, frequency=180))
    assert stream.voiced and stream.noise_floor == floor


@pytest.mark.parametrize("echo", ["es-419", "ES", None, "omitted"])
def test_optional_language_echo(wire, create, echo):
    receive = wire.receive

    def update(kind, **fields):
        if kind == "session.updated":
            config = fields["session"]["audio"]["input"]["transcription"]
            if echo == "omitted":
                del config["language"]
            else:
                config["language"] = echo
        receive(kind, **fields)

    wire.receive = update
    worker = create(language="es")
    feed_worker(worker)
    assert worker.complete().final_text == "Confirmado"


def test_soft_pause_waits_for_two_quiet_packets_after_ten_seconds(stream):
    _feed(stream, 90)
    _feed(stream, 2, 0)
    _feed(stream, 8)
    _feed(stream, 1, 0)
    assert not stream.pending
    _feed(stream, 1, 0)
    assert len(stream.pending) == 1
    assert stream.turn_start == 102 * 2400


def test_natural_pause_tolerates_a_short_dip_and_commits_after_six_quiet_packets(stream):
    _feed(stream, 8)
    _feed(stream, 1, 0)
    stream.append(np.zeros(1200, dtype=np.float32))
    _feed(stream, 3)
    _feed(stream, 5, 0)
    assert not stream.pending
    _feed(stream, 1, 0)
    assert len(stream.pending) == 1


@pytest.mark.parametrize(("background", "expected"), [(0, True), (200, False)])
def test_same_signal_depends_on_recent_noise_floor(stream, background, expected):
    _feed(stream, 160, background)
    stream.append(_tone(0.007, modulated=True, frequency=180))
    assert stream.voiced is expected


def test_room_hum_and_sparse_spikes_do_not_mask_end_of_speech(stream):
    hum = (0.009 * np.sin(2 * np.pi * 60 * np.arange(2400) / 24000)).astype(np.float32)
    for _ in range(160):
        stream.append(hum)
    assert stream.frames == 16 * 24000
    assert not stream.has_signal and not stream.voiced
    stream.owner._connection.send.assert_not_called()
    _feed(stream, 10)
    assert stream.voiced
    noisy = hum.copy()
    noisy[500] = 0.8
    for _ in range(6):
        stream.append(noisy)
    assert len(stream.pending) == 1 and not stream.voiced
