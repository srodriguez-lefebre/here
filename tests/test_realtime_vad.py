"""Exercise turn boundaries synchronously, before idle or shutdown can force a commit."""

from unittest.mock import Mock

import numpy as np
import pytest
from here.transcription import realtime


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
    _feed(stream, 1, 330)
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
