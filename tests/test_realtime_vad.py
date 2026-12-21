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
    owner._turn_detection = None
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


@pytest.mark.parametrize("plosive_onset", [False, True])
@pytest.mark.parametrize("sweep", [0.25, 7])
def test_quiet_dual_source_speech_stays_continuous(stream, plosive_onset, sweep):
    rng = np.random.default_rng(2026)

    def room():
        return rng.normal(0, 0.0003, 2400).astype(np.float32)

    for _ in range(20):
        stream.append(room())
    stream.owner._connection.send.assert_not_called()
    assert not stream.pending

    # Slowly changing pitch, sustained vowels, and occasional consonant bursts.
    t = np.arange(6 * 24000) / 24000
    phase = 2 * np.pi * (130 * t + sweep * t**2)
    vowel = sum(np.cos(n * phase) for n in range(1, 11))
    for i, packet in enumerate(vowel.reshape(-1, 2400)):
        packet /= np.sqrt(np.mean(packet**2))
        if i % 10 == (0 if plosive_onset else 5):
            packet[1000] = 12
            assert np.count_nonzero(np.abs(packet) > 1.2) > 12
        mic = packet * (0.008, 0.016, 0.024)[i // 20]
        # The second source is silent. The mixer still averages both inputs.
        stream.append((mic * 0.5 + room()).astype(np.float32))
        assert stream.voiced and not stream.pending
    for _ in range(20):
        stream.append(room())
    assert not stream.voiced and len(stream.pending) == 1
    assert stream.pending[0].start <= 2 * 24000
    assert 8 * 24000 <= stream.pending[0].end <= 9 * 24000


def test_stationary_hum_after_digital_silence_stays_local(stream):
    _feed(stream, 30, 0)
    for _ in range(180):
        stream.append(_tone(0.009))
    assert not stream.has_signal and not stream.pending
    stream.owner._connection.send.assert_not_called()


def test_quiet_single_carrier_does_not_start_a_turn(stream):
    _feed(stream, 20, 0)
    t = np.arange(3 * 24000) / 24000
    tone = 0.004 * np.sin(2 * np.pi * 120 * t) * (1 + 0.4 * np.sin(2 * np.pi * 6 * t))
    for packet in tone.astype(np.float32).reshape(-1, 2400):
        stream.append(packet)
    assert stream.owner._connection.send.call_count == 0


def test_quiet_modulated_tone_does_not_start_a_turn(stream):
    _feed(stream, 20, 0)
    for _ in range(30):
        stream.append(_tone(0.003, modulated=True, frequency=180))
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


def _changing_speech(speech_rms, depth):
    # Continuous pitch sweep with a changing syllabic envelope across packet boundaries.
    t = np.arange(3 * 24000) / 24000
    carrier = np.sin(2 * np.pi * (160 * t + 12 * t**2))
    speech = carrier * (1 + depth * np.sin(2 * np.pi * 10 * t + np.sin(4 * t)))
    return speech * speech_rms / np.sqrt(np.mean(speech**2))


@pytest.mark.parametrize(
    ("speech_rms", "depth", "lead_seconds"),
    [(0.008, 0.20, 0), (0.008, 0.55, 0), (0.009, 0.55, 0), (0.009, 0.55, 5)],
)
def test_quiet_speech_in_gaussian_noise_commits_on_pause(stream, speech_rms, depth, lead_seconds):
    start = lead_seconds * 24000
    speech = _changing_speech(speech_rms, depth)
    end = start + speech.size
    audio = np.random.default_rng(42).standard_normal(end + 6 * 2400)
    audio *= 0.002 / np.sqrt(np.mean(audio**2))
    audio[start:end] += speech
    packets = audio.astype(np.float32).reshape(-1, 2400)
    for packet in packets[: start // 2400]:
        stream.append(packet)
    stream.owner._connection.send.assert_not_called()
    for packet in packets[start // 2400 : -6]:
        stream.append(packet)
    assert stream.voiced and not stream.pending
    for packet in packets[-6:]:
        stream.append(packet)
    assert len(stream.pending) == 1 and not stream.voiced
    assert stream.pending[0].start <= start
    assert stream.pending[0].end >= end


@pytest.mark.parametrize(("speech_rms", "depth"), [(0.008, 0.20), (0.008, 0.55), (0.009, 0.55)])
def test_quiet_changing_speech_just_above_hum_commits(stream, speech_rms, depth):
    for _ in range(50):
        stream.append(_tone(0.0079))
    stream.owner._connection.send.assert_not_called()
    speech = _changing_speech(speech_rms, depth)
    for packet in speech.astype(np.float32).reshape(-1, 2400):
        stream.append(packet)
    assert stream.voiced
    _feed(stream, 6, 0)
    assert len(stream.pending) == 1 and not stream.voiced
    assert stream.pending[0].start <= 5 * 24000
    assert stream.pending[0].end >= 8 * 24000


@pytest.mark.parametrize(("first", "second"), [(50, 60), (100, 120)])
def test_stationary_two_tone_hum_stays_local(stream, first, second):
    # Both tones complete whole cycles per packet. Their beats repeat unchanged.
    t = np.arange(2400) / 24000
    hum = 0.009 * (np.sin(2 * np.pi * first * t) + np.sin(2 * np.pi * second * t))
    assert np.sqrt(np.mean(hum**2)) == pytest.approx(0.009)
    for _ in range(180):
        stream.append(hum.astype(np.float32))
    stream.owner._connection.send.assert_not_called()
    assert not stream.pending and not stream.has_signal


@pytest.mark.parametrize("fundamental", [110, 120, 130])
@pytest.mark.parametrize("sources", [1, 2])
def test_low_pitched_harmonic_speech_commits_on_pause(stream, fundamental, sources):
    t = np.arange(3 * 24000) / 24000
    phase = 2 * np.pi * fundamental * t
    speech = sum(np.sin(n * phase) / n for n in range(1, 9))
    speech *= 1 + 0.20 * np.sin(2 * np.pi * 6 * t)
    speech *= (0.008 if sources == 2 else 0.009) / np.sqrt(np.mean(speech**2))
    mixer = realtime._Mixer(expected=sources)
    mixer.append(("mic", speech.astype(np.float32), 24000, 1))
    if sources == 2:
        mixer.append(("system", np.zeros(speech.size, dtype=np.float32), 24000, 1))
    rng = np.random.default_rng(42)
    lead = 20 if sources == 2 else 0
    for _ in range(lead):
        stream.append(rng.normal(0, 0.0003, 2400).astype(np.float32))
    assert stream.owner._connection.send.call_count == 0
    for packet in mixer.packets():
        if sources == 2:
            packet += rng.normal(0, 0.0003, 2400).astype(np.float32)
        stream.append(packet)
    assert stream.voiced and not stream.pending
    _feed(stream, 6, 0)
    assert len(stream.pending) == 1 and not stream.voiced
    assert stream.pending[0].start <= lead * 2400
    assert stream.pending[0].end >= lead * 2400 + speech.size


@pytest.mark.parametrize(
    "frequencies",
    [(51, 61), (50, 59), (50, 60, 100), (150, 180), (180, 200), (150, 183), (180, 203)],
)
def test_continuous_stationary_hum_stays_local(stream, frequencies):
    # Keep phase continuous across packet boundaries even for off-bin frequencies.
    t = np.arange(18 * 24000) / 24000
    hum = sum(np.sin(2 * np.pi * frequency * t) for frequency in frequencies)
    hum *= 0.009 / np.sqrt(np.mean(hum**2))
    for packet in hum.astype(np.float32).reshape(-1, 2400):
        stream.append(packet)
    assert stream.owner._connection.send.call_count == 0
    assert not stream.pending and not stream.has_signal


@pytest.mark.parametrize("kind", ["gaussian", "pink", "pink_low", "fan"])
def test_stationary_broadband_noise_stays_local(stream, kind):
    noise = np.random.default_rng(3 if kind == "pink_low" else 42).standard_normal(18 * 24000)
    if kind != "gaussian":
        frequencies = np.fft.rfftfreq(noise.size, 1 / 24000)
        if kind.startswith("pink"):
            # Include slow rumble as well as a high-pass filtered variant.
            gain = 1 / np.sqrt(np.maximum(frequencies, 1 if kind == "pink_low" else 20))
        else:
            # Steady air hiss with a faint motor harmonic.
            gain = ((frequencies >= 350) & (frequencies <= 4500)).astype(float)
        noise = np.fft.irfft(np.fft.rfft(noise) * gain)
        if kind == "fan":
            noise += 0.15 * np.sin(2 * np.pi * 120 * np.arange(noise.size) / 24000)
    noise *= 0.009 / np.sqrt(np.mean(noise**2))
    packets = noise.astype(np.float32).reshape(-1, 2400)
    for packet in packets:
        stream.append(packet)
    assert stream.owner._connection.send.call_count == 0
    assert not stream.pending and not stream.has_signal
    _feed(stream, 10)
    for packet in packets[:10]:
        stream.append(packet)
    assert len(stream.pending) == 1 and not stream.voiced


def test_sudden_fan_hiss_does_not_hold_a_turn_open(stream):
    _feed(stream, 10)
    noise = np.random.default_rng(42).standard_normal(24000)
    frequencies = np.fft.rfftfreq(noise.size, 1 / 24000)
    noise = np.fft.irfft(np.fft.rfft(noise) * (frequencies >= 350) * (frequencies <= 4500))
    for packet in (noise * 0.009 / noise.std()).astype(np.float32).reshape(-1, 2400):
        stream.append(packet)
    assert len(stream.pending) == 1 and not stream.voiced


def test_loud_three_sample_click_stays_local(stream):
    packet = np.zeros(2400, dtype=np.float32)
    packet[500:503] = 0.9
    stream.append(packet)
    stream.commit()
    assert stream.owner._connection.send.call_count == 0
    assert not stream.pending and not stream.has_signal


def test_change_from_single_to_repeating_pair_does_not_start_a_turn(stream):
    for _ in range(50):
        stream.append(_tone(0.0065))
    t = np.arange(2400) / 24000
    hum = 0.009 * (np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 60 * t))
    for _ in range(30):
        stream.append(hum.astype(np.float32))
    assert not stream.has_signal


def test_tonal_envelope_that_changes_between_packets_is_not_a_stationary_beat(stream):
    t = np.arange(2400) / 24000
    for i in range(30):
        # Same RMS and frequencies as the hum, but a shifting envelope.
        packet = 0.009 * (np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 120 * t + i))
        stream.append(packet.astype(np.float32))
    assert stream.voiced
    _feed(stream, 6, 0)
    assert len(stream.pending) == 1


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
    _feed(stream, 17)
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
    for _ in range(2):
        stream.append(_tone(0.007, modulated=True, frequency=180))
        stream.owner._connection.send.assert_not_called()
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
    for _ in range(9):
        stream.append(noisy)
    assert len(stream.pending) == 1 and not stream.voiced


@pytest.mark.parametrize(("speech", "quiet"), [(19, 8), (20, 5)])
def test_manual_pause_threshold_counts_only_voiced_frames(stream, speech, quiet):
    _feed(stream, 10, 0)
    _feed(stream, speech)
    _feed(stream, quiet, 0)
    assert not stream.pending
    stream.append(np.zeros(1200, dtype=np.float32))
    assert len(stream.pending) == 1


def test_semantic_tail_falls_back_once_after_fifteen_quiet_packets(stream):
    stream.owner._turn_detection = "semantic_vad"
    _feed(stream, 10)
    _feed(stream, 14, 0)
    assert stream.voiced and not stream.pending
    _feed(stream, 1, 0)
    assert not stream.voiced and len(stream.pending) == 1
    assert stream.pending[0].end == 25 * 2400
    sent = stream.owner._connection.send.call_count
    _feed(stream, 30, 0)
    assert stream.owner._connection.send.call_count == sent


def test_delayed_semantic_boundary_keeps_resumed_audio_after_local_gap(stream):
    stream.owner._turn_detection = "semantic_vad"
    _feed(stream, 20, 0)
    _feed(stream, 3)
    _feed(stream, 5, 0)
    _feed(stream, 2)
    stream._handle(
        {"type": "input_audio_buffer.speech_stopped", "item_id": "a", "audio_end_ms": 1100}
    )
    stream._handle({"type": "input_audio_buffer.committed", "item_id": "a"})
    assert stream.voiced
    stream.commit()
    assert [(t.start, t.end) for t in stream.pending] == [(40800, 67200), (67200, 72000)]
