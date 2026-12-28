"""Live dictation over in-memory sockets and synthetic PCM only."""

import threading
import time
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from here.transcription import live_feed
from here.transcription.live_feed import GentleGain, LiveDictationFeed, StreamingResampler
from test_here_realtime import Socket
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

MIC, SYS = "microphone", "system audio"
N = 1536


@pytest.mark.parametrize("rate", [48000, 44100])
def test_streaming_fir_preserves_phase_across_boundaries(rate):
    signal = (0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)
    for size in (round(rate * 0.064), 511):
        fir = StreamingResampler(rate)
        out = np.concatenate(
            [fir.process(signal[i : i + size]) for i in range(0, len(signal), size)]
        )
        assert abs(len(out) - 24000) <= 1
        assert np.max(np.abs(np.diff(out[64:]))) < 0.08
        assert np.max(out) > 0.47
        np.testing.assert_allclose(out, StreamingResampler(rate).process(signal), atol=1e-5)


def test_gentle_gain_tracks_speech_without_boosting_silence_or_clipping():
    gain = GentleGain()

    def block(value):
        return gain.process(np.full(N, value, dtype=np.float32))

    silence = np.concatenate([block(0.0005) for _ in range(100)])
    assert np.max(silence) < 0.001
    quiet = np.concatenate([block(0.008) for _ in range(50)])
    assert 0.085 < quiet[-1] <= 0.008 * 12
    # Even the first attack is spread across the entire 64 ms packet.
    assert np.max(np.abs(np.diff(quiet))) < 0.008 * 12 * 0.20 / (N - 1)
    assert np.max(np.abs(block(1.0))) < 0.95


def _tone(rms, hz=187.5, rate=24000):
    t = np.arange(N * rate // 24000) / rate
    return (rms * np.sqrt(2) * np.sin(2 * np.pi * hz * t)).astype(np.float32)


@pytest.mark.parametrize("level, target", [(0.002, 0.024), (0.15, 0.09)])
def test_gain_tracks_notebook_and_headset_levels(level, target):
    gain = GentleGain()
    tone = _tone(level)
    packets = np.stack([gain.process(tone) for _ in range(32)])
    levels = np.sqrt(np.mean(packets**2, axis=1))
    assert np.max(np.abs(packets)) < 0.95
    # The soft limiter leaves the settled RMS just below the 0.09–0.10 target.
    assert target - 0.002 <= levels[-1] <= (0.024 if level < target else 0.10)
    if level < target:
        assert level < levels[0] < levels[5] < levels[-1]
        assert levels[5] > 0.016
    else:
        assert levels[0] > levels[5] > levels[-1]
        assert levels[5] < level


@pytest.mark.parametrize("rms, voiced", [(0.0014, False), (0.0024, True)])
def test_gain_requires_an_onset_above_the_learned_spectrum(rms, voiced):
    gain = GentleGain()
    for _ in range(48):
        gain.process(_tone(0.001))
    gain.process(_tone(rms))
    assert gain.voiced == voiced


def test_gain_adapts_to_a_quiet_room_without_learning_modulated_speech_as_noise():
    gain = GentleGain()
    for i in range(80):
        voice = gain.process(_tone(0.0035 if i % 2 else 0.0024))
    assert np.sqrt(np.mean(voice**2)) > 0.04
    # After a pause in a quieter room the old fan must not mask a softer speaker.
    for _ in range(48):
        gain.process(np.zeros(N, np.float32))
    assert np.sqrt(np.mean(gain.process(_tone(0.0015)) ** 2)) > 0.003


def test_stationarity_window_can_include_a_block_with_no_ac_power():
    gain = GentleGain()
    carrier = _tone(0.002, 375)
    quiet = np.full(N, 2**-12, np.float32)
    with np.errstate(invalid="raise", divide="raise"):
        for i in range(72):
            gain.process(quiet if 20 <= i < 24 else carrier)
    assert gain.voiced


def test_gain_handles_a_full_scale_impulse_after_quiet_speech():
    gain = GentleGain()
    for i in range(60):
        gain.process(_tone(0.002 if i % 2 else 0.003))
    assert gain.gain > 11
    impulse = np.zeros(N, np.float32)
    impulse[0], impulse[-1] = 1.0, -1.0
    assert np.max(np.abs(gain.process(impulse))) < 0.95


@pytest.mark.parametrize("rms", [0.15, 0.50, 0.60])
def test_loud_onset_above_stationary_noise_is_immediate_and_finite(rms):
    gain = GentleGain()
    for _ in range(16):
        gain.process(_tone(0.001))
    loud = gain.process(_tone(rms))
    assert gain.voiced and np.isfinite(loud).all()
    assert 0.08 < np.max(np.abs(loud)) < 0.95


def test_stationary_hiss_after_silence_stays_below_the_voice_gate():
    gain = GentleGain()
    for _ in range(64):
        gain.process(np.zeros(N, np.float32))
    rng = np.random.default_rng(12)
    for _ in range(80):
        noise = rng.normal(scale=0.0012, size=N).astype(np.float32)
        gain.process(noise)
        assert not gain.voiced


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_gain_rejects_nonfinite_input_without_corrupting_history(invalid):
    gain = GentleGain()
    gain.process(_tone(0.0005, 125))
    for _ in range(12):
        gain.process(_tone(0.003))
    assert gain.voiced
    noise = deepcopy(gain._noise)
    recent = deepcopy(list(gain._recent))
    previous = gain.gain
    packet = _tone(0.003)
    packet[N // 2] = invalid
    result = gain.process(packet)
    assert not gain.voiced and result.dtype == np.float32
    np.testing.assert_array_equal(result, np.zeros(N, np.float32))
    assert gain.gain == previous
    np.testing.assert_equal(gain._noise, noise)
    np.testing.assert_equal(list(gain._recent), recent)


class Wire(Socket):
    def __init__(self):
        super().__init__()
        self.reply = lambda message: None

    def recv(self, timeout=None):
        message = super().recv(timeout)
        if message == "disconnect":
            raise ConnectionError("synthetic disconnect")
        return message

    def close(self):
        super().close()
        self.messages.put("disconnect")

    @property
    def config(self):
        return self.sent[0]["session"]["audio"]["input"]


def wait_until(condition, timeout=3):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


@pytest.fixture
def start():
    workers = []

    def create(**options):
        calls = []
        sockets = []

        def connect(uri, **kwargs):
            socket = Wire()
            sockets.append(socket)
            return socket.connect(uri, **kwargs)

        options.setdefault("connect_fn", connect)
        feed = LiveDictationFeed(
            api_key="synthetic", on_text=lambda text, final: calls.append((text, final)), **options
        )
        workers.append(feed)
        return feed, sockets, calls

    yield create
    for worker in workers:
        worker.abort()
        worker.cleanup()
        worker.wait_closed()


def send(feed, label=MIC, count=1, value=2000):
    for _ in range(count):
        feed.submit_block(label, np.full((N, 1), value, dtype=np.int16), 24000, 1)


@pytest.fixture
def microphone(start, monkeypatch):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    feed, sockets, _ = start()

    def submit(samples, rate=24000, *, pause=False, block_size=None):
        nonlocal now
        if pause:
            now += 1.0
        size = block_size or len(samples)
        for offset in range(0, len(samples), size):
            feed.submit_block(MIC, samples[offset : offset + size], rate, 1)
            channel = feed._channels[MIC]
            # The synthetic source can outrun the bounded capture queue.
            if channel.blocks.qsize() >= 96:
                wait_until(lambda: channel.blocks.qsize() <= 48)
        # This marker is dequeued only after all previous packets reached the gate.
        now += 0.064
        channel.put((np.empty(0, np.float32), rate, 1, now))
        wait_until(lambda: channel.last_block_at == now)
        assert len(sockets) == 1
        return sockets[0]

    return submit


@pytest.mark.parametrize("rate", [24000, 48000])
@pytest.mark.parametrize("kind", ["gaussian", "dc", "fan"])
@pytest.mark.parametrize("rms", [0.0005, 0.0012, 0.0015, 0.0020, 0.0050])
def test_stationary_microphone_startup_never_opens_a_turn(microphone, rate, kind, rms):
    size = 600 * N * rate // 24000
    if kind == "gaussian":
        samples = np.random.default_rng(12).normal(scale=rms, size=size).astype(np.float32)
    elif kind == "dc":
        samples = np.full(size, rms, np.float32)
    else:
        samples = np.tile(_tone(rms, 125, rate), 600)
    if rate == 48000:
        microphone(np.zeros(16 * N * 2, np.float32), rate)
    wire = microphone(samples, rate, pause=rate == 48000)
    assert (len(wire.audio) // (N * 2), len(wire.commits)) == (0, 0)


def _normalize(samples, rms):
    return (samples * (rms / np.sqrt(np.mean(samples**2)))).astype(np.float32)


def _filtered_noise(size, rate, band=None, *, seed=1234):
    spectrum = np.fft.rfft(np.random.default_rng(seed).normal(size=size))
    hz = np.fft.rfftfreq(size, 1 / rate)
    if band is None:  # Pink noise.
        spectrum[0] = 0
        spectrum[1:] /= np.sqrt(hz[1:])
    else:
        spectrum[(hz < band[0]) | (hz > band[1])] = 0
    return _normalize(np.fft.irfft(spectrum, n=size), 0.002)


@pytest.mark.parametrize("rate", [24000, 48000])
@pytest.mark.parametrize("block_size", [960, 1024, 1920])
@pytest.mark.parametrize("kind", ["beat", "rumble", "switched"])
def test_low_frequency_noise_never_opens_a_turn(microphone, kind, rate, block_size):
    size = 600 * N * rate // 24000
    if kind == "beat":
        phase = 2 * np.pi * np.arange(size) / rate
        samples = _normalize(np.sin(125 * phase) + 0.2 * np.sin(128 * phase), 0.002)
    elif kind == "rumble":
        samples = _filtered_noise(size, rate, (80, 200))
    else:
        fan = np.sin(2 * np.pi * 125 * np.arange(5 * rate) / rate)
        cycle = np.concatenate((_normalize(fan[: 3 * rate], 0.0002), _normalize(fan, 0.002)))
        samples = np.tile(cycle, 4)
    wire = microphone(samples, rate, block_size=block_size)
    assert (len(wire.audio) // (2 * N), len(wire.commits)) == (0, 0)


def test_rumble_starting_in_a_quiet_room_does_not_count_as_a_new_voice(microphone):
    microphone(np.full(48 * N, 0.0002, np.float32))
    wire = microphone(_filtered_noise(600 * N, 24000, (80, 200), seed=1))
    assert not wire.audio and not wire.commits


@pytest.mark.parametrize("kind, seed", [("pink", 1234), ("band", 1234), ("band", 1), ("hum", 1234)])
def test_stationary_in_band_noise_cannot_keep_streaming(microphone, kind, seed):
    if kind == "hum":
        samples = np.tile(_tone(0.002, 375), 600)
    else:
        samples = _filtered_noise(600 * N, 24000, (200, 800) if kind == "band" else None, seed=seed)
    wire = microphone(samples[: 300 * N])
    boundary = len(wire.audio)
    assert boundary < 300 * N * 2
    assert wire.commits == ([boundary] if boundary else [])
    microphone(samples[300 * N :])
    assert len(wire.audio) == boundary


@lru_cache(maxsize=1)
def _stationary_samples(kind, packets, rate):
    # Reuse the same 38.4 or 76.8 seconds across capture block sizes.
    size = packets * N * rate // 24000
    if kind[0] == "beat":
        _, frequency, depth = kind
        phase = 2 * np.pi * np.arange(size) / rate
        carrier = np.sin(frequency * phase) + depth * np.sin((frequency + 3) * phase)
        return _normalize(carrier, 0.002)
    return _filtered_noise(size, rate, kind)


def _assert_stays_closed(microphone, samples, rate, block_size):
    boundary = 150 * N * rate // 24000
    wire = microphone(samples[:boundary], rate, block_size=block_size)
    sent = len(wire.audio)
    microphone(samples[boundary:], rate, block_size=block_size)
    assert (len(wire.audio) // (2 * N), len(wire.commits)) == (sent // (2 * N), int(sent > 0))
    assert wire.commits == ([sent] if sent else [])
    assert sent < 150 * N * 2


@pytest.mark.parametrize("block_size", [960, 1024, 1920])
@pytest.mark.parametrize("rate", [24000, 48000])
@pytest.mark.parametrize("packets", [600, 1200])
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(("beat", 375, 0.20), id="beat"),
        pytest.param(("beat", 375, 0.30), id="beat-375-30"),
        pytest.param(("beat", 375, 0.50), id="beat-375-50"),
        pytest.param(("beat", 380, 0.30), id="beat-380-30"),
        pytest.param((200, 400), id="200-400"),
        pytest.param((300, 450), id="300-450"),
    ],
)
def test_narrow_stationary_noise_closes_and_stays_closed(
    microphone, kind, packets, rate, block_size
):
    samples = _stationary_samples(kind, packets, rate)
    _assert_stays_closed(microphone, samples, rate, block_size)


@pytest.mark.parametrize(
    "frequency, depth, spacing",
    [(375, 1.0, 3), (380, 0.8, 3), (380, 1.0, 2), (380, 1.0, 4), (380, 1.0, 24000 / (2 * N))],
)
def test_deep_beat_cancellations_do_not_reopen_the_turn(microphone, frequency, depth, spacing):
    phase = 2 * np.pi * np.arange(600 * N) / 24000
    samples = _normalize(
        np.sin(frequency * phase) + depth * np.sin((frequency + spacing) * phase), 0.002
    )
    _assert_stays_closed(microphone, samples, 24000, 1024)


@pytest.mark.parametrize("rms", [0.002, 0.005])
@pytest.mark.parametrize("rate", [24000, 48000])
@pytest.mark.parametrize("seed", [1, 2, 3, 12, 1234])
def test_pink_noise_never_opens_a_turn(microphone, rms, rate, seed):
    noise = _filtered_noise(600 * N * rate // 24000, rate, seed=seed)
    wire = microphone(noise * (rms / 0.002), rate)
    assert (len(wire.audio) // (2 * N), len(wire.commits)) == (0, 0)


def _harmonics(rms, depth):
    phase = 2 * np.pi * np.arange(40 * N) / 24000
    carrier = np.sin(187.5 * phase) + 0.6 * np.sin(375 * phase) + 0.3 * np.sin(562.5 * phase)
    return _normalize(carrier * (1 + depth * np.sin(3.7 * phase)), rms)


def _assert_complete_turn(wire, samples, pre, voiced=40):
    # Reference the known sequence of speech and pauses, independent of detection.
    # Only the gain ramp and soft limiter should alter these low-amplitude samples.
    count = pre + voiced + 11
    assert (len(wire.audio) // (N * 2), len(wire.commits)) == (count, 1)
    assert wire.commits == [count * N * 2]
    gains = [1.5]
    for i, packet in enumerate(samples.reshape(count, N)):
        target = min(12, 0.09 / np.sqrt(np.mean(packet**2))) if pre <= i < pre + voiced else 1.5
        speed = 0.2 if target > gains[-1] else 0.3
        gains.append(gains[-1] + speed * (target - gains[-1]))
    ramp = np.linspace(gains[:-1], gains[1:], N, axis=1, dtype=np.float32).ravel()
    expected = np.rint(np.tanh(samples * ramp / 0.95) * 0.95 * 32768)
    np.testing.assert_allclose(np.frombuffer(bytes(wire.audio), dtype="<i2"), expected, atol=1)


@pytest.mark.parametrize("seed", [1, 2, 3, 6, 12, 20, 1234])
@pytest.mark.parametrize("background", [0.0012, 0.0020, "pink"])
def test_low_register_voice_over_learned_noise_keeps_full_pcm(microphone, background, seed):
    size = 232 * N
    if background == "pink":
        samples = _filtered_noise(size, 24000, seed=seed)
    else:
        samples = np.random.default_rng(seed).normal(scale=background, size=size).astype(np.float32)
    phase = 2 * np.pi * np.arange(40 * N) / 24000
    frequencies = (100, 200, 300, 400, 500, 800, 1200)
    weights = (1, 0.70, 0.55, 0.40, 0.30, 0.22, 0.15)
    voice = sum(w * np.sin(f * phase) for f, w in zip(frequencies, weights, strict=True))
    samples[128 * N : 168 * N] += _normalize(voice * (1 + 0.35 * np.sin(3.7 * phase)), 0.002)
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[122 * N : 179 * N], 6)


@pytest.mark.parametrize("harmonics", [range(1, 13), (1, 2, 3, 4, 5, 8, 12)])
def test_sustained_low_fundamental_with_upper_harmonics_keeps_full_pcm(microphone, harmonics):
    phase = 2 * np.pi * 100 * np.arange(40 * N) / 24000
    voice = sum(np.sin(k * phase) / k for k in harmonics)
    samples = np.concatenate((_normalize(voice, 0.002), np.zeros(64 * N, np.float32)))
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 51 * N], 0)


def test_continuous_variable_voice_survives_multiple_stationarity_windows(microphone):
    phase = 2 * np.pi * np.arange(176 * N) / 24000
    pitch = 205 + 25 * np.sin(0.7 * phase)
    fundamental = np.cumsum(2 * np.pi * pitch / 24000)
    carrier = np.sin(fundamental) + 0.6 * np.sin(2 * fundamental) + 0.3 * np.sin(3 * fundamental)
    voice = _normalize(carrier * (1 + 0.35 * np.sin(3.7 * phase)), 0.002)
    samples = np.concatenate((voice, np.zeros(64 * N, np.float32)))
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 187 * N], 0, voiced=176)


@pytest.mark.parametrize("pitch", [100, 125, 150, 187.5, 200, 220, 250, 300])
@pytest.mark.parametrize("variation", [5, 12])
def test_continuous_harmonic_voice_with_small_pitch_changes(microphone, pitch, variation):
    phase = 2 * np.pi * np.arange(176 * N) / 24000
    fundamental = np.cumsum(2 * np.pi * (pitch + variation * np.sin(1.1 * phase)) / 24000)
    weights = (1, 0.70, 0.55, 0.40, 0.30, 0.22, 0.15)
    carrier = sum(
        w * np.sin(k * fundamental) for k, w in zip((1, 2, 3, 4, 5, 8, 12), weights, strict=True)
    )
    voice = _normalize(carrier * (1 + 0.35 * np.sin(3.7 * phase)), 0.002)
    samples = np.concatenate((voice, np.zeros(64 * N, np.float32)))
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 187 * N], 0, voiced=176)


@pytest.mark.parametrize("rms", [0.002, 0.003, 0.005])
@pytest.mark.parametrize(
    "vibrato, depth, modulation_hz, changing_weights",
    [
        pytest.param(5, 0.20, 3.7, False, id="moderate-am"),
        pytest.param(5, 0.0, 3.7, False, id="vibrato-only"),
        pytest.param(0, 0.20, 3.7, False, id="fixed-pitch"),
        pytest.param(0, 0.20, 0.5, False, id="slow-am"),
        pytest.param(0, 0.20, 3.7, True, id="moving-harmonics"),
    ],
)
def test_moderate_voice_keeps_every_packet(
    microphone, rms, vibrato, depth, modulation_hz, changing_weights
):
    phase = 2 * np.pi * np.arange(176 * N) / 24000
    pitch = 150 + vibrato * np.sin(1.1 * phase)
    fundamental = np.cumsum(2 * np.pi * pitch / 24000)
    weights = (1, 0.70, 0.55, 0.40, 0.30, 0.22, 0.15)
    carrier = np.zeros_like(phase)
    for k, weight in zip((1, 2, 3, 4, 5, 8, 12), weights, strict=True):
        partial = weight * np.sin(k * fundamental)
        if changing_weights and k > 1:
            partial *= 1 + 0.45 * np.sin(0.7 * phase + k)
        carrier += partial
    voice = _normalize(carrier * (1 + depth * np.sin(modulation_hz * phase)), rms)
    samples = np.concatenate((voice, np.zeros(64 * N, np.float32)))
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 187 * N], 0, voiced=176)


@pytest.mark.parametrize("rms", [0.0018, 0.0025, 0.0050])
@pytest.mark.parametrize("harmonic", [False, True])
def test_quiet_voice_from_the_first_sample(microphone, rms, harmonic):
    voice = _harmonics(rms, 0.14) if harmonic else np.tile(_tone(rms), 40)
    samples = np.concatenate((voice, np.zeros(64 * N, np.float32)))
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 51 * N], 0)


def test_quiet_intro_before_loud_voice_is_not_lost(microphone):
    samples = np.concatenate(
        (np.tile(_tone(0.0018), 12), np.tile(_tone(0.012), 28), np.zeros(64 * N, np.float32))
    )
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[: 51 * N], 0)


@pytest.mark.parametrize("kind", ["fan", "gaussian"])
@pytest.mark.parametrize("rms", [0.0018, 0.0020, 0.0050])
def test_syllabic_valleys_preserve_every_packet_over_noise(microphone, rms, kind):
    if kind == "fan":
        samples = np.tile(_tone(0.0012, 125), 168)
    else:
        samples = np.random.default_rng(1234).normal(scale=0.0012, size=168 * N).astype(np.float32)
    samples[64 * N : 104 * N] += _harmonics(rms, 0.5)
    wire = microphone(samples)
    _assert_complete_turn(wire, samples[58 * N : 115 * N], 6)


@pytest.mark.parametrize("rms", [0.0018, 0.0020, 0.0050])
def test_voice_over_learned_fan_opens_one_complete_turn(microphone, rms):
    fan = _tone(0.0012, 125)
    background = np.tile(fan, 64)
    wire = microphone(background)
    assert not wire.audio
    mixed = fan + _tone(rms)
    microphone(mixed)
    assert len(wire.audio) == 7 * N * 2  # Six pre-roll packets and the first syllable.
    microphone(np.tile(mixed, 39))
    assert not wire.commits
    pcm = np.frombuffer(bytes(wire.audio), dtype="<i2").reshape(-1, N) / 32768
    assert len(pcm) == 46 and np.max(np.abs(pcm)) < 0.95
    assert np.std(pcm[15]) > 5 * np.std(mixed)
    microphone(background)
    assert wire.commits == [len(wire.audio)]


def test_modulated_quiet_startup_keeps_the_first_packet(microphone):
    wire = microphone(_tone(0.0018))
    assert len(wire.audio) == N * 2
    microphone(_tone(0.0025))
    assert len(wire.audio) == 2 * N * 2
    assert any(wire.audio[: N * 2])
    microphone(np.zeros(32 * N, np.float32))
    assert wire.commits == [len(wire.audio)]


@pytest.mark.parametrize("tail", [64, 192, 256, 352])
def test_short_fan_tail_before_pause_cannot_open_a_turn(microphone, tail):
    fan = np.tile(_tone(0.005, 125), 3)
    wire = microphone(fan[: 2 * N + tail])
    microphone(np.zeros(N, np.float32), pause=True)
    assert not wire.audio and not wire.commits


def test_short_tail_of_ongoing_quiet_speech_is_kept_before_pause(microphone):
    tone = _tone(0.002)
    samples = np.concatenate((tone, tone, tone[:192]))
    wire = microphone(samples)
    microphone(np.zeros(N, np.float32), pause=True)
    assert wire.commits == [3 * N * 2]
    pcm = np.frombuffer(bytes(wire.audio), dtype="<i2")
    assert np.any(pcm[2 * N :]) and not pcm[len(samples) :].any()


def test_pause_padding_does_not_turn_a_flat_microphone_start_into_modulation(microphone):
    size = int(2.53 * N)
    wire = microphone(np.full(size, 0.002, np.float32))
    assert not wire.audio
    loud = np.full(size, 0.15, np.float32)
    microphone(loud, pause=True)
    assert not wire.commits
    microphone(np.zeros(N, np.float32), pause=True)
    assert wire.commits == [3 * N * 2]
    pcm = np.frombuffer(bytes(wire.audio), dtype="<i2")
    assert np.all(pcm[:size] > 0) and not pcm[size:].any()


def test_microphone_rate_change_recalibrates_without_carrying_the_previous_floor(microphone):
    wire = microphone(np.zeros(12 * N, np.float32))
    fan = _tone(0.002, 125, 48000)
    microphone(np.tile(fan, 64), 48000)
    assert not wire.audio and not wire.commits
    microphone(fan + _tone(0.005, rate=48000), 48000)
    assert len(wire.audio) == 7 * N * 2


def test_fan_switched_on_mid_recording_eventually_stops_transmission(microphone):
    wire = microphone(np.tile(_tone(0.15), 16))
    assert wire.audio
    fan = np.tile(_tone(0.002, 125), 128)
    microphone(fan)
    boundary = len(wire.audio)
    assert wire.commits == [boundary]
    microphone(fan)
    assert len(wire.audio) == boundary and wire.commits == [boundary]


@pytest.mark.parametrize("background, voice", [(0, 0.002), (0.0004, 0.002), (0.0012, 0.0035)])
def test_notebook_voice_opens_one_turn_between_stationary_noise(
    start, monkeypatch, background, voice
):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    feed, sockets, _ = start()

    def submit_background():
        nonlocal now
        feed.submit_block(MIC, np.full(48 * N, background, dtype=np.float32), 24000, 1)
        # A new capture timestamp proves the worker drained all preceding packets.
        now += 0.064
        feed.submit_block(MIC, np.full(N, background, dtype=np.float32), 24000, 1)
        wait_until(lambda: feed._channels[MIC].last_block_at == now)

    submit_background()
    wire = sockets[0]
    assert not wire.audio and not wire.commits
    feed.submit_block(MIC, _tone(voice), 24000, 1)
    wait_until(lambda: len(wire.audio) >= 7 * N * 2)
    feed.submit_block(MIC, np.tile(_tone(voice), 11), 24000, 1)
    submit_background()
    # Six pre-roll packets, twelve voiced, then only the normal pause.
    assert wire.commits == [len(wire.audio)] == [(6 + 12 + feed.pause_blocks) * N * 2]


def test_bad_blocks_do_not_consume_channels_and_stereo_rate_can_change(start):
    feed, sockets, _ = start()
    pcm = np.full(N, 1000, dtype=np.int16)
    for label, data, rate, channels in [
        ("", pcm, 24000, 1),
        ("low", pcm, 7999, 1),
        ("high", pcm, 384001, 1),
        ("none", pcm, 24000, 0),
        ("empty", pcm[:0], 24000, 1),
        ("nan", np.full(N, np.nan), 24000, 1),
    ]:
        feed.submit_block(label, data, rate, channels)
    send(feed, SYS, 2)
    wait_until(lambda: sockets and sockets[0].audio)
    wire = sockets[0]
    stereo = np.tile(np.array([1000, 5000], dtype=np.int16), (N * 2, 1))
    for _ in range(4):
        feed.submit_block(SYS, stereo, 48000, 2)
    wait_until(lambda: len(wire.audio) >= 6 * N * 2)
    np.testing.assert_allclose(np.frombuffer(bytes(wire.audio), dtype="<i2")[-N:], 3000, atol=1)
    send(feed, MIC, 4)
    send(feed, "excess", 4)
    wait_until(lambda: len(sockets) >= 2 and sockets[1].audio)
    assert len(sockets) == 2
    assert sockets[1].config["noise_reduction"] == {"type": "far_field"}


def test_blocked_connection_bounds_audio_backlog_and_preserves_newest(start):
    wire = Wire()
    entered, release = threading.Event(), threading.Event()

    def connect(uri, **kwargs):
        entered.set()
        assert release.wait(3)
        return wire.connect(uri, **kwargs)

    feed, _, _ = start(connect_fn=connect)
    send(feed, SYS)
    assert entered.wait(2)
    try:
        started = time.monotonic()
        send(feed, SYS, 180, 3000)
        send(feed, SYS, 1, 4000)
        assert time.monotonic() - started < 1
    finally:
        release.set()
    wait_until(lambda: wire.audio and int.from_bytes(wire.audio[-2:], "little") >= 3999)
    assert len(wire.audio) <= 129 * N * 2


def test_capture_pause_survives_blocked_connect_and_pads_only_first_tail(start):
    wire = Wire()
    entered, release = threading.Event(), threading.Event()

    def connect(uri, **kwargs):
        entered.set()
        assert release.wait(5)
        return wire.connect(uri, **kwargs)

    feed, _, _ = start(connect_fn=connect)
    try:
        send(feed, SYS, 12, 2000)
        feed.submit_block(SYS, np.full(N // 2, 2000, dtype=np.int16), 24000, 1)
        assert entered.wait(2)
        time.sleep(1.05)
        send(feed, SYS, 12, 4000)
    finally:
        release.set()
    wait_until(lambda: len(wire.commits) >= 2)
    assert wire.commits == [13 * N * 2, 25 * N * 2]
    pcm = np.frombuffer(bytes(wire.audio), dtype="<i2")
    split = 12 * N + N // 2
    np.testing.assert_array_equal(pcm[:split], 2000)
    np.testing.assert_array_equal(pcm[split : 13 * N], 0)
    np.testing.assert_array_equal(pcm[13 * N :], 4000)


def test_word_deltas_precede_pause_and_final_text_preserves_wake_word(start):
    feed, sockets, calls = start(glossary="<Nácar>" + " Faro" * 200)
    send(feed, count=12)
    wait_until(lambda: sockets and sockets[0].audio)
    wire = sockets[0]
    url, opts = wire.calls[0]
    assert url == "wss://api.openai.com/v1/realtime?intent=transcription"
    assert opts["additional_headers"]["Authorization"] == "Bearer synthetic"
    assert opts["logger"].disabled
    assert wire.config["format"] == {"type": "audio/pcm", "rate": 24000}
    # A notebook's integrated microphone can be well away from the speaker.
    assert wire.config["noise_reduction"] == {"type": "far_field"}
    assert wire.config["turn_detection"] is None
    transcription = wire.config["transcription"]
    assert transcription["model"] == "gpt-live-transcribe"
    assert transcription["language"] == "es"
    prompt = transcription["prompt"]
    assert "Transcripción literal en español rioplatense." in prompt
    assert "Nácar" in prompt and "<" not in prompt and ">" not in prompt
    assert len(prompt) < 700
    wire.transcript("a", "Javier,", final=False)
    wire.transcript("a", "", final=False)
    wire.transcript("a", " escuchame", final=False)
    wait_until(lambda: len(calls) >= 2)
    assert calls == [("Javier,", False), ("Javier, escuchame", False)]
    assert not wire.commits
    send(feed, count=15, value=0)
    wait_until(lambda: wire.commits)
    wire.acknowledge("a")
    wire.transcript("a", "Javier, escuchame.")
    wait_until(lambda: calls[-1][1])
    result = feed.complete()
    assert calls[-1] == ("Javier, escuchame.", True)
    assert result.raw_text == result.final_text == "Javier, escuchame."
    assert result.chunks == result.segments == feed.chunk_metadata() == []


def test_two_channels_lazy_open_preroll_unity_gain_and_independent_partials(start):
    feed, sockets, calls = start(expected_source_count=2)
    send(feed, SYS, 24, 0)
    send(feed, MIC, 12)
    wait_until(lambda: sockets and sockets[0].audio)
    assert len(sockets) == 1
    mic = sockets[0]
    assert mic.config["noise_reduction"] == {"type": "far_field"}
    assert max(np.frombuffer(bytes(mic.audio), dtype="<i2")) > 2000
    send(feed, SYS, 5)
    wait_until(lambda: len(sockets) == 2 and len(sockets[1].audio) >= 9 * N * 2)
    system = sockets[1]
    assert "noise_reduction" not in system.config
    assert system.config["turn_detection"] is None
    pcm = np.frombuffer(bytes(system.audio), dtype="<i2")
    assert not pcm[: 5 * N].any()
    np.testing.assert_allclose(pcm[-N:], 2000, atol=1)
    mic.transcript("same", "Hola", final=False)
    wait_until(lambda: calls)
    system.transcript("same", "Chau", final=False)
    wait_until(lambda: "Chau" in calls[-1][0])
    assert "Hola" in calls[-1][0]
    mic.transcript("same", "Hola.")
    wait_until(lambda: calls[-2:] == [("Hola.", True), ("Hola.\nChau", False)])
    system.transcript("same", "Chau.")
    wait_until(lambda: calls[-1] == ("Hola.\nChau.", True))


@pytest.mark.parametrize("voiced,quiet", [(20, 0), (12, 3)])
def test_hard_cap_and_soft_cap_with_brief_pause(start, voiced, quiet):
    feed, sockets, calls = start(soft_turn_seconds=0.64, hard_turn_seconds=1.28)
    send(feed, count=voiced)
    send(feed, count=quiet, value=0)
    wait_until(lambda: sockets and sockets[0].commits)
    assert sockets[0].commits == [(voiced + quiet) * N * 2]


def test_failed_turn_and_empty_commit_do_not_end_session(start):
    feed, sockets, calls = start()
    send(feed, count=12)
    send(feed, count=15, value=0)
    wait_until(lambda: sockets and sockets[0].commits)
    wire = sockets[0]
    wire.receive("error", error={"code": "input_audio_buffer_commit_empty"})
    wire.transcript("bad", "fallido", final=False)
    wire.receive(
        "conversation.item.input_audio_transcription.failed",
        item_id="bad",
        error={"code": "transcription_error"},
    )
    send(feed, count=12)
    send(feed, count=15, value=0)
    wait_until(lambda: len(wire.commits) == 2)
    wire.transcript("next", "Hola", final=False)
    wire.transcript("next", "Hola.")
    wait_until(lambda: calls and calls[-1][1])
    assert calls[-2:] == [("Hola", False), ("Hola.", True)]
    assert ("", False) in calls
    assert all(text for text, final in calls if final)
    assert not wire.closed.is_set() and len(sockets) == 1


@pytest.mark.parametrize("first", ["completed", "failed", "disconnect"])
def test_finals_follow_commit_order_even_if_second_arrives_first(start, first):
    feed, sockets, calls = start(soft_turn_seconds=0.64, hard_turn_seconds=1.28)
    send(feed, count=40)
    wait_until(lambda: sockets and len(sockets[0].commits) == 2)
    wire = sockets[0]
    wire.acknowledge("A")
    wire.acknowledge("B")
    wire.transcript("B", "segundo")
    # Another delta is a receiver barrier proving B was already processed.
    wire.transcript("A", "parcial", final=False)
    wait_until(lambda: calls and "parcial" in calls[-1][0])
    assert not any(final for _, final in calls)
    if first == "completed":
        wire.transcript("A", "primero")
        expected = ["primero", "primero\nsegundo"]
    else:
        if first == "failed":
            wire.receive("conversation.item.input_audio_transcription.failed", item_id="A")
        else:
            wire.messages.put("disconnect")
            assert wire.closed.wait(1)
        expected = ["segundo"]
    wait_until(lambda: (expected[-1], True) in calls)
    assert feed.complete().raw_text == expected[-1]
    assert [text for text, final in calls if final] == expected


@pytest.mark.parametrize("action", ["failed", "empty", "disconnect"])
@pytest.mark.parametrize("other_channel", [False, True])
def test_clear_ghost_partial_preserves_other_channel(start, action, other_channel):
    feed, sockets, calls = start(expected_source_count=2)
    send(feed)
    wait_until(lambda: sockets and sockets[0].audio)
    wire = sockets[0]
    expected = ""
    if other_channel:
        send(feed, SYS)
        wait_until(lambda: len(sockets) == 2 and sockets[1].audio)
        expected = "queda"
        sockets[1].transcript("same", expected, final=False)
        wait_until(lambda: calls)
    wire.transcript("same", "fantasma", final=False)
    wait_until(lambda: calls and "fantasma" in calls[-1][0])
    if action == "failed":
        wire.receive("conversation.item.input_audio_transcription.failed", item_id="same")
    elif action == "empty":
        wire.transcript("same", "   ")
    else:
        wire.messages.put("disconnect")
    wait_until(lambda: calls[-1] == (expected, False), timeout=0.8)
    assert not any(final for _, final in calls)


def test_rotation_during_continuous_audio_keeps_queued_blocks(start, monkeypatch):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    # Cross the session limit without introducing a gap in captured speech.
    monkeypatch.setattr(live_feed, "_ROTATE_SECONDS", 0.05)
    feed, sockets, calls = start(soft_turn_seconds=0.64, hard_turn_seconds=1.28)
    send(feed, count=10)
    wait_until(lambda: sockets and len(sockets[0].audio) == 10 * N * 2)
    now = 0.064
    send(feed, count=30)
    wait_until(lambda: sockets[0].commits)
    sockets[0].acknowledge("a")
    sockets[0].transcript("a", "Primero.")
    wait_until(lambda: len(sockets) == 2 and sockets[1].commits, timeout=2)
    assert sockets[0].closed.is_set()
    assert [s.commits for s in sockets] == [[20 * N * 2], [20 * N * 2]]
    sockets[1].acknowledge("a")
    sockets[1].transcript("a", "Segundo.")
    wait_until(lambda: calls[-1] == ("Primero.\nSegundo.", True))


def test_no_input_commits_each_turn_before_capture_resumes(start, monkeypatch):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    feed, sockets, _ = start(pause_ms=650)
    for turn in (1, 2):
        send(feed, count=12)
        wait_until(lambda: sockets and len(sockets[0].audio) == turn * 12 * N * 2)
        now += 0.95
        wait_until(lambda: len(sockets[0].commits) == turn, timeout=1)
    assert sockets[0].commits == [12 * N * 2, 24 * N * 2]


@pytest.mark.parametrize("full_packets", [0, 12])
def test_inactivity_flushes_partial_packet_before_next_turn(start, full_packets):
    feed, sockets, _ = start(pause_ms=150)
    samples = np.full(full_packets * N + N // 2, 2000, dtype=np.int16)
    feed.submit_block(SYS, samples, 24000, 1)
    wait_until(lambda: sockets and sockets[0].commits, timeout=1)
    wire = sockets[0]
    boundary = wire.commits[0]
    send(feed, SYS, 12, -2000)
    wait_until(lambda: len(wire.commits) == 2)
    first = np.frombuffer(bytes(wire.audio[:boundary]), dtype="<i2")
    second = np.frombuffer(bytes(wire.audio[boundary:]), dtype="<i2")
    assert len(first) >= 2400
    np.testing.assert_array_equal(first[: samples.size], samples)
    assert not first[samples.size :].any()
    np.testing.assert_array_equal(second, np.full(12 * N, -2000, dtype=np.int16))


def test_lazy_open_requires_transmittable_system_audio(start):
    feed, sockets, _ = start(expected_source_count=2)
    for _ in range(36):
        feed.submit_block(SYS, np.full(N, 0.00269, dtype=np.float32), 24000, 1)
    time.sleep(0.15)
    assert not sockets
    feed.submit_block(SYS, np.full(N, 0.0035, dtype=np.float32), 24000, 1)
    wait_until(lambda: sockets and len(sockets[0].audio) == 7 * N * 2)
    assert int.from_bytes(sockets[0].audio[-2:], "little") == 115


def test_rotation_during_idle_keeps_confirmed_text(start, monkeypatch):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    feed, sockets, calls = start()
    send(feed, count=10)
    send(feed, count=15, value=0)
    wait_until(lambda: sockets and sockets[0].commits)
    sockets[0].transcript("a", "Primero.")
    wait_until(lambda: calls and calls[-1][1])
    now = 46 * 60
    send(feed, value=0)
    wait_until(lambda: len(sockets) == 2)
    assert sockets[0].closed.is_set()
    send(feed, count=8)
    wait_until(lambda: sockets[1].audio)
    sockets[1].transcript("a", "Segundo.")
    wait_until(lambda: calls[-1] == ("Primero.\nSegundo.", True))


def test_rotation_drains_pending_confirmation(start, monkeypatch):
    now = 0.0
    monkeypatch.setattr(live_feed, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(live_feed, "_ROTATE_SECONDS", 0.05)
    feed, sockets, calls = start()
    send(feed, count=10)
    wait_until(lambda: sockets and sockets[0].audio)
    now = 0.064
    send(feed, count=15, value=0)
    wait_until(lambda: sockets[0].commits)
    assert not sockets[0].closed.wait(0.15)
    sockets[0].transcript("last", "Final.")
    wait_until(lambda: len(sockets) == 2)
    assert calls == [("Final.", True)]


def test_callback_can_request_full_abort(start):
    feed, sockets, _ = start()
    returned = threading.Event()

    def abort(text, final):
        feed.abort()
        returned.set()

    feed.on_text = abort
    send(feed)
    wait_until(lambda: sockets and sockets[0].audio)
    sockets[0].transcript("a", "Listo.")
    assert returned.wait(2)
    feed.wait_closed()


def test_reconnect_after_receive_failure_clears_stale_partial(start):
    feed, sockets, calls = start()
    send(feed, count=10)
    wait_until(lambda: sockets and sockets[0].audio)
    sockets[0].transcript("a", "viejo", final=False)
    wait_until(lambda: calls)
    sockets[0].messages.put("disconnect")
    assert sockets[0].closed.wait(2)

    def recovered():
        send(feed)
        time.sleep(0.03)
        return len(sockets) == 2 and sockets[1].audio

    wait_until(recovered)
    sockets[1].transcript("b", "nuevo", final=False)
    sockets[1].transcript("b", "nuevo.")
    wait_until(lambda: calls[-1][1])
    assert calls[-2:] == [("nuevo", False), ("nuevo.", True)]


@pytest.mark.parametrize("status", [401, 403])
def test_fatal_authentication_failure_does_not_retry(start, status):
    attempts = []

    def reject(*args, **kwargs):
        attempts.append(status)
        raise InvalidStatus(Response(status, "Unauthorized", Headers(), b""))

    feed, _, _ = start(connect_fn=reject)
    send(feed)
    wait_until(lambda: attempts)
    for _ in range(8):
        send(feed)
        time.sleep(0.1)
    assert attempts == [status]


@pytest.mark.parametrize("invalidate", [True, False])
def test_shutdown_unblocks_receivers_and_joins_both_channels(start, invalidate):
    baseline = set(threading.enumerate())
    feed, sockets, _ = start(expected_source_count=2)
    send(feed, MIC, 5)
    send(feed, SYS, 5)
    wait_until(lambda: len(sockets) == 2 and all(s.audio for s in sockets))
    workers = set(threading.enumerate()) - baseline
    assert workers
    started = time.monotonic()
    if invalidate:
        feed.invalidate(RuntimeError("synthetic failure"))
    else:
        feed.request_abort()
    assert all(s.closed.wait(1) for s in sockets)
    feed.abort()
    feed.cleanup()
    feed.wait_closed()
    assert not any(thread.is_alive() for thread in workers)
    assert time.monotonic() - started < 2
    send(feed)
    assert len(sockets) == 2
