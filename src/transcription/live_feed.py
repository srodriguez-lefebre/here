"""Disposable per-source dictation. The parallel diarized archive owns the recording."""

from __future__ import annotations

import base64
import json
import logging
import math
import queue
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import suppress
from itertools import chain, islice
from typing import Any

import numpy as np
from here import logging_setup
from here.config import paths
from here.config.settings import require_provider_key
from here.output.metadata import ChunkMetadata
from here.transcription.client import TranscriptionResult
from websockets.sync.client import connect

_RATE = 24000
_PACKET = 1536
_ROTATE_SECONDS = 45 * 60
_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
_TRANSCRIPT = "conversation.item.input_audio_transcription."
_BACKOFF = (0.5, 1.0, 2.0, 5.0)
_Block = tuple[np.ndarray, int, int, float]


class StreamingResampler:
    """Causal FIR followed by a rational sample clock, independent of block boundaries."""

    def __init__(self, src_rate: int, dst_rate: int = _RATE):
        if min(src_rate, dst_rate) <= 0:
            raise ValueError("Invalid sample rate")
        self.src, self.dst = src_rate, dst_rate
        self._phase = 0
        self._buf = np.empty(0, np.float32)
        self._fir_tail = np.zeros(30, np.float32)
        if src_rate > dst_rate:
            cutoff = min(0.45, 0.45 * dst_rate / src_rate)
            taps = np.hamming(31) * np.sinc(2 * cutoff * np.arange(-15, 16))
            self._fir = (taps / taps.sum()).astype(np.float32)

    def process(self, mono: np.ndarray) -> np.ndarray:
        x = np.asarray(mono, dtype=np.float32)
        if self.src == self.dst or not x.size:
            return x
        if self.src > self.dst:
            padded = np.concatenate((self._fir_tail, x))
            self._fir_tail = padded[-30:].copy()
            x = np.convolve(padded, self._fir, mode="valid")
        if self.src == 2 * self.dst:
            first = self._phase
            self._phase = (first + len(x)) % 2
            return x[first::2]
        # Keep the last sample until the next interpolation endpoint exists.
        x = np.concatenate((self._buf, x))
        self._buf = x[-1:].copy()
        end = (len(x) - 1) * self.dst
        ticks = np.arange(self._phase, end, self.src, dtype=np.int64)
        self._phase += len(ticks) * self.src - end
        i, remainder = np.divmod(ticks, self.dst)
        return np.asarray(x[i] + (x[i + 1] - x[i]) * (remainder / self.dst), dtype=np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def _analysis_window(size: int) -> np.ndarray:
    # One-sided power per bin. Keep the same FFT grid for a short tail at pause.
    window = np.hanning(size)
    return window * math.sqrt(2 / (_PACKET * float(window @ window)))


_HANN = _analysis_window(_PACKET)
_VOICE = slice(11, 257)  # 171.875 to 4000 Hz at 24 kHz, 15.625 Hz per bin.
_VOICE_BINS = np.arange(_VOICE.start, _VOICE.stop)


def _diffuse(residual: np.ndarray) -> bool:
    """Check flatness of both white and 1/f noise after background subtraction."""
    if not residual.any():
        return False
    # Bins below the learned floor have zero residual. Measure the shape of
    # the remaining spectrum without letting a single zero collapse the mean.
    active = residual > 0
    values = residual[active]
    emphasized = values * _VOICE_BINS[active]
    # A low-frequency peak in pink noise disappears with pre-emphasis.
    if values.max() >= 0.14 * values.sum() and emphasized.max() >= 0.05 * emphasized.sum():
        return False
    for spectrum in (values, emphasized):
        if np.exp(np.mean(np.log(spectrum))) > 0.30 * spectrum.mean():
            return True
    return False


_TEMPORAL_HANN = np.hanning(72)  # 4.608 seconds of contiguous packets.


def _symmetric_modulation(frames: np.ndarray, peak: int) -> bool:
    # Preserve phase: two fixed tones produce only one sideband, whereas
    # amplitude modulation produces a pair at opposite frequency offsets.
    # Oversample the temporal FFT to locate a carrier between bins.
    resolution = 4
    peaks = np.abs(np.fft.fft(frames[:, peak] * _TEMPORAL_HANN, n=resolution * len(frames)))
    center = int(peaks.argmax())
    amplitude = peaks[center]
    # Exclude the Hann main lobe on both sides, including across the FFT wrap.
    peaks[(center + np.arange(-2 * resolution, 2 * resolution + 1)) % peaks.size] = 0
    side = int(peaks.argmax())
    mirror = (2 * center - side + np.arange(-1, 2)) % peaks.size
    # Near the Hann main lobe, leakage can weaken one side. Require balance
    # and compare their geometric mean to the carrier.
    opposite = peaks[mirror].max()
    if opposite <= 0.5 * peaks[side] or opposite * peaks[side] <= (0.075 * amplitude) ** 2:
        return False
    if side in mirror:
        # At the packet Nyquist frequency both sides alias to one peak.
        # Real gain alternation preserves the carrier's acoustic bin profile,
        # while a second tone shifts its center of power by half a bin.
        local = frames[:, peak - 2 : peak + 3] * _TEMPORAL_HANN[:, None]
        spectra = np.fft.fft(local, n=peaks.size, axis=0)[[center, side]]
        power = np.abs(spectra) ** 2
        centers = (power @ np.arange(power.shape[1])) / power.sum(axis=1)
        return bool(abs(centers[0] - centers[1]) < 0.25)
    return True


def _stable_profiles(power: np.ndarray, similarity: float) -> bool:
    magnitudes = np.sqrt(power)
    norms = np.linalg.norm(magnitudes, axis=1, keepdims=True)
    if not norms.all():
        return False
    magnitudes /= norms
    return bool(np.min(magnitudes @ magnitudes.T) >= similarity)


def _stationary_spectrum(frames: np.ndarray, power: np.ndarray) -> bool:
    speech = power[:, _VOICE]
    profile = speech.mean(axis=0)
    peak = int(profile.argmax())
    fine = speech.reshape(-1, 4, speech.shape[1]).mean(axis=1)
    # Follow the motion of individual harmonics over 256 ms. A discrete
    # carrier stays in the same bins even when a beat changes its amplitude.
    if profile[peak] > 0.16 * profile.sum():
        return _stable_profiles(fine, 0.90) and not _symmetric_modulation(
            frames, _VOICE.start + peak
        )

    # Diffuse noise fluctuates between adjacent bins. Allow that jitter but
    # reject large pitch sweeps, then compare 512 ms blocks in 125 Hz bands.
    if not _stable_profiles(fine, 0.70):
        return False
    blocks = speech.reshape(-1, 8, speech.shape[1]).mean(axis=1)
    levels = np.sqrt(blocks.sum(axis=1))
    if levels.std() > 0.13 * levels.mean():
        return False
    envelope = np.sqrt(speech.sum(axis=1))
    modulation = np.abs(np.fft.rfft(envelope - envelope.mean()))
    if modulation.max() > 0.12 * envelope.sum():
        return False
    bands = np.add.reduceat(blocks, np.arange(0, blocks.shape[1], 8), axis=1)
    return _stable_profiles(bands, 0.94)


class GentleGain:
    _LOUD = 0.008

    def __init__(self, target_rms: float = 0.09, max_gain: float = 12.0, floor: float = 0.0012):
        self.target, self.limit, self.floor = target_rms, max_gain, floor
        self.gain = 1.5
        self._noise: np.ndarray | None = None
        self._recent: deque[np.ndarray] = deque(maxlen=len(_TEMPORAL_HANN))
        self._gap = 0
        self.voiced = False

    def _stationary(self, spectrum: np.ndarray) -> bool:
        self._recent.append(spectrum[:257].copy())
        if len(self._recent) < len(_TEMPORAL_HANN):
            return False
        frames = np.stack(self._recent)
        power = np.abs(frames) ** 2
        if not _stationary_spectrum(frames, power):
            return False
        self._noise = power.mean(axis=0)
        return True

    def _continues_voice(self, residual: np.ndarray) -> bool:
        """Look for the same harmonics across a weak syllable in broadband noise."""
        if not self.voiced or not self._recent or self._noise is None:
            return False
        recent = np.mean(np.abs(list(islice(reversed(self._recent), 4))) ** 2, axis=0)
        previous = np.maximum(0.0, recent[_VOICE] - self._noise[_VOICE])
        return bool(residual @ previous > 0.5 * np.linalg.norm(residual) * np.linalg.norm(previous))

    def _speech_candidate(self, power: np.ndarray) -> bool:
        speech = power[_VOICE]
        energy = float(speech.sum())
        low = power[1:11]
        formants = power[15:257].sum()
        # A low fundamental can carry most of a vowel's power below 160 Hz.
        low_voice = low.sum() > 0.25 * energy and formants > 0.15 * energy
        floor = self.floor * (0.85 if low_voice else 1.0)
        if self.voiced:
            floor = 0.45 * self.floor
        if energy < floor**2:
            return False
        # Rumble can cross the lower band edge. A new, distinct fundamental
        # above an already learned low hum can still be audible without formants.
        if low.sum() > 0.01 * energy and formants < 0.01 * energy:
            if self._noise is None:
                return False
            bass_change = np.abs(low - self._noise[1:11]).sum()
            if bass_change + self._noise[_VOICE].sum() > 0.05 * energy:
                return False
        noise = self._noise[_VOICE] if self._noise is not None else None
        if power[257:].sum() > 0.1 * energy:
            residual = speech if noise is None else np.maximum(0.0, speech - noise)
            if noise is not None and self._continues_voice(residual):
                return bool(np.maximum(0.0, residual - noise).sum() >= floor**2)
            if _diffuse(residual):
                return False
        if noise is None:
            return True
        # Demand a clear onset, then follow weaker syllables through valleys.
        if self.voiced:
            excess = np.maximum(0.0, speech - 3.0 * noise).sum()
            return bool(excess >= max(floor**2, 0.40**2 * noise.sum()))
        # Narrow-band noise redistributes power between its dominant bins.
        # Pool their onset evidence, keeping new frequencies independent.
        delta = speech - 4.0 * noise
        dominant = noise > 4 * noise.mean()
        excess = max(0.0, delta[dominant].sum()) + np.maximum(0.0, delta[~dominant]).sum()
        return bool(excess >= max(floor**2, 0.65**2 * noise.sum()))

    def _detect_voice(self, mono: np.ndarray, level: float) -> bool:
        mean = float(mono.mean())
        ac = mono - mean
        if abs(mean) >= self._LOUD and np.max(np.abs(ac)) < 1e-6:
            self._recent.clear()
            return True
        if not level or mono.size < 3:
            self._recent.clear()
            if self._noise is not None:
                self._noise *= 0.5
            return False
        window = _HANN if mono.size == _PACKET else _analysis_window(mono.size)
        spectrum = np.fft.rfft(ac * window, n=_PACKET)
        power = np.abs(spectrum) ** 2
        if mono.size < _PACKET and not self.voiced:
            # A short tail spreads bass into neighbouring bins. Zero-padding
            # cannot restore resolution: require two observed cycles and a
            # peak in the voice band to open a new quiet turn at a pause.
            peak = int(np.argmax(power))
            if not 11 <= peak <= 256 or peak * mono.size < 2 * _PACKET:
                return False
        if self._speech_candidate(power):
            self._gap = 0
            if not self._stationary(spectrum):
                return True
        elif self._recent and self._gap < 4:
            # A beat null can span a whole 256 ms block. Preserve its phase
            # timeline without treating the dip as voice or a new noise floor.
            self._gap += 1
            self._recent.append(spectrum[:257].copy())
            return False
        self._recent.clear()
        ambient = power[:257]
        if self._noise is None:
            self._noise = ambient.copy()
        else:
            # Average through beat nulls. Reserve fast decay for actual silence.
            self._noise += 0.10 * (ambient - self._noise)
        return False

    def process(self, mono: np.ndarray) -> np.ndarray:
        if not mono.size or not np.isfinite(mono).all():
            self.voiced = False
            return np.zeros(mono.size, dtype=np.float32)
        level = _rms(mono)
        self.voiced = self._detect_voice(mono, level)
        # Even an unvoiced impulse at a Hann window endpoint needs headroom.
        headroom = min(0.5 / level, 1.5 / float(np.max(np.abs(mono)))) if level else math.inf
        previous = min(self.gain, headroom)
        target = min(self.limit, self.target / level) if self.voiced else 1.5
        desired = min(target, headroom)
        speed = 0.30 if desired < previous else 0.20
        self.gain = previous + speed * (desired - previous)
        ramp = np.linspace(previous, self.gain, len(mono), dtype=np.float32)
        return np.tanh(mono * ramp / 0.95) * 0.95


class _Fatal(Exception):
    pass


def _receive(ws: Any, timeout: float) -> dict:
    event = json.loads(ws.recv(timeout=timeout))
    if not isinstance(event, dict):
        raise ValueError
    if event["type"] == "error":
        code = event["error"].get("code")
        if code in {
            "invalid_api_key",
            "invalid_model",
            "model_not_found",
            "invalid_request_error",
            "permission_denied",
        }:
            raise _Fatal
        if code != "input_audio_buffer_commit_empty":
            raise ConnectionError
    return event


class _Channel:
    def __init__(self, feed: LiveDictationFeed, label: str):
        self.feed, self.label = feed, label
        self.mic = label == "microphone"
        self.lazy = label == "system audio" and feed.expected > 1
        self.blocks: queue.Queue[_Block | None] = queue.Queue(128)
        self.worker = threading.Thread(target=self.run, name="here-dictation", daemon=True)
        self.receiver: threading.Thread | None = None
        self.gain = GentleGain() if self.mic else None
        self.threshold = 0.003
        self.last_block_at: float | None = None
        self._drain = threading.Condition()
        self._pending = 0
        self._socket_lock = threading.Lock()
        self._socket: Any = None
        self.disabled = False

    def put(self, block: _Block | None) -> None:
        if self.disabled:
            return
        try:
            self.blocks.put_nowait(block)
        except queue.Full:
            with suppress(queue.Empty):
                self.blocks.get_nowait()
            self.blocks.put_nowait(block)

    def close(self) -> None:
        with self._socket_lock:
            ws, self._socket = self._socket, None
        if ws is not None:
            with suppress(Exception):
                ws.socket.shutdown(socket.SHUT_RDWR)
            with suppress(Exception):
                ws.close()

    def packets(self) -> Iterator[np.ndarray | None]:
        geometry = None
        pending = np.empty(0, np.float32)
        while not self.feed._stop.is_set():
            try:
                block = self.blocks.get(timeout=0.05)
            except queue.Empty:
                block = None
            if self.feed._stop.is_set():
                return
            # A slow connection can leave both sides of a pause in the queue.
            at = block[3] if block is not None else time.monotonic()
            mic_changed = self.mic and block is not None and geometry != block[1:3]
            if self.last_block_at is not None and (
                mic_changed or at - self.last_block_at >= self.feed.pause_seconds
            ):
                geometry = None
                self.last_block_at = None
                if pending.size:
                    # Padding before microphone calibration looks like a drop in
                    # level, even when the captured signal was perfectly flat.
                    yield pending if self.mic else np.pad(pending, (0, _PACKET - pending.size))
                    pending = np.empty(0, np.float32)
                # Finish the old turn before resampling the next captured block.
                yield None
                if self.mic:
                    self.gain = GentleGain()
            elif block is None:
                yield None
            if block is None:
                continue
            mono, rate, channels, self.last_block_at = block
            if geometry != (rate, channels):
                converter = StreamingResampler(rate)
                geometry = rate, channels
            pending = np.concatenate((pending, converter.process(mono)))
            while pending.size >= _PACKET and not self.feed._stop.is_set():
                packet, pending = pending[:_PACKET], pending[_PACKET:]
                yield packet

    def open(self) -> Any:
        if paths.is_development():
            logging_setup.halo_log("realtime_connecting", mode="realtime")
        logger = logging.Logger("here.dictation")
        logger.disabled = True
        ws = self.feed.connect(
            _URL,
            additional_headers={"Authorization": f"Bearer {self.feed.key}"},
            compression=None,
            open_timeout=5,
            close_timeout=0.5,
            max_size=1024 * 1024,
            max_queue=16,
            logger=logger,
        )
        with self._socket_lock:
            self._socket = ws
        if self.feed._stop.is_set():
            raise InterruptedError
        if _receive(ws, 5)["type"] != "session.created":
            raise ValueError
        settings: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": _RATE},
            "transcription": self.feed.transcription,
            "turn_detection": None,
        }
        if self.mic:
            settings["noise_reduction"] = {"type": "far_field"}
        ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "transcription", "audio": {"input": settings}},
                }
            )
        )
        event = _receive(ws, 5)
        if event["type"] != "session.updated" or event["session"]["type"] != "transcription":
            raise ValueError
        accepted = event["session"]["audio"]["input"]
        if (
            accepted["format"] != settings["format"]
            or accepted["transcription"]["model"] != self.feed.transcription["model"]
            or accepted["turn_detection"] is not None
        ):
            raise _Fatal
        if paths.is_development():
            logging_setup.halo_log("realtime_ready", mode="realtime")
        return ws

    def listen(self, ws: Any, ended: threading.Event, failures: list[Exception]) -> None:
        # All item state belongs to this receiver and dies with its socket.
        committed_order: deque[str] = deque()
        buffered_finals: dict[str, str] = {}
        finished: set[str] = set()

        def drain(*, closing: bool = False) -> None:
            while committed_order and (closing or committed_order[0] in buffered_finals):
                item = committed_order.popleft()
                text = buffered_finals.pop(item, "")
                if text:
                    self.feed.confirm(self.label, item, text)
            if closing:
                for item, text in buffered_finals.items():
                    if text:
                        self.feed.confirm(self.label, item, text)

        try:
            while not ended.is_set() and not self.feed._stop.is_set():
                try:
                    event = _receive(ws, 0.2)
                except TimeoutError:
                    continue  # Idle read poll. WebSocket ping/pong detects dead connections.
                kind = event["type"]
                if kind == "input_audio_buffer.committed":
                    item = event["item_id"]
                    if item not in committed_order and (
                        item not in finished or item in buffered_finals
                    ):
                        committed_order.append(item)
                        drain()
                    continue
                if kind.startswith(_TRANSCRIPT):
                    item = event["item_id"]
                    if item in finished:
                        continue
                    action = kind[len(_TRANSCRIPT) :]
                    if action == "delta":
                        self.feed.partial(self.label, item, event["delta"])
                        continue
                    if action not in {"completed", "failed"}:
                        continue
                    finished.add(item)
                    if action == "failed":
                        logging_setup.halo_log(
                            "realtime_turn_failed", mode="realtime", reason="api_error"
                        )
                    text = event.get("transcript", "").strip() if action == "completed" else ""
                    if not text:
                        self.feed.clear_partials(self.label, item)
                    buffered_finals[item] = text
                    # Some providers omit the acknowledgement for a single turn.
                    if not committed_order and self._pending <= 1 and len(buffered_finals) == 1:
                        committed_order.append(item)
                    drain()
                elif kind != "error":  # Only empty-commit errors survive _receive.
                    continue
                with self._drain:
                    self._pending = max(0, self._pending - 1)
                    self._drain.notify_all()
        except Exception as exc:
            failures.append(exc)
        finally:
            ended.set()
            with self._drain:
                self._drain.notify_all()
            drain(closing=True)

    def stream(self, ws: Any, packets: Iterator[np.ndarray | None], pre: deque[np.ndarray]) -> None:
        ended = threading.Event()
        failures: list[Exception] = []
        receiver = threading.Thread(
            target=self.listen, args=(ws, ended, failures), name="here-dictation-recv", daemon=True
        )
        self._pending = 0
        self.receiver = receiver
        receiver.start()
        opened = time.monotonic()
        sent = quiet = 0
        try:
            while not self.feed._stop.is_set():
                if ended.is_set():
                    raise failures[0] if failures else ConnectionError()
                if not sent and time.monotonic() - opened >= _ROTATE_SECONDS:
                    # Leave queued audio untouched for the replacement connection.
                    with self._drain:
                        self._drain.wait_for(lambda: not self._pending or ended.is_set(), timeout=1)
                    return
                packet = next(packets, None)
                if packet is None:
                    if self.last_block_at is not None or self.feed._stop.is_set():
                        continue
                    pre.clear()
                    if not sent:
                        continue
                else:
                    if self.gain is not None:
                        packet = self.gain.process(packet)
                        if packet.size < _PACKET:
                            packet = np.pad(packet, (0, _PACKET - packet.size))
                        audible = self.gain.voiced and _rms(packet) >= self.threshold
                    else:
                        audible = _rms(packet) >= self.threshold
                    if not sent and not audible:
                        pre.append(packet)
                        continue
                    quiet = 0 if audible else quiet + 1
                    while pre:
                        self.append(ws, pre.popleft())
                        sent += 1
                    self.append(ws, packet)
                    sent += 1
                    if not (
                        (sent >= 10 and quiet >= self.feed.pause_blocks)
                        or (sent * _PACKET >= self.feed.soft and quiet >= 3)
                        or sent * _PACKET >= self.feed.hard
                    ):
                        continue
                if sent == 1:
                    # A single 64 ms packet is shorter than the minimum commit duration.
                    self.append(ws, np.zeros(_PACKET, np.float32))
                with self._drain:
                    self._pending += 1
                ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                sent = quiet = 0
        finally:
            ended.set()
            self.close()
            receiver.join()
            self.feed.clear_partials(self.label)

    @staticmethod
    def append(ws: Any, packet: np.ndarray) -> None:
        pcm = np.clip(np.rint(packet * 32768), -32768, 32767).astype("<i2")
        ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
        )

    def run(self) -> None:
        packets = self.packets()
        pre: deque[np.ndarray] = deque(maxlen=6)
        if self.lazy:
            for packet in packets:
                if packet is None:
                    if self.last_block_at is None:
                        pre.clear()
                    continue
                if _rms(packet) >= self.threshold:
                    packets = chain((packet,), packets)
                    break
                pre.append(packet)
        attempt = 0
        while not self.feed._stop.is_set():
            try:
                ws = self.open()
                attempt = 0
                self.stream(ws, packets, pre)
            except Exception as exc:
                self.close()
                if self.feed._stop.is_set():
                    return
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if isinstance(exc, _Fatal) or status in (400, 401, 403, 404):
                    self.disabled = True
                    logging_setup.halo_log(
                        "realtime_failed", mode="realtime", reason="api_error", http_status=status
                    )
                    return
                logging_setup.halo_log(
                    "realtime_reconnecting", mode="realtime", reason="connection_error"
                )
                self.feed._stop.wait(_BACKOFF[attempt])
                attempt = min(attempt + 1, len(_BACKOFF) - 1)
            finally:
                self.close()


class LiveDictationFeed:
    MODEL = "gpt-live-transcribe"

    def __init__(
        self,
        *,
        expected_source_count: int = 1,
        on_text: Callable[[str, bool], None] | None = None,
        glossary: str = "",
        language: str = "es",
        model: str = MODEL,
        pause_ms: int = 650,
        soft_turn_seconds: float = 12.0,
        hard_turn_seconds: float = 18.0,
        connect_fn: Callable[..., Any] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.key = api_key or require_provider_key()
        self.expected = expected_source_count
        self.connect = connect_fn or connect
        self.on_text = on_text
        clean = "".join(c if c.isprintable() and c not in "<>" else " " for c in glossary)
        prompt = "Transcripción literal en español rioplatense. " + " ".join(clean.split())
        self.transcription = {"model": model, "language": language, "prompt": prompt[:600].strip()}
        self.pause_seconds = pause_ms / 1000
        self.pause_blocks = max(1, math.ceil(pause_ms / 64))
        self.soft = soft_turn_seconds * _RATE
        self.hard = hard_turn_seconds * _RATE
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._channels: dict[str, _Channel] = {}
        self._text_lock = threading.RLock()
        self.confirmed_lines: list[str] = []
        self.active_partials: dict[tuple[str, str], str] = {}
        self._visible = ""

    def submit_block(self, label: str, data: np.ndarray, sample_rate: int, channels: int) -> None:
        if (
            self._stop.is_set()
            or not isinstance(label, str)
            or not label.strip()
            or not isinstance(sample_rate, int)
            or not 8000 <= sample_rate <= 384000
            or not isinstance(channels, int)
            or channels <= 0
            or not isinstance(data, np.ndarray)
            or data.size == 0
            or data.size % channels
            or data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()
        ):
            return
        x = data.astype(np.float32)
        if data.dtype.kind in "iu":
            scale = float(1 << (data.dtype.itemsize * 8 - 1))
            if data.dtype.kind == "u":
                x -= scale
            x /= scale
        mono = np.clip(x, -1, 1).reshape(-1, channels).mean(axis=1)
        with self._lock:
            if self._stop.is_set():
                return
            channel = self._channels.get(label)
            if channel is None:
                if len(self._channels) >= max(2, self.expected):
                    return
                channel = _Channel(self, label)
                channel.worker.start()
                self._channels[label] = channel
            channel.put((mono, sample_rate, channels, time.monotonic()))

    def _notify(self, *, final: bool = False) -> None:
        visible = "\n".join(self.confirmed_lines)
        if not final:
            visible = "\n".join([visible, *self.active_partials.values()]).strip()
            if visible == self._visible:
                return
        self._visible = visible
        if self.on_text and not self._stop.is_set():
            with suppress(Exception):
                self.on_text(visible, final)

    def partial(self, label: str, item: str, delta: str) -> None:
        if not delta:
            return
        with self._text_lock:
            key = label, item
            self.active_partials[key] = self.active_partials.get(key, "") + delta
            self._notify()

    def confirm(self, label: str, item: str, text: str) -> None:
        with self._text_lock:
            self.active_partials.pop((label, item), None)
            self.confirmed_lines.append(text)
            self._notify(final=True)
            if self.active_partials:
                self._notify()

    def clear_partials(self, label: str, item: str | None = None) -> None:
        with self._text_lock:
            for key in list(self.active_partials):
                if key[0] == label and (item is None or key[1] == item):
                    self.active_partials.pop(key)
            self._notify()

    def request_abort(self) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self._stop.set()
            channels = list(self._channels.values())
            for channel in channels:
                channel.put(None)
        for channel in channels:
            channel.close()

    def invalidate(self, error: Exception) -> None:
        self.request_abort()

    def wait_closed(self) -> None:
        self.request_abort()
        # A text callback runs on a receiver which its own worker must join.
        current = threading.current_thread()
        if any(current in (c.worker, c.receiver) for c in self._channels.values()):
            return
        for channel in self._channels.values():
            channel.worker.join()

    def abort(self) -> None:
        self.wait_closed()

    def cleanup(self) -> None:
        self.wait_closed()

    def complete(self) -> TranscriptionResult:
        self.wait_closed()
        text = "\n".join(self.confirmed_lines)
        return TranscriptionResult(raw_text=text, final_text=text, chunks=[], segments=[])

    def chunk_metadata(self) -> list[ChunkMetadata]:
        return []
