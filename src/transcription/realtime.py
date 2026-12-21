"""Optional, locally gated Realtime transcription of already captured audio."""

from __future__ import annotations

import base64
import json
import logging
import math
import queue
import re
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
from here import logging_setup
from here.audio.mix import downmix_to_mono, resample_mono_audio
from here.config import paths
from here.config.settings import require_provider_key
from here.output.metadata import ChunkMetadata
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment
from websockets.exceptions import InvalidHandshake, InvalidStatus, ProtocolError, WebSocketException
from websockets.sync.client import ClientConnection, connect

MODEL = "gpt-live-transcribe"
SEMANTIC_MODEL = "gpt-4o-transcribe"
_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
_RATE = 24000
_PACKET = _RATE // 10
_MIN_TURN_FRAMES = int(0.7 * _RATE)
_PAUSE_COMMIT_FRAMES = int(0.55 * _RATE)
_SHORT_PAUSE_FRAMES = int(0.85 * _RATE)
_SEMANTIC_TAIL_FRAMES = int(1.5 * _RATE)
_SOFT_TURN_FRAMES = 10 * _RATE
_SOFT_PAUSE_FRAMES = int(0.20 * _RATE)
_TURN_FRAMES = 18 * _RATE
_PRE_ROLL_PACKETS = 3
_MIN_SPEECH_RMS = 0.002
_HANN = np.hanning(_PACKET)
_FREQUENCIES = np.fft.rfftfreq(_PACKET, 1 / _RATE)
_VOICE_BAND = (_FREQUENCIES >= 85) & (_FREQUENCIES <= 3400)
_BAND_STARTS = np.searchsorted(_FREQUENCIES, [0, 150, 300, 600, 1200, 2400, 4000, 6000])
_LOUD_RMS = 0.025
_ENVELOPE_FRAMES = _RATE // 50  # 20 ms
# ISO 639-1 codes. Reject placeholders and region tags before starting the worker.
_LANGUAGES = frozenset(
    """aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs ca ce ch co cr cs cu
    cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho
    hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv
    kw ky la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne ng nl nn no nr
    nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq
    sr ss st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh
    yi yo za zh zu""".split()
)
_PAUSE_SECONDS = 0.45
_RESPONSE_TIMEOUT = 15.0
_ROTATE_SECONDS = 45 * 60
_TRANSCRIPTION = "conversation.item.input_audio_transcription."
_BLOCK_LIMIT = 256
# A pair of Windows devices can supply 94 callbacks/s while connect and the
# two session acknowledgements are pending. Keep the same absolute PCM budget.
_STARTUP_BLOCK_LIMIT = 4096
_MAX_QUEUED_BYTES = 16 * 1024 * 1024
_PENDING_LIMIT = 8
_Block = tuple[str, np.ndarray, int, int]


class _Rejected(RuntimeError):
    """A provider error event on an established connection."""


def _log_failure(error: Exception) -> None:
    # Never copy WebSocket close reasons, headers, provider events or exception messages.
    status = None
    if isinstance(error, InvalidStatus):
        code = error.response.status_code
        if type(code) is int and 100 <= code <= 599:
            status = code
        reason = "api_error"
    elif isinstance(error, _Rejected):
        reason = "api_error"
    elif isinstance(error, TimeoutError):
        reason = "timeout"
    elif isinstance(error, (ValueError, TypeError, KeyError, InvalidHandshake, ProtocolError)):
        reason = "invalid_response"
    elif isinstance(error, (OSError, WebSocketException)):
        reason = "connection_error"
    else:
        reason = "worker_error"
    logging_setup.halo_log("realtime_failed", mode="realtime", reason=reason, http_status=status)


def _now() -> datetime:
    return datetime.now().astimezone()


def _keywords(glossary: str) -> list[str]:
    """Keep whole, single-line literal terms within the existing glossary budget."""
    terms: list[str] = []
    remaining = 600
    for entry in re.split(r"[,;\r\n]", glossary):
        term = " ".join(entry.split())
        if not term or "<" in term or ">" in term or term in terms:
            continue
        if len(term) > remaining:
            break
        terms.append(term)
        remaining -= len(term) + 1
    return terms


class _Mixer:
    """Align by source frame count, never by device callback arrival order."""

    def __init__(self, expected: int):
        self.expected = expected
        self.formats: dict[str, tuple[int, int]] = {}
        self.buffers: dict[str, np.ndarray] = {}
        self.tick = 0

    def append(self, block: _Block) -> None:
        label, data, rate, channels = block
        if (
            not label
            or not 8000 <= rate <= 384000
            or data.ndim not in (1, 2)
            or channels != (data.shape[1] if data.ndim == 2 else 1)
            or channels <= 0
            or not data.size
            or self.formats.setdefault(label, (rate, channels)) != (rate, channels)
            or len(self.formats) > self.expected
        ):
            raise ValueError("Invalid live source")
        mono = downmix_to_mono(data)
        if data.dtype.kind == "i":
            mono /= float(-np.iinfo(data.dtype).min)
        elif data.dtype.kind != "f" or not np.isfinite(mono).all():
            raise ValueError("Invalid live samples")
        if label in self.buffers:
            mono = np.concatenate((self.buffers[label], mono))
        if self.expected > 1 and len(mono) > 10 * rate:
            raise ValueError("Live sources out of sync")
        self.buffers[label] = mono

    def packets(self, *, idle: bool = False, final: bool = False) -> Iterator[np.ndarray]:
        if len(self.buffers) != self.expected:
            if final and self.buffers:
                raise ValueError("Missing live source")
            return
        # Fractional source frames carry into the next 100 ms window. Independent
        # resampling of each callback would slowly drift at 44.1 kHz.
        while any(len(data) for data in self.buffers.values()):
            counts = {
                label: ((self.tick + 1) * rate // 10) - (self.tick * rate // 10)
                for label, (rate, _) in self.formats.items()
            }
            full = all(len(self.buffers[k]) >= count for k, count in counts.items())
            length = _PACKET
            if not full and not final:
                if not idle:
                    return
                # An idle input may resume. Consume only complete, equal durations
                # representable at every sample rate, retaining the unmatched tail.
                units = math.gcd(_RATE, *(rate for rate, _ in self.formats.values()))
                steps = {k: rate // units for k, (rate, _) in self.formats.items()}
                common = min(len(self.buffers[k]) // step for k, step in steps.items())
                if not common:
                    return
                counts = {k: common * step for k, step in steps.items()}
                length = common * (_RATE // units)
            packet = np.zeros(length, dtype=np.float32)
            active = 0
            end = 0
            for label, count in counts.items():
                data = self.buffers[label]
                if not len(data):
                    continue
                rate, _ = self.formats[label]
                samples = resample_mono_audio(data[:count], rate, _RATE)
                size = length if len(data) >= count else min(len(samples), length)
                if size > len(samples):
                    samples = np.pad(samples, (0, size - len(samples)), mode="edge")
                if self.expected == 2 and size:
                    rms = math.sqrt(float(np.mean(np.square(samples[:size], dtype=np.float64))))
                    if rms >= 0.001:
                        active += 1
                packet[:size] += samples[:size]
                end = max(end, size)
                self.buffers[label] = data[count:]
            if length == _PACKET:
                self.tick += 1
            if active == 2:
                packet *= 0.5
            yield np.clip(packet[:end], -1.0, 1.0)


@dataclass
class _Turn:
    start: int
    end: int
    started_at: datetime
    deadline: float
    item: str | None = None
    wire_start: int = 0
    speech_end: int = 0
    fallback_id: str | None = None


class _Stream:
    """Single network owner. Only contiguous acknowledged turns become evidence."""

    def __init__(self, owner: RealtimeTranscriber, key: str):
        self.owner = owner
        self.key = key
        self.frames = 0
        self.turn_start = 0
        self.started_at = _now()
        self.quiet = 0
        self.speech_frames = 0
        self.wire_frames = 0
        self.crossed_fallbacks: deque[str] = deque(maxlen=_PENDING_LIMIT)
        self.stop_event: tuple[str, int] | None = None
        self.noise_floor = 0.001
        self.spectra: deque[tuple[float, np.ndarray, np.ndarray, bool, bool]] = deque(maxlen=3)
        self.last_sample = 0.0
        self.noise_spec: np.ndarray | None = None
        self.pre_roll: deque[np.ndarray] = deque(maxlen=_PRE_ROLL_PACKETS)
        self.voiced = False
        self.has_signal = False
        self.opened = 0.0
        self.pending: deque[_Turn] = deque()
        self.acknowledged: set[str] = set()
        self.previous: str | None = None
        self.deltas: dict[str, str] = {}
        self.displayed: tuple[str, str] | None = None
        self.finals: dict[str, str] = {}
        self.segments: list[TranscriptSegment] = []
        self.confirmed = ""

    def _send(self, kind: str, **fields: object) -> None:
        self.owner._check_active()
        connection = self.owner._connection
        assert connection is not None
        connection.send(json.dumps({"type": kind, **fields}))

    def _receive(self, timeout: float) -> dict | None:
        self.owner._check_active()
        connection = self.owner._connection
        assert connection is not None
        try:
            message = connection.recv(timeout=timeout)
        except TimeoutError:
            return None
        self.owner._check_active()
        event: dict = json.loads(message)
        if event["type"] == "error" and self.crossed_fallbacks:
            error = event.get("error", {})
            # The server may have committed before our fallback reached it.
            if (
                error.get("code") == "input_audio_buffer_commit_empty"
                and error.get("event_id") in self.crossed_fallbacks
            ):
                self.crossed_fallbacks.remove(error["event_id"])
                return None
        if event["type"] in {"error", _TRANSCRIPTION + "failed"}:
            raise _Rejected("Realtime request failed")
        return event

    def _expect(self, kind: str) -> dict:
        deadline = time.monotonic() + _RESPONSE_TIMEOUT
        while time.monotonic() < deadline:
            event = self._receive(0.05)
            if event is not None and event["type"] == kind:
                return event
        raise TimeoutError("Realtime setup timed out")

    def _open(self) -> None:
        self.owner._check_active()
        started = time.monotonic()
        if paths.is_development():
            logging_setup.halo_log("realtime_connecting", mode="realtime")
        # Library wire-level debug logs may contain credentials, PCM and text.
        logger = logging.Logger("here.realtime")
        logger.disabled = True
        self.owner._check_active()
        self.owner._connection = connect(
            _URL,
            additional_headers={"Authorization": f"Bearer {self.key}"},
            compression=None,
            open_timeout=6,
            close_timeout=1,
            max_size=1024 * 1024,
            max_queue=16,
            logger=logger,
        )
        self.opened = time.monotonic()
        self._expect("session.created")
        transcription: dict[str, object] = {"model": self.owner._model}
        if self.owner._language:
            transcription["language"] = self.owner._language
        if self.owner._prompt:
            transcription["prompt"] = self.owner._prompt
        elif self.owner._keywords:
            transcription["keywords"] = self.owner._keywords
        settings = {
            "format": {"type": "audio/pcm", "rate": _RATE},
            "transcription": transcription,
            "turn_detection": (
                {"type": "semantic_vad", "eagerness": "medium"}
                if self.owner._turn_detection
                else None
            ),
        }
        self._send(
            "session.update", session={"type": "transcription", "audio": {"input": settings}}
        )
        session = self._expect("session.updated")["session"]
        accepted = session["audio"]["input"]
        detection = accepted.get("turn_detection")
        language = accepted["transcription"].get("language")
        if (
            session["type"] != "transcription"
            or accepted["format"]["type"] != "audio/pcm"
            or accepted["format"]["rate"] != _RATE
            or accepted["transcription"]["model"] != self.owner._model
            or (
                self.owner._language
                and language is not None
                and (
                    not isinstance(language, str)
                    or language.partition("-")[0].lower() != self.owner._language
                )
            )
            or (
                detection is not None
                if self.owner._turn_detection is None
                else not isinstance(detection, dict) or detection.get("type") != "semantic_vad"
            )
        ):
            raise ValueError("Unexpected Realtime session")
        if paths.is_development():
            logging_setup.halo_log(
                "realtime_ready", mode="realtime", elapsed_seconds=time.monotonic() - started
            )

    def _speech(self, samples: np.ndarray) -> bool:
        peak = float(np.max(np.abs(samples)))
        rms = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64))))
        previous, self.last_sample = self.last_sample, float(samples[-1])
        if (
            len(samples) >= 32
            and peak > 10 * rms
            and np.count_nonzero(np.abs(samples) > 0.1 * peak) <= 12
        ):
            self.spectra.clear()
            return False
        if rms >= _LOUD_RMS:
            self.spectra.clear()
            return True

        ac = samples.astype(np.float64) - np.mean(samples, dtype=np.float64)
        level = math.sqrt(float(np.mean(ac * ac)))
        if level < _MIN_SPEECH_RMS or len(ac) != _PACKET:
            self.spectra.clear()
        else:
            # Compare band RMS profiles. Individual FFT bins fluctuate even
            # when the power distribution of background hiss is stationary.
            magnitude = np.abs(np.fft.rfft(ac * _HANN))
            spec = np.sqrt(np.add.reduceat(magnitude**2, _BAND_STARTS))
            spec /= max(float(np.linalg.norm(spec)), 1e-12)
            # Measure syllables without rumble or high-frequency hiss. Use the
            # untapered packet so the Hann window cannot introduce modulation.
            voice = np.fft.irfft(np.fft.rfft(ac) * _VOICE_BAND)
            energy = np.sqrt(np.mean(voice.reshape(-1, _ENVELOPE_FRAMES) ** 2, axis=1))
            voice_fraction = float(np.mean(energy**2)) / level**2
            modulation = float(np.std(energy)) / max(float(np.mean(energy)), 1e-12)
            modulated = voice_fraction > 0.50 and modulation > 0.09
            # A modulated tone may shift phase without leaving its band.
            # Continuous beats retain smooth transitions across packet edges.
            step = abs(float(samples[1]) - 2 * float(samples[0]) + previous)
            phase_change = bool(step > 5 * np.sqrt(np.mean(np.diff(ac, n=2) ** 2)))
            fine = magnitude / max(float(np.linalg.norm(magnitude)), 1e-12)
            self.spectra.append((level, spec, fine, modulated, phase_change))
            moving = self.voiced and modulated
            stationary = changed = False
            if len(self.spectra) >= 3:
                levels, bands, spectra, bursts, shifts = zip(*self.spectra, strict=True)
                matrix = np.stack(bands)
                fine_matrix = np.stack(spectra)
                spread = float(np.ptp(levels)) / level
                # Off-bin beats leak into adjacent bins and vary slightly in RMS.
                similarity = float((fine_matrix @ fine_matrix.T).min())
                stationary = similarity >= 0.94 and spread < 0.12
                # Pink noise can fluctuate within the voice band. Look for
                # coherent harmonics or a change in the coarse sound profile.
                changed = float((matrix @ matrix.T).min()) < 0.92
                harmonic = similarity >= 0.85 and sum(bursts) >= 2
                moving = sum(shifts) >= 2 or (
                    not stationary and (harmonic or (changed and all(bursts) and modulation > 0.16))
                )
            # A quiet dual-source mix can be well above room noise even when
            # its absolute level is low. Diffuse pink/fan noise also has high
            # crest, so require concentrated voice-band energy for onset.
            crest = peak / level
            if self.voiced:
                strong = level >= self.noise_floor * 2.5 and voice_fraction > 0.35
            else:
                # A low fundamental can have modest crest. Require persistent
                # movement and energy across bands to exclude a lone carrier.
                harmonic_onset = moving and float(spec.max()) ** 2 < 0.90
                strong = (
                    level >= max(0.0025, self.noise_floor * 3.5)
                    and voice_fraction > 0.45
                    and (crest > 2.6 or harmonic_onset)
                )
            # Sustained vowels can be spectrally steady too. A high crest
            # and multiple harmonics distinguish them from simple beats.
            sustained = self.voiced and crest > 2.6 and float(np.sum(fine**4)) < 1 / 8
            if strong and (not stationary or sustained):
                power = magnitude[_VOICE_BAND] ** 2
                count = len(power) // 10
                if np.partition(power, -count)[-count:].sum() > 0.70 * power.sum():
                    return True
            if modulated and not moving and (len(self.spectra) < 3 or changed):
                # Keep tentative speech in pre-roll without training the noise floor.
                return False
            novel = self.noise_spec is not None and float(spec @ self.noise_spec) < 0.90
            # At very low levels, require the stronger onset evidence above
            # rather than triggering on faint modulated tones.
            if moving and (self.voiced or level >= 0.006):
                margin = 1.0 if self.voiced or novel else 1.25
                return level >= min(0.0075, self.noise_floor * margin)
            if self.noise_spec is None:
                self.noise_spec = spec
            elif len(self.spectra) > 1 and float(spec @ self.spectra[-2][1]) >= 0.94:
                background = 0.9 * self.noise_spec + 0.1 * spec
                self.noise_spec = background / max(float(np.linalg.norm(background)), 1e-12)
        weight = 0.6 if rms < self.noise_floor else 0.1
        self.noise_floor = min(
            0.01, max(0.0002, self.noise_floor + weight * (rms - self.noise_floor))
        )
        return False

    def _send_audio(self, samples: np.ndarray) -> None:
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
        self._send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode("ascii"))
        self.wire_frames += len(samples)

    def append(self, samples: np.ndarray) -> None:
        if self.owner._connection is None:
            self._open()
        # Let an initial backlog drain before restoring steady-state backpressure.
        if not self.owner._streaming.is_set() and self.owner._blocks.qsize() <= _BLOCK_LIMIT // 2:
            self.owner._streaming.set()
        speech = self._speech(samples)
        if not self.voiced:
            if not speech:
                self.pre_roll.append(samples)
                self.frames += len(samples)
                self.poll()
                return
            self.started_at = _now()
            # Only unsent packets enter the ring, including partial idle packets.
            self.turn_start = self.frames - sum(map(len, self.pre_roll))
            for packet in self.pre_roll:
                self._send_audio(packet)
            self.pre_roll.clear()
            self.voiced = self.has_signal = True
        self._send_audio(samples)
        self.frames += len(samples)
        self.quiet = 0 if speech else self.quiet + len(samples)
        if speech:
            self.speech_frames += len(samples)
        if self.owner._turn_detection:
            # Prefer a queued server boundary, including on the last tail packet.
            self.poll()
            if self.quiet >= _SEMANTIC_TAIL_FRAMES:
                self.commit()
            return
        pause = _SHORT_PAUSE_FRAMES if self.speech_frames < 2 * _RATE else _PAUSE_COMMIT_FRAMES
        length = self.frames - self.turn_start
        if (
            (length >= _MIN_TURN_FRAMES and self.quiet >= pause)
            or (length >= _SOFT_TURN_FRAMES and self.quiet >= _SOFT_PAUSE_FRAMES)
            or length >= _TURN_FRAMES
        ):
            self.commit()
        self.poll()

    def commit(self) -> None:
        if self.owner._turn_detection:
            self.poll()
        length = self.frames - self.turn_start
        if not self.voiced:
            return
        if len(self.pending) >= _PENDING_LIMIT:
            raise RuntimeError("Too many unconfirmed Realtime turns")
        # Only the wire gets minimum-duration padding, never the capture or its metadata.
        if length < _PACKET:
            silence = bytes(2 * (_PACKET - length))
            self._send("input_audio_buffer.append", audio=base64.b64encode(silence).decode("ascii"))
            self.wire_frames += _PACKET - length
        if self.owner._turn_detection:
            fallback_id = f"fallback-{self.frames}"
            self._send("input_audio_buffer.commit", event_id=fallback_id)
            self._track_turn(self.frames)
            self.pending[-1].fallback_id = fallback_id
            self.pending[-1].wire_start -= max(0, _PACKET - length)
        else:
            self._send("input_audio_buffer.commit")
            self._track_turn(self.frames)

    def _track_turn(self, end: int) -> None:
        if len(self.pending) >= _PENDING_LIMIT:
            raise RuntimeError("Too many unconfirmed Realtime turns")
        self.pending.append(
            _Turn(
                self.turn_start,
                end,
                self.started_at,
                time.monotonic() + _RESPONSE_TIMEOUT,
                wire_start=self.wire_frames - (self.frames - self.turn_start),
                speech_end=self.frames - self.quiet,
            )
        )
        self.turn_start = end
        # A delayed server boundary may arrive after speech has resumed.
        self.voiced = end < self.frames - self.quiet
        self.speech_frames = 0
        if self.voiced:
            self.started_at = _now()
        else:
            self.quiet = 0

    def _handle(self, event: dict) -> None:
        kind = event["type"]
        if kind == "input_audio_buffer.speech_stopped" and self.owner._turn_detection:
            # Provider time counts transmitted PCM, excluding locally gated gaps.
            offset = event["audio_end_ms"] * _RATE // 1000
            self.stop_event = (event["item_id"], offset)
            return
        if kind not in {
            "input_audio_buffer.committed",
            _TRANSCRIPTION + "delta",
            _TRANSCRIPTION + "completed",
        }:
            return
        item = event["item_id"]
        if not isinstance(item, str) or not item or len(item) > 256:
            raise ValueError("Invalid Realtime item")
        if kind == "input_audio_buffer.committed":
            if item in self.acknowledged:
                raise ValueError("Unexpected Realtime commit")
            if event.get("previous_item_id", self.previous) != self.previous:
                raise ValueError("Realtime item order changed")
            if self.crossed_fallbacks and not self.stop_event:
                # The preceding server turn already covered all speech sent before
                # this fallback. Advance the item chain without taking a new turn.
                self.crossed_fallbacks.popleft()
                self.previous = item
                self.acknowledged.add(item)
                self.deltas.pop(item, None)
                self.finals.pop(item, None)
                return
            turn = next((turn for turn in self.pending if turn.item is None), None)
            if turn is None and self.owner._turn_detection and self.voiced:
                end = self.frames
                if self.stop_event and self.stop_event[0] == item:
                    boundary = self.frames - (self.wire_frames - self.stop_event[1])
                    if self.turn_start < boundary <= self.frames:
                        end = boundary
                self._track_turn(end)
                turn = self.pending[-1]
            elif turn and turn.fallback_id and self.stop_event and self.stop_event[0] == item:
                # A stop can cross a fallback on the wire. Keep any subsequent
                # speech pending for its own acknowledgement and final.
                offset = self.stop_event[1]
                boundary = turn.start + offset - turn.wire_start
                if turn.start < boundary <= turn.end:
                    if boundary < turn.speech_end:
                        if len(self.pending) >= _PENDING_LIMIT:
                            raise RuntimeError("Too many unconfirmed Realtime turns")
                        tail = replace(turn, start=boundary, wire_start=offset)
                        self.pending.insert(self.pending.index(turn) + 1, tail)
                    else:
                        self.crossed_fallbacks.append(turn.fallback_id)
                    turn.end = boundary
            self.stop_event = None
            if turn is None:
                raise ValueError("Unexpected Realtime commit")
            turn.item = item
            self.previous = item
            self.acknowledged.add(item)
        else:
            if event["content_index"] != 0:
                raise ValueError("Unexpected transcription part")
            if item in self.acknowledged and not any(t.item == item for t in self.pending):
                return  # A late delta never changes already published evidence.
            final = kind == _TRANSCRIPTION + "completed"
            text = event["transcript" if final else "delta"]
            if not isinstance(text, str) or len(text) > 65536:
                raise ValueError("Invalid Realtime text")
            if final:
                self.finals[item] = text.strip()
            elif item not in self.finals:
                partial = self.deltas.get(item, "") + text
                if len(partial) > 65536:
                    raise ValueError("Oversized Realtime draft")
                self.deltas[item] = partial
            if len(self.finals.keys() | self.deltas.keys()) > _PENDING_LIMIT + 1:
                raise ValueError("Too many Realtime items")
        while self.pending and (item := self.pending[0].item) and item in self.finals:
            self.deltas.pop(item, None)
            self._publish(self.pending.popleft(), self.finals.pop(item))
        # Deltas can precede their commit or an earlier turn's final. Release
        # only the next draft, including when a final just made it displayable.
        if self.pending:
            current = self.pending[0].item
        elif self.voiced and not self.crossed_fallbacks and len(self.deltas) == 1:
            current = next(iter(self.deltas))
        else:
            current = None
        if current and (draft := self.deltas.get(current)) and self.displayed != (current, draft):
            self.owner._notify(self._joined(draft), False)
            self.displayed = (current, draft)

    def _joined(self, text: str) -> str:
        return f"{self.confirmed}\n{text}" if self.confirmed else text

    def _publish(self, turn: _Turn, text: str) -> None:
        chunks = self.owner._chunks
        index = len(chunks) + 1
        chunks.append(
            ChunkMetadata(
                index=index,
                mode="live",
                start_seconds=turn.start / _RATE,
                end_seconds=turn.end / _RATE,
                duration_seconds=(turn.end - turn.start) / _RATE,
                source_count=self.owner.expected_source_count,
                transcription_started_at=turn.started_at,
                transcription_finished_at=_now(),
                status="completed",
            )
        )
        if text:
            self.segments.append(TranscriptSegment(text, chunk_index=index))
            self.confirmed = self._joined(text)
        if text or self.displayed:
            self.owner._notify(self.confirmed, True)
        self.displayed = None

    def poll(self, *, drain: bool = False) -> None:
        if self.owner._connection is None:
            return
        for _ in range(32):
            if self.pending and time.monotonic() >= self.pending[0].deadline:
                raise TimeoutError("Realtime transcription timed out")
            event = self._receive(0.05 if drain else 0)
            if event is None:
                break
            self._handle(event)
            if drain and not self.pending:
                break

    def finish_session(self) -> None:
        self.commit()
        while self.pending:
            self.poll(drain=True)
        if self.finals or self.deltas:
            raise ValueError("Unmatched Realtime transcript")
        self.close()
        self.acknowledged.clear()
        self.crossed_fallbacks.clear()
        self.previous = None
        self.wire_frames = 0
        self.stop_event = None

    def close(self) -> None:
        self.owner._streaming.clear()
        connection = self.owner._connection
        if connection is not None:
            with suppress(Exception):
                connection.close()
            self.owner._connection = None


class RealtimeTranscriber:
    """Bounded, lossy-on-failure side channel. The primary WAV remains authoritative."""

    def __init__(
        self,
        expected_source_count: int,
        on_text: Callable[[str, bool], None],
        glossary: str = "",
        language: str = "",
        *,
        model: str = MODEL,
        turn_detection: str | None = None,
        prompt: str = "",
    ) -> None:
        if model not in (MODEL, SEMANTIC_MODEL, "gpt-4o-mini-transcribe"):
            raise ValueError("Unsupported transcription model")
        if turn_detection not in (None, "semantic_vad") or (model == MODEL and turn_detection):
            raise ValueError("Unsupported turn detection for transcription model")
        self._model = model
        self._turn_detection = turn_detection
        if expected_source_count not in (1, 2):
            raise ValueError("Expected one or two sources")
        if not isinstance(language, str) or (language and language not in _LANGUAGES):
            raise ValueError("Expected a lowercase ISO 639-1 language code")
        key = require_provider_key()
        self._language = language
        self.expected_source_count = expected_source_count
        self._on_text = on_text
        self._keywords = _keywords(glossary) if model == MODEL else []
        self._prompt = ""
        if model != MODEL:
            clean = "".join(c for c in prompt + "\n" + glossary if c.isprintable() or c.isspace())
            self._prompt = ",".join(_keywords(clean))
        self._blocks: queue.Queue[_Block] = queue.Queue(maxsize=_STARTUP_BLOCK_LIMIT)
        self._streaming = threading.Event()
        self._failure_reason: str | None = None
        self._queued_bytes = 0
        self._input_lock = threading.Lock()
        self._finished = threading.Event()
        self._cancel = threading.Event()
        self._connection: ClientConnection | None = None
        self._chunks: list[ChunkMetadata] = []
        self._result: TranscriptionResult | None = None
        self._worker = threading.Thread(
            target=self._run, args=(key,), name="here-realtime", daemon=True
        )
        self._worker.start()

    def submit_block(self, label: str, data: np.ndarray, sample_rate: int, channels: int) -> None:
        with self._input_lock:
            if self._finished.is_set() or self._cancel.is_set():
                return
            if (
                data.nbytes > 2 * 1024 * 1024
                or self._queued_bytes + data.nbytes > _MAX_QUEUED_BYTES
                or (self._streaming.is_set() and self._blocks.qsize() >= _BLOCK_LIMIT)
            ):
                self._fail_input("queue_overflow")
                return
            try:
                self._blocks.put_nowait((label, data.copy(), sample_rate, channels))
                self._queued_bytes += data.nbytes
            except queue.Full:
                self._fail_input("queue_overflow")

    def _fail_input(self, reason: str) -> None:
        # Never perform diagnostic IO on the audio producer.
        if not self._cancel.is_set():
            self._failure_reason = reason
            self.request_abort()

    def _notify(self, text: str, confirmed: bool) -> None:
        self._check_active()
        # A detached observer must not turn a successful transcription into
        # a second, billable request. The final result is independent of UI.
        with suppress(Exception):
            self._on_text(text, confirmed)

    def _check_active(self) -> None:
        if self._cancel.is_set():
            raise InterruptedError("Live transcription cancelled")

    def _run(self, key: str) -> None:
        stream = _Stream(self, key)
        mixer = _Mixer(self.expected_source_count)
        last_block = None
        try:
            while True:
                self._check_active()
                try:
                    block = self._blocks.get(timeout=0.025)
                except queue.Empty:
                    closing = self._finished.is_set() and self._blocks.empty()
                    idle = (
                        last_block is not None and time.monotonic() - last_block >= _PAUSE_SECONDS
                    )
                    if closing or idle:
                        for packet in mixer.packets(idle=idle, final=closing):
                            stream.append(packet)
                        stream.commit()
                        last_block = None
                    if closing:
                        break
                    stream.poll()
                else:
                    with self._input_lock:
                        self._queued_bytes -= block[1].nbytes
                    mixer.append(block)
                    for packet in mixer.packets():
                        stream.append(packet)
                    last_block = time.monotonic()
                    stream.poll()
                if self._connection and time.monotonic() - stream.opened >= _ROTATE_SECONDS:
                    stream.finish_session()
            stream.finish_session()
            if not stream.frames or (stream.has_signal and not stream.confirmed):
                raise ValueError("No audio or empty transcript for non-silent audio")
            self._result = TranscriptionResult(
                stream.confirmed, stream.confirmed, self.chunk_metadata(), stream.segments
            )
        except Exception as error:
            if not self._cancel.is_set():
                self.request_abort()
                _log_failure(error)
        finally:
            stream.close()
            self.cleanup()
            if self._failure_reason:
                logging_setup.halo_log(
                    "realtime_failed",
                    mode="realtime",
                    reason=self._failure_reason,
                    http_status=None,
                )

    def complete(self) -> TranscriptionResult:
        with self._input_lock:
            self._finished.set()
        deadline = time.monotonic() + 6 + 3 * _RESPONSE_TIMEOUT
        while self._worker.is_alive() and not self._cancel.is_set() and time.monotonic() < deadline:
            self._worker.join(timeout=0.05)
        if self._worker.is_alive():
            self._fail_input("timeout")
            self.abort()
        if self._cancel.is_set() or self._result is None:
            raise RuntimeError("Live transcription failed")
        return self._result

    def chunk_metadata(self) -> list[ChunkMetadata]:
        return list(self._chunks)

    def request_abort(self) -> None:
        self._cancel.set()

    def invalidate(self, error: Exception) -> None:
        self._fail_input("audio_incomplete")

    def abort(self) -> None:
        self.request_abort()
        if self._worker is not threading.current_thread():
            self._worker.join(timeout=0.1)
            connection = self._connection
            if self._worker.is_alive() and connection is not None:
                # A stalled sendall cannot poll the cooperative cancellation flag.
                with suppress(OSError, AttributeError):
                    connection.socket.shutdown(socket.SHUT_RDWR)
            self._worker.join(timeout=1)

    def wait_closed(self) -> None:
        if self._worker is not threading.current_thread():
            self._worker.join()

    def cleanup(self) -> None:
        if self._cancel.is_set():
            with self._input_lock:
                while True:
                    try:
                        stale = self._blocks.get_nowait()
                    except queue.Empty:
                        break
                    self._queued_bytes -= stale[1].nbytes
