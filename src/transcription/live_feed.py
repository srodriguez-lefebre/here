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
from itertools import chain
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
_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
_TRANSCRIPT = "conversation.item.input_audio_transcription."
_BACKOFF = (0.5, 1.0, 2.0, 5.0)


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


class GentleGain:
    def __init__(self, target_rms: float = 0.08, max_gain: float = 4.5, floor: float = 0.004):
        self.target, self.limit, self.floor = target_rms, max_gain, floor
        self.gain = 1.5

    def process(self, mono: np.ndarray) -> np.ndarray:
        if not mono.size:
            return mono
        level = _rms(mono)
        previous = self.gain
        if level < self.floor:
            desired, speed = 1.5, 0.01
        else:
            desired = min(self.limit, self.target / level)
            speed = 0.25 if desired < previous else 0.06
        self.gain += speed * (desired - previous)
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
        self.blocks: queue.Queue[tuple[np.ndarray, int, int] | None] = queue.Queue(128)
        self.worker = threading.Thread(target=self.run, name="here-dictation", daemon=True)
        self.receiver: threading.Thread | None = None
        self.resolved = 0
        self._socket_lock = threading.Lock()
        self._socket: Any = None
        self.disabled = False

    def put(self, block: tuple[np.ndarray, int, int] | None) -> None:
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
        gain = GentleGain() if self.mic else None
        geometry = None
        pending = np.empty(0, np.float32)
        while not self.feed._stop.is_set():
            try:
                block = self.blocks.get(timeout=0.05)
            except queue.Empty:
                yield None
                continue
            if block is None:
                return
            mono, rate, channels = block
            if geometry != (rate, channels):
                converter = StreamingResampler(rate)
                geometry = rate, channels
            pending = np.concatenate((pending, converter.process(mono)))
            while pending.size >= _PACKET and not self.feed._stop.is_set():
                packet, pending = pending[:_PACKET], pending[_PACKET:]
                yield gain.process(packet) if gain else packet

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
            settings["noise_reduction"] = {"type": "near_field"}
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
        finished: set[str] = set()
        try:
            while not ended.is_set() and not self.feed._stop.is_set():
                try:
                    event = _receive(ws, 0.2)
                except TimeoutError:
                    continue  # Idle read poll. WebSocket ping/pong detects dead connections.
                kind = event["type"]
                if kind == "error":  # Only an empty commit survives _receive.
                    self.resolved += 1
                    continue
                if not kind.startswith(_TRANSCRIPT):
                    continue
                item = event["item_id"]
                if item in finished:
                    continue
                action = kind[len(_TRANSCRIPT) :]
                if action in {"completed", "failed"}:
                    finished.add(item)
                if action == "failed":
                    logging_setup.halo_log(
                        "realtime_turn_failed", mode="realtime", reason="api_error"
                    )
                self.feed.publish(self.label, item, action, event)
                if action in {"completed", "failed"}:
                    self.resolved += 1
        except Exception as exc:
            failures.append(exc)
        finally:
            ended.set()

    def stream(self, ws: Any, packets: Iterator[np.ndarray | None], pre: deque[np.ndarray]) -> None:
        ended = threading.Event()
        failures: list[Exception] = []
        receiver = threading.Thread(
            target=self.listen, args=(ws, ended, failures), name="here-dictation-recv", daemon=True
        )
        self.resolved = 0
        self.receiver = receiver
        receiver.start()
        opened = time.monotonic()
        last_commit = opened
        commits = 0
        silent = True
        sent = quiet = 0
        threshold = 0.006 if self.mic else 0.003
        try:
            while not self.feed._stop.is_set():
                if ended.is_set():
                    raise failures[0] if failures else ConnectionError()
                # A hard cap isn't a pause. Allow the last final to arrive before rotation.
                now = time.monotonic()
                if (
                    not sent
                    and silent
                    and now - opened >= 2700
                    and (self.resolved >= commits or now - last_commit >= 5)
                ):
                    return
                packet = next(packets, None)
                if packet is None:
                    continue
                audible = _rms(packet) >= threshold
                silent = not audible
                if not sent and not audible:
                    pre.append(packet)
                    continue
                quiet = 0 if audible else quiet + 1
                while pre:
                    self.append(ws, pre.popleft())
                    sent += 1
                self.append(ws, packet)
                sent += 1
                if (
                    sent >= 10
                    and quiet >= self.feed.pause_blocks
                    or sent * _PACKET >= self.feed.soft
                    and quiet >= 3
                    or sent * _PACKET >= self.feed.hard
                ):
                    ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                    last_commit = time.monotonic()
                    commits += 1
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
                    continue
                if _rms(packet) >= 0.0025:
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
            channel.put((mono, sample_rate, channels))

    def publish(self, label: str, item: str, action: str, event: dict) -> None:
        with self._text_lock:
            if self._stop.is_set():
                return
            key = label, item
            if action == "delta":
                if not event["delta"]:
                    return
                self.active_partials[key] = self.active_partials.get(key, "") + event["delta"]
                visible = "\n".join([*self.confirmed_lines, *self.active_partials.values()]).strip()
                if visible == self._visible:
                    return
            elif action in ("completed", "failed"):
                self.active_partials.pop(key, None)
                text = event.get("transcript", "").strip()
                if action == "failed" or not text:
                    return
                self.confirmed_lines.append(text)
                visible = "\n".join(self.confirmed_lines)
            else:
                return
            if visible:
                self._visible = visible
                if self.on_text:
                    with suppress(Exception):
                        self.on_text(visible, action == "completed")

    def clear_partials(self, label: str) -> None:
        with self._text_lock:
            for key in list(self.active_partials):
                if key[0] == label:
                    self.active_partials.pop(key)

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
