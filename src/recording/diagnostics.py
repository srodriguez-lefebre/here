from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass

import numpy as np
from here.recording.windows import (
    WINDOWS_CAPTURE_CHUNK,
    _get_default_windows_input_device,
    _get_default_windows_loopback_device,
    _get_windows_device_by_index,
    _open_windows_input_stream,
    _safe_close_stream,
)

SIGNAL_PEAK_THRESHOLD = 0.01


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    source: str
    name: str
    index: int
    sample_rate: int
    channels: int
    is_default: bool = False


@dataclass(frozen=True, slots=True)
class SignalTestResult:
    source: str
    device: AudioDeviceInfo
    duration_seconds: float
    peak: float
    rms: float
    has_signal: bool


def _ensure_windows_diagnostics() -> None:
    if sys.platform != "win32":
        raise RuntimeError("Audio diagnostics currently support Windows only.")


def _device_info(source: str, device: dict, is_default: bool = True) -> AudioDeviceInfo:
    return AudioDeviceInfo(
        source=source,
        name=str(device["name"]),
        index=int(device["index"]),
        sample_rate=int(float(device["defaultSampleRate"])),
        channels=int(device["maxInputChannels"]),
        is_default=is_default,
    )


def get_windows_audio_devices() -> list[AudioDeviceInfo]:
    _ensure_windows_diagnostics()
    return [
        _device_info("microphone", _get_default_windows_input_device()),
        _device_info("system audio", _get_default_windows_loopback_device()),
    ]


def list_windows_audio_devices() -> list[AudioDeviceInfo]:
    _ensure_windows_diagnostics()
    import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]

    p = pyaudio.PyAudio()
    try:
        devices: dict[tuple[str, int], AudioDeviceInfo] = {}
        try:
            host = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            if hasattr(p, "get_device_info_by_host_api_device_index"):
                candidates = (
                    p.get_device_info_by_host_api_device_index(host["index"], i)
                    for i in range(host["deviceCount"])
                )
            else:
                candidates = (
                    d
                    for i in range(p.get_device_count())
                    if (d := p.get_device_info_by_index(i))["hostApi"] == host["index"]
                )
            inputs = [
                d for d in candidates if d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice")
            ]
        except (OSError, AttributeError, KeyError, RuntimeError, ValueError):
            inputs = []
        if inputs:
            default = host.get("defaultInputDevice")
            if not any(d["index"] == default for d in inputs):
                try:
                    name = p.get_default_input_device_info()["name"]
                    default = next((d["index"] for d in inputs if d["name"] == name), None)
                except (OSError, AttributeError, RuntimeError):
                    pass
            for d in inputs:
                devices["microphone", d["index"]] = _device_info(
                    "microphone", d, d["index"] == default
                )
        else:
            try:
                mic = p.get_default_input_device_info()
                if mic["maxInputChannels"] > 0 and not mic.get("isLoopbackDevice"):
                    devices["microphone", mic["index"]] = _device_info("microphone", mic)
            except (OSError, AttributeError, RuntimeError):
                pass

        try:
            loopback = p.get_default_wasapi_loopback()
        except Exception:
            loopback = None
        try:
            outputs = list(p.get_loopback_device_info_generator())
        except Exception:
            outputs = []
        if loopback:
            outputs.append(loopback)
        for d in outputs:
            devices["system audio", d["index"]] = _device_info(
                "system audio", d, loopback is not None and d["index"] == loopback["index"]
            )
        return sorted(
            devices.values(),
            key=lambda item: (item.source, not item.is_default, item.name.casefold(), item.index),
        )
    finally:
        p.terminate()


def _get_windows_device_for_source(source: str) -> dict[str, object]:
    if source == "microphone":
        return _get_default_windows_input_device()
    if source == "system audio":
        return _get_default_windows_loopback_device()
    raise ValueError(f"Unsupported diagnostic source: {source}")


def test_windows_audio_signal(
    source: str,
    *,
    duration_seconds: float = 3.0,
    device_id: int | None = None,
) -> SignalTestResult:
    _ensure_windows_diagnostics()

    import pyaudiowpatch as pyaudio

    if source not in {"microphone", "system audio"}:
        raise ValueError(f"Unsupported diagnostic source: {source}")
    device = (
        _get_windows_device_for_source(source)
        if device_id is None
        else _get_windows_device_by_index(device_id)
    )
    device_info = _device_info(source, device, device_id is None)
    if device_info.channels <= 0:
        raise RuntimeError(f"Device has no input channels: {device_info.name}")
    duration_seconds = max(0.1, duration_seconds)
    chunk = WINDOWS_CAPTURE_CHUNK
    p = pyaudio.PyAudio()
    stream = None
    samples: list[np.ndarray] = []

    try:
        stream, sample_rate, channels = _open_windows_input_stream(p, pyaudio, device, chunk)
        chunks_to_read = max(1, int(math.ceil(duration_seconds * sample_rate / chunk)))
        for _ in range(chunks_to_read):
            data = stream.read(chunk, exception_on_overflow=False)
            audio = np.frombuffer(data, dtype=np.int16)
            usable_samples = (audio.size // channels) * channels
            if usable_samples > 0:
                samples.append(audio[:usable_samples].astype(np.float32) / 32768.0)
            time.sleep(chunk / sample_rate)
    finally:
        _safe_close_stream(stream)
        p.terminate()

    if samples:
        combined = np.concatenate(samples)
        peak = float(np.max(np.abs(combined))) if combined.size else 0.0
        rms = (
            float(np.sqrt(np.mean(np.square(combined), dtype=np.float32))) if combined.size else 0.0
        )
    else:
        peak = 0.0
        rms = 0.0

    return SignalTestResult(
        source=source,
        device=device_info,
        duration_seconds=duration_seconds,
        peak=peak,
        rms=rms,
        has_signal=peak >= SIGNAL_PEAK_THRESHOLD,
    )
