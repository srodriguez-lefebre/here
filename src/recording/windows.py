import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
from here.config.settings import get_settings
from here.recording.control import OpenedSource
from here.recording.isolated import WindowsRecordingHandle
from here.recording.journal import CaptureJournal, CaptureWriter
from here.recording.models import CaptureFailed, RecordedAudioSource, RecordingSession
from here.recording.shared import (
    safe_close_soundfile,
)
from loguru import logger

WINDOWS_CAPTURE_CHUNK = 1024


def _capture_windows_stream_to_file(
    stream: object,
    *,
    chunk: int,
    sample_rate: int,
    channels: int,
    writer: sf.SoundFile,
    stop_event: threading.Event,
    pause_event: threading.Event | None = None,
    errors: list[Exception],
    label: str,
    written_frames: list[int],
    start_time: float | None = None,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
    progress_sink: Callable[[str], None] | None = None,
) -> None:
    chunk_duration = chunk / sample_rate
    silence_chunk = np.zeros((chunk, channels), dtype=np.int16)
    next_deadline = start_time if start_time is not None else time.perf_counter()
    was_paused = False

    try:
        while True:
            if stop_event.is_set():
                break
            if pause_event is not None and pause_event.is_set():
                if not was_paused and isinstance(writer, CaptureWriter):
                    writer.checkpoint(live=True)
                    writer.journal.event("paused", source=label, frames=written_frames[0])
                was_paused = True
                get_read_available = getattr(stream, "get_read_available", None)
                try:
                    available = (
                        max(0, int(get_read_available())) if callable(get_read_available) else 0
                    )
                    if available > 0:
                        stream.read(min(chunk, available), exception_on_overflow=False)
                    if progress_sink is not None:
                        progress_sink(label)
                except Exception as exc:
                    errors.append(exc)
                    stop_event.set()
                    break
                if stop_event.wait(0.01):
                    break
                continue

            now = time.perf_counter()
            if was_paused:
                next_deadline = now
                was_paused = False
                if isinstance(writer, CaptureWriter):
                    writer.journal.event("resumed", source=label, frames=written_frames[0])
            if stop_event.is_set() and now < next_deadline:
                break

            if now + chunk_duration < next_deadline:
                time.sleep(min(next_deadline - now, 0.01))
                continue

            frames = silence_chunk.copy()
            try:
                gap_start = next_deadline
                inserted = 0
                while now >= next_deadline + chunk_duration:
                    if stop_event.is_set() or (pause_event is not None and pause_event.is_set()):
                        break
                    writer.write(silence_chunk)
                    inserted += chunk
                    written_frames[0] += chunk
                    if block_sink is not None:
                        block_sink(label, silence_chunk, sample_rate, channels)
                    if progress_sink is not None:
                        progress_sink(label)
                    next_deadline += chunk_duration
                if inserted and isinstance(writer, CaptureWriter):
                    writer.checkpoint(live=True)
                    writer.journal.event(
                        "scheduling_gap",
                        source=label,
                        gap_seconds=max(0, now - gap_start),
                        inserted_silence_frames=inserted,
                        omitted_seconds=max(0, now - next_deadline),
                    )
                if stop_event.is_set() or (pause_event is not None and pause_event.is_set()):
                    continue
                available = 0
                get_read_available = getattr(stream, "get_read_available", None)
                if callable(get_read_available):
                    available = max(0, int(get_read_available()))

                if available > 0:
                    target_read_frames = min(chunk, available)
                    data = stream.read(target_read_frames, exception_on_overflow=False)
                    audio = np.frombuffer(data, dtype=np.int16)
                    usable_samples = (audio.size // channels) * channels
                    if usable_samples > 0:
                        reshaped = audio[:usable_samples].reshape(-1, channels)
                        frames_written = min(chunk, int(reshaped.shape[0]))
                        frames[:frames_written] = reshaped[:frames_written]

                writer.write(frames)
                written_frames[0] += chunk
                if block_sink is not None:
                    block_sink(label, frames, sample_rate, channels)
                if progress_sink is not None:
                    progress_sink(label)
            except Exception as exc:
                errors.append(exc)
                logger.error("Failed to read {label}: {exc}", label=label, exc=exc)
                stop_event.set()
                break

            next_deadline += chunk_duration
    except Exception as exc:
        errors.append(exc)
        stop_event.set()
    finally:
        if isinstance(writer, CaptureWriter):
            try:
                writer.close()
            except Exception as exc:
                errors.append(exc)
                stop_event.set()


class _ThreadedWindowsRecording:
    """Hardware worker used only inside the owned helper (or injected backend tests)."""

    def __init__(
        self,
        mode: str,
        *,
        block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
        progress_sink: Callable[[str], None] | None = None,
        microphone_device_id: int | None = None,
        system_device_id: int | None = None,
        sessions_root: Path | None = None,
        journal: CaptureJournal | None = None,
    ) -> None:
        self._journal = journal
        self.opened_sources = ()
        self._sessions_root = sessions_root
        self._mode = mode
        self._block_sink = block_sink
        self._progress_sink = progress_sink
        self._microphone_device_id = microphone_device_id
        self._system_device_id = system_device_id
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ready_event = threading.Event()
        self._done_event = threading.Event()
        self._result: RecordingSession | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="here-windows-capture")
        self._thread.start()
        if not self._ready_event.wait(10):
            self._stop_event.set()
            self._thread.join()
            raise TimeoutError("Timed out while opening Windows audio devices")
        if self._error is not None:
            if isinstance(self._error, CaptureFailed):
                raise self._error
            raise RuntimeError("Failed to start Windows audio capture") from self._error

    def _run(self) -> None:
        try:
            self._result = _record_windows_controlled(
                self._mode,
                stop_event=self._stop_event,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                ready_event=self._ready_event,
                block_sink=self._block_sink,
                progress_sink=self._progress_sink,
                microphone_device_id=self._microphone_device_id,
                system_device_id=self._system_device_id,
                sessions_root=self._sessions_root,
                journal=self._journal,
                opened_sink=lambda sources: setattr(self, "opened_sources", sources),
            )
            if self._cancel_event.is_set() and self._result is not None:
                self._result.cleanup()
                self._result = None
        except BaseException as exc:
            if self._cancel_event.is_set() and isinstance(exc, CaptureFailed):
                exc.session.cleanup()
            self._error = exc
        finally:
            self._ready_event.set()
            self._done_event.set()

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def stop(self) -> None:
        self._stop_event.set()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._stop_event.set()

    def wait(self, timeout: float | None = None) -> RecordingSession:
        if not self._done_event.wait(timeout):
            raise TimeoutError("Timed out waiting for audio capture to stop")
        self._thread.join()
        if self._cancel_event.is_set():
            result = self._result
            if result is not None:
                result.cleanup()
                self._result = None
            if isinstance(self._error, CaptureFailed):
                self._error.session.cleanup()
            raise RuntimeError("Windows audio capture was cancelled")
        if self._error is not None:
            if isinstance(self._error, CaptureFailed):
                raise self._error
            raise RuntimeError("Windows audio capture failed") from self._error
        if self._result is None:
            raise RuntimeError("Windows audio capture produced no result")
        return self._result


def _safe_close_stream(stream: object | None) -> None:
    if stream is None:
        return

    try:
        stream.stop_stream()
    except Exception:
        pass

    try:
        stream.close()
    except Exception:
        pass


def _get_default_windows_input_device() -> dict[str, object]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            return p.get_default_input_device_info()
        except Exception as exc:
            raise RuntimeError(
                "No default microphone input device is available in Windows audio settings."
            ) from exc
    finally:
        p.terminate()


def _get_default_windows_loopback_device() -> dict[str, object]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            return p.get_default_wasapi_loopback()
        except Exception as exc:
            raise RuntimeError(
                "No default WASAPI loopback device is available. "
                "Check the active Windows playback device."
            ) from exc
    finally:
        p.terminate()


def _get_windows_device_by_index(index: int) -> dict[str, object]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            return p.get_device_info_by_index(index)
        except Exception as exc:
            raise RuntimeError(f"Windows audio device {index} is not available.") from exc
    finally:
        p.terminate()


def _open_windows_input_stream(
    p: object,
    pyaudio: object,
    device: dict[str, object],
    chunk: int,
) -> tuple[object, int, int]:
    channels = int(device["maxInputChannels"])
    if channels <= 0:
        raise RuntimeError(f"Device has no input channels: {device['name']}")

    sample_rate = int(float(device["defaultSampleRate"]))
    stream = p.open(
        format=pyaudio.paInt16,
        channels=channels,
        rate=sample_rate,
        input=True,
        input_device_index=int(device["index"]),
        frames_per_buffer=chunk,
    )
    return stream, sample_rate, channels


def _record_windows_controlled(
    mode: str,
    *,
    stop_event: threading.Event,
    pause_event: threading.Event,
    cancel_event: threading.Event,
    ready_event: threading.Event,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
    microphone_device_id: int | None = None,
    system_device_id: int | None = None,
    sessions_root: Path | None = None,
    journal: CaptureJournal | None = None,
    opened_sink=None,
    progress_sink: Callable[[str], None] | None = None,
) -> RecordingSession:
    import pyaudiowpatch as pyaudio

    if mode not in {"both", "microphone", "system_audio"}:
        raise ValueError(f"Unsupported capture mode: {mode}")

    journal = journal or CaptureJournal.create(sessions_root or get_settings().TRANSCRIPTIONS_DIR)
    p = pyaudio.PyAudio()
    streams: list[object] = []
    writers: list[sf.SoundFile] = []
    paths: list[Path] = []
    threads: list[threading.Thread] = []
    errors: list[Exception] = []
    captured: list[tuple[str, dict[str, object], int, int, list[int], Path]] = []
    try:
        devices: list[tuple[str, dict[str, object]]] = []
        if mode in {"both", "microphone"}:
            mic = (
                _get_windows_device_by_index(microphone_device_id)
                if microphone_device_id is not None
                else _get_default_windows_input_device()
            )
            devices.append(("microphone", mic))
        if mode in {"both", "system_audio"}:
            system = (
                _get_windows_device_by_index(system_device_id)
                if system_device_id is not None
                else _get_default_windows_loopback_device()
            )
            devices.append(("system audio", system))

        start_time = time.perf_counter() + (0.1 if len(devices) > 1 else 0.05)
        for label, device in devices:
            logger.info("Using {label} device: {name}", label=label, name=device["name"])
            stream, sample_rate, channels = _open_windows_input_stream(
                p, pyaudio, device, WINDOWS_CAPTURE_CHUNK
            )
            writer = journal.open_writer(
                label=label,
                sample_rate=sample_rate,
                channels=channels,
                device_name=str(device["name"]),
            )
            path = writer.path
            written_frames = [0]
            streams.append(stream)
            writers.append(writer)
            paths.append(path)
            captured.append((label, device, sample_rate, channels, written_frames, path))
            threads.append(
                threading.Thread(
                    target=_capture_windows_stream_to_file,
                    kwargs={
                        "stream": stream,
                        "chunk": WINDOWS_CAPTURE_CHUNK,
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "writer": writer,
                        "stop_event": stop_event,
                        "pause_event": pause_event,
                        "errors": errors,
                        "label": label,
                        "written_frames": written_frames,
                        "start_time": start_time,
                        "block_sink": block_sink,
                        "progress_sink": progress_sink,
                    },
                    daemon=True,
                )
            )

        for thread in threads:
            thread.start()
        if opened_sink is not None:
            opened_sink(
                tuple(
                    OpenedSource(
                        label,
                        str(device["name"]),
                        int(device["index"]) if "index" in device else None,
                        rate,
                        channels,
                    )
                    for label, device, rate, channels, _, _ in captured
                )
            )
        ready_event.set()
        stop_event.wait()
        for thread in threads:
            thread.join()
    except Exception as exc:
        errors.append(exc)
    finally:
        stop_event.set()
        for thread in threads:
            if thread.is_alive():
                thread.join()
        for stream in streams:
            _safe_close_stream(stream)
        for writer in writers:
            try:
                writer.close()
            except Exception as exc:
                errors.append(exc)
                safe_close_soundfile(writer)
        try:
            p.terminate()
        except Exception as exc:
            errors.append(exc)

    if cancel_event.is_set():
        journal.discard()
        return RecordingSession(sources=[])
    missing = [label for label, _, _, _, frames, _ in captured if frames[0] <= 0]
    if missing and not errors:
        errors.append(RuntimeError(f"No audio captured from {', '.join(missing)}."))
    if errors and not captured:
        journal.finish(errors[0])
        raise errors[0]

    journal.finish(errors[0] if errors else None)
    session = RecordingSession(
        journal=journal,
        meeting_id=journal.document.capture_id,
        sources=[
            RecordedAudioSource(
                path=path,
                sample_rate=sample_rate,
                channels=channels,
                frames=frames[0],
                label=label,
                device_name=str(device["name"]),
            )
            for label, device, sample_rate, channels, frames, path in captured
        ],
    )
    if errors:
        raise CaptureFailed(session, errors[0]) from errors[0]
    return session


def start_windows_recording(
    mode: str = "both",
    *,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
    microphone_device_id: int | None = None,
    system_device_id: int | None = None,
    sessions_root: Path | None = None,
    offline_mode: str | None = None,
) -> WindowsRecordingHandle:
    """Start capture and return once the requested Windows streams are ready."""

    # Only offline captures require an extra journal policy. The in-process
    # capture adapter also implements the original default constructor.
    factory = (
        WindowsRecordingHandle
        if offline_mode is None
        else partial(WindowsRecordingHandle, offline_mode=offline_mode)
    )
    return factory(
        mode,
        block_sink=block_sink,
        microphone_device_id=microphone_device_id,
        system_device_id=system_device_id,
        sessions_root=sessions_root,
    )


def _record_windows_until_enter(
    mode: str,
    *,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
    microphone_device_id: int | None = None,
    system_device_id: int | None = None,
) -> RecordingSession:
    if microphone_device_id is None and system_device_id is None:
        handle = start_windows_recording(mode, block_sink=block_sink)
    else:
        handle = start_windows_recording(
            mode,
            block_sink=block_sink,
            microphone_device_id=microphone_device_id,
            system_device_id=system_device_id,
        )
    try:
        logger.info("Recording {mode}... Press Enter to stop.", mode=mode)
        input()
    except BaseException:
        handle.cancel()
        try:
            handle.wait()
        except RuntimeError:
            pass
        raise
    handle.stop()
    return handle.wait()


def _record_windows_device(
    label: str,
    device: dict[str, object],
    *,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
) -> RecordingSession:
    mode = "microphone" if label == "microphone" else "system_audio"
    selector = "microphone_device_id" if mode == "microphone" else "system_device_id"
    return _record_windows_until_enter(
        mode, block_sink=block_sink, **{selector: int(device["index"])}
    )


def record_mic_windows(
    *, block_sink: Callable[[str, np.ndarray, int, int], None] | None = None
) -> RecordingSession:
    return _record_windows_until_enter("microphone", block_sink=block_sink)


def record_os_windows(
    *, block_sink: Callable[[str, np.ndarray, int, int], None] | None = None
) -> RecordingSession:
    return _record_windows_until_enter("system_audio", block_sink=block_sink)


def record_both_windows(
    *, block_sink: Callable[[str, np.ndarray, int, int], None] | None = None
) -> RecordingSession:
    return _record_windows_until_enter("both", block_sink=block_sink)
