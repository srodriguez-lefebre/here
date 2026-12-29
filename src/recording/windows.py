import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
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


Swap = Callable[[], tuple[Any, int, int]]
SwitchQueue = queue.Queue[tuple[Swap, Future[None]]]
SwitchHandler = Callable[[int | None], Callable[[], None]]
MAX_INFLIGHT_SWITCHES_PER_SOURCE = 3


class _SwitchChannel:
    """Reserve in command order. Only the reader may install a prepared stream."""

    def __init__(self, label: str):
        self.pending: SwitchQueue = queue.Queue(maxsize=MAX_INFLIGHT_SWITCHES_PER_SOURCE)
        self.lock = threading.Lock()
        self.generation = 0
        self.inflight = 0
        # One consumer per source, with a reserved slot for the shutdown sentinel.
        self.retired: queue.Queue[tuple[Any, Any] | None] = queue.Queue(maxsize=4)
        self.closer = threading.Thread(
            target=self._close_retired, name=f"close-{label}", daemon=True
        )
        self.closer.start()

    def _close_retired(self) -> None:
        while (pair := self.retired.get()) is not None:
            stream, owner = pair
            _safe_close_stream(stream)
            try:
                owner.terminate()
            except Exception:
                logger.warning("Failed to release retired audio device")

    def reserve(self, switch: Callable[[int], None]) -> Callable[[], None]:
        with self.lock:
            if self.inflight >= MAX_INFLIGHT_SWITCHES_PER_SOURCE:
                raise RuntimeError(
                    "Ya hay demasiados cambios de dispositivo pendientes para este canal"
                )
            self.generation += 1
            generation = self.generation
            self.inflight += 1

        def run() -> None:
            try:
                switch(generation)
            finally:
                with self.lock:
                    self.inflight -= 1

        return run

    def check_current(self, generation: int) -> None:
        with self.lock:
            if generation != self.generation:
                raise RuntimeError("Device switch superseded by a newer selection")


def _adapt_audio_block(
    block: np.ndarray, src_rate: int, target_rate: int, target_channels: int, target_frames: int
) -> np.ndarray:
    """Map one source interval to the fixed WAV and live geometry."""
    frames, channels = block.shape
    if src_rate == target_rate and block.shape == (target_frames, target_channels):
        return block
    if not frames:
        return np.zeros((target_frames, target_channels), dtype=np.int16)
    if target_channels == 1 and channels > 1:
        block = block.mean(axis=1, dtype=np.float32, keepdims=True)
    elif channels > target_channels:
        block = block[:, :target_channels]
    elif channels < target_channels:
        block = np.pad(block, ((0, 0), (0, target_channels - channels)), mode="edge")

    if src_rate != target_rate:
        x = np.arange(frames, dtype=np.float32)
        positions = np.linspace(0, frames - 1, target_frames, dtype=np.float32)
        block = np.column_stack([np.interp(positions, x, channel) for channel in block.T]).astype(
            np.float32
        )
    elif frames < target_frames:
        block = np.pad(block, ((0, target_frames - frames), (0, 0)))
    elif frames > target_frames:
        block = block[:target_frames]
    if block.dtype == np.int16:
        return block
    return np.rint(block).clip(-32768, 32767).astype(np.int16)


def _capture_windows_stream_to_file(
    stream: Any,
    *,
    chunk: int,
    sample_rate: int,
    channels: int,
    writer: sf.SoundFile | CaptureWriter,
    stop_event: threading.Event,
    pause_event: threading.Event | None = None,
    errors: list[Exception],
    label: str,
    written_frames: list[int],
    start_time: float | None = None,
    block_sink: Callable[[str, np.ndarray, int, int], None] | None = None,
    progress_sink: Callable[[str], None] | None = None,
    installed_sink: Callable[[str], None] | None = None,
    switch_queue: SwitchQueue | None = None,
) -> None:
    src_rate, src_channels = sample_rate, channels
    remainder = 0
    chunk_duration = chunk / sample_rate
    silence_chunk = np.zeros((chunk, channels), dtype=np.int16)
    next_deadline = start_time if start_time is not None else time.perf_counter()
    was_paused = False

    try:
        if isinstance(writer, CaptureWriter):
            writer.start_reader()
        while True:
            if stop_event.is_set():
                break
            if switch_queue is not None:
                try:
                    install, reply = switch_queue.get_nowait()
                except queue.Empty:
                    pass
                else:
                    if progress_sink:
                        progress_sink(label)
                    try:
                        if not reply.set_running_or_notify_cancel():
                            continue
                        stream, src_rate, src_channels = install()
                        if installed_sink is not None:
                            installed_sink(label)
                    except Exception as exc:
                        reply.set_exception(exc)
                    else:
                        remainder = 0
                        reply.set_result(None)
                    finally:
                        if progress_sink:
                            progress_sink(label)
                    if stop_event.is_set():
                        break
            if pause_event is not None and pause_event.is_set():
                if not was_paused and isinstance(writer, CaptureWriter):
                    # The pause event publishes these header-backed frames before draining.
                    writer.checkpoint(live=True, publish=False)
                    writer.journal.event("paused", source=label, frames=written_frames[0])
                was_paused = True
                get_read_available = getattr(stream, "get_read_available", None)
                try:
                    available = (
                        max(0, int(get_read_available())) if callable(get_read_available) else 0
                    )
                    if available > 0:
                        stream.read(
                            min(max(chunk, src_rate // 50), available), exception_on_overflow=False
                        )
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
                    writer.journal.event(
                        "scheduling_gap",
                        _elapsed=written_frames[0] / sample_rate,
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

                # Carry the exact fractional frame debt, including silent intervals.
                needed, remainder = divmod(chunk * src_rate + remainder, sample_rate)
                if available > 0 and needed:
                    data = stream.read(min(needed, available), exception_on_overflow=False)
                    audio = np.frombuffer(data, dtype=np.int16)
                    count = min(needed, audio.size // src_channels)
                    block = audio[: count * src_channels].reshape(count, src_channels)
                    if count < needed:
                        block = np.pad(block, ((0, needed - count), (0, 0)))
                    frames = _adapt_audio_block(block, src_rate, sample_rate, channels, chunk)

                else:
                    frames = silence_chunk.copy()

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
        installed_sink: Callable[[str], None] | None = None,
        microphone_device_id: int | None = None,
        system_device_id: int | None = None,
        sessions_root: Path | None = None,
        journal: CaptureJournal | None = None,
    ) -> None:
        self._journal = journal
        self.opened_sources: tuple[OpenedSource, ...] = ()
        self._switches: dict[str, SwitchHandler] = {}
        self._sessions_root = sessions_root
        self._mode = mode
        self._block_sink = block_sink
        self._progress_sink = progress_sink
        self._installed_sink = installed_sink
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
                installed_sink=self._installed_sink,
                microphone_device_id=self._microphone_device_id,
                system_device_id=self._system_device_id,
                sessions_root=self._sessions_root,
                journal=self._journal,
                switches=self._switches,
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

    def prepare_switch(self, source: str, device_id: int | None) -> Callable[[], None]:
        if source not in self._switches:
            raise ValueError(f"Inactive audio source: {source}")
        return self._switches[source](device_id)

    def switch_device(self, source: str, device_id: int | None) -> tuple[OpenedSource, ...]:
        self.prepare_switch(source, device_id)()
        return self.opened_sources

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


def _safe_close_stream(stream: Any | None) -> None:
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


def _get_default_windows_input_device() -> dict[str, Any]:
    import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]

    p = pyaudio.PyAudio()
    try:
        try:
            return dict(p.get_default_input_device_info())
        except Exception as exc:
            raise RuntimeError(
                "No default microphone input device is available in Windows audio settings."
            ) from exc
    finally:
        p.terminate()


def _get_default_windows_loopback_device() -> dict[str, Any]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            return dict(p.get_default_wasapi_loopback())
        except Exception as exc:
            raise RuntimeError(
                "No default WASAPI loopback device is available. "
                "Check the active Windows playback device."
            ) from exc
    finally:
        p.terminate()


def _get_windows_device_by_index(index: int) -> dict[str, Any]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            return dict(p.get_device_info_by_index(index))
        except Exception as exc:
            raise RuntimeError(f"Windows audio device {index} is not available.") from exc
    finally:
        p.terminate()


def _validate_windows_device_for_source(source: str, device: dict[str, Any]) -> None:
    if source not in {"microphone", "system audio"}:
        raise ValueError(f"Unsupported audio source: {source}")
    if int(device.get("index", 0)) < 0:
        raise RuntimeError("Invalid input device index")
    if int(device["maxInputChannels"]) <= 0:
        raise RuntimeError("Device has no input channels")
    if not float(device["defaultSampleRate"]) > 0:
        raise RuntimeError("Invalid input device sample rate")
    if "isLoopbackDevice" in device and bool(device["isLoopbackDevice"]) != (
        source == "system audio"
    ):
        raise RuntimeError(f"Invalid device for {source}")


def _open_windows_input_stream(
    p: Any,
    pyaudio: Any,
    device: dict[str, Any],
    chunk: int,
) -> tuple[Any, int, int]:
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
    switches: dict[str, SwitchHandler] | None = None,
    opened_sink=None,
    progress_sink: Callable[[str], None] | None = None,
    installed_sink: Callable[[str], None] | None = None,
) -> RecordingSession:
    import pyaudiowpatch as pyaudio

    if mode not in {"both", "microphone", "system_audio"}:
        raise ValueError(f"Unsupported capture mode: {mode}")

    journal = journal or CaptureJournal.create(sessions_root or get_settings().TRANSCRIPTIONS_DIR)
    channels_by_label: dict[str, _SwitchChannel] = {}
    streams: dict[str, Any] = {}
    opened: dict[str, OpenedSource] = {}
    metadata_lock = threading.Lock()

    # Each replacement owns a separate PyAudio instance. Stopping the readers
    # can release their streams even while a driver is blocked in open().
    owners: dict[str, Any] = {}

    def reserve(label: str, channel: _SwitchChannel, device_id: int | None) -> Callable[[], None]:
        return channel.reserve(partial(switch, label, channel, device_id))

    def switch(label: str, channel: _SwitchChannel, device_id: int | None, generation: int) -> None:
        channel.check_current(generation)
        if stop_event.is_set():
            raise RuntimeError("Capture ended before device switch")
        owner = pyaudio.PyAudio()
        replacement = None
        installed = False
        try:
            if device_id is None:
                target = (
                    owner.get_default_input_device_info()
                    if label == "microphone"
                    else owner.get_default_wasapi_loopback()
                )
            else:
                target = owner.get_device_info_by_index(device_id)
            _validate_windows_device_for_source(label, target)
            replacement, rate, width = _open_windows_input_stream(
                owner, pyaudio, target, WINDOWS_CAPTURE_CHUNK
            )
            channel.check_current(generation)
            info = OpenedSource(label, str(target["name"]), int(target["index"]), rate, width)

            def install() -> tuple[Any, int, int]:
                nonlocal installed
                channel.check_current(generation)
                if channel.retired.qsize() >= channel.retired.maxsize - 1:
                    raise RuntimeError("Too many devices still closing")
                if stop_event.is_set():
                    raise RuntimeError("Capture ended before device switch")
                journal.event(
                    "device_switched",
                    source=label,
                    previous_device=opened[label].device_name,
                    device_name=info.device_name,
                    device_index=info.device_index,
                    device_sample_rate=rate,
                    device_channels=width,
                )
                channel.retired.put_nowait((streams[label], owners[label]))
                streams[label] = replacement
                owners[label] = owner
                installed = True
                with metadata_lock:
                    opened[label] = info
                    if opened_sink:
                        opened_sink(tuple(opened.values()))
                return replacement, rate, width

            reply: Future[None] = Future()
            channel.pending.put_nowait((install, reply))
            # Cancellation transfers cleanup to this thread only if the reader
            # has not claimed the stream yet.
            while not reply.done():
                if stop_event.wait(0.01):
                    if reply.cancel():
                        raise RuntimeError("Capture ended before device switch completed")
                    break
            reply.result()
        finally:
            if not installed:
                _safe_close_stream(replacement)
                owner.terminate()

    writers: list[sf.SoundFile] = []
    threads: list[threading.Thread] = []
    errors: list[Exception] = []
    captured: list[tuple[str, dict[str, Any], int, int, list[int], Path]] = []
    try:
        devices: list[tuple[str, dict[str, Any]]] = []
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

        for label, device in devices:
            _validate_windows_device_for_source(label, device)
        start_time = time.perf_counter() + (0.1 if len(devices) > 1 else 0.05)
        for label, device in devices:
            logger.info("Using {label} device: {name}", label=label, name=device["name"])
            owners[label] = pyaudio.PyAudio()
            stream, sample_rate, channels = _open_windows_input_stream(
                owners[label], pyaudio, device, WINDOWS_CAPTURE_CHUNK
            )
            streams[label] = stream
            opened[label] = OpenedSource(
                label,
                str(device["name"]),
                int(device["index"]) if "index" in device else None,
                sample_rate,
                channels,
            )
            pending = None
            if switches is not None:
                channel = channels_by_label[label] = _SwitchChannel(label)
                switches[label] = partial(reserve, label, channel)
                pending = channel.pending
            writer = journal.open_writer(
                label=label,
                sample_rate=sample_rate,
                channels=channels,
                device_name=str(device["name"]),
            )
            path = writer.path
            written_frames = [0]
            writers.append(writer)
            captured.append((label, device, sample_rate, channels, written_frames, path))
            threads.append(
                threading.Thread(
                    target=_capture_windows_stream_to_file,
                    kwargs={
                        "stream": stream,
                        "switch_queue": pending,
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
                        "installed_sink": installed_sink,
                    },
                    daemon=True,
                )
            )

        for thread in threads:
            thread.start()
        if opened_sink is not None:
            opened_sink(tuple(opened.values()))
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
        for channel in channels_by_label.values():
            channel.retired.put_nowait(None)
        for stream in streams.values():
            _safe_close_stream(stream)
        for owner in owners.values():
            try:
                owner.terminate()
            except Exception as exc:
                errors.append(exc)
        for writer in writers:
            try:
                writer.close()
            except Exception as exc:
                errors.append(exc)
                safe_close_soundfile(writer)
        for channel in channels_by_label.values():
            channel.closer.join(timeout=0.1)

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
    device: dict[str, Any],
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
