"""Hardware child. Only the fixed internal dispatcher imports this module."""

import base64
import queue
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from here.audio_helper import PCM_QUEUE_BLOCKS, _encode, _read


class _CaptureError(RuntimeError):
    def __init__(self, cause, journal):
        super().__init__(str(cause))
        self.stages = journal.stage_report()


def run():
    lock = threading.Lock()

    def emit(message):
        data = _encode(message)
        with lock:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    try:
        request = _read(sys.stdin.buffer)
        if request is None:
            raise ValueError("Missing audio request")
        action, parameters = request["action"], request["parameters"]
        value: object
        if action == "devices":
            from here.recording.diagnostics import (
                get_windows_audio_devices,
                list_windows_audio_devices,
            )

            devices = (
                list_windows_audio_devices if parameters.get("all") else get_windows_audio_devices
            )
            value = [asdict(item) for item in devices()]
        elif action == "signal":
            from here.recording.diagnostics import test_windows_audio_signal

            value = asdict(test_windows_audio_signal(**parameters))
        elif action == "capture":
            value = _capture(parameters, emit)
        else:
            raise ValueError("Unsupported internal audio action")
        emit({"kind": "result", "value": value})
        return 0
    except Exception as exc:
        stages = exc.stages if isinstance(exc, _CaptureError) else {}
        emit({"kind": "error", "message": str(exc)[:2000], **stages})
        return 1


def _capture(parameters, emit):
    from here.recording.journal import CaptureJournal
    from here.recording.levels import SourceLevels, accumulate, block_levels
    from here.recording.windows import _ThreadedWindowsRecording

    blocks: queue.Queue[tuple] = queue.Queue(maxsize=PCM_QUEUE_BLOCKS)
    ended = threading.Event()
    dropped = threading.Event()
    counts: dict[str, int] = {}
    recorded_seconds: dict[str, float] = {}
    levels: SourceLevels = {}
    level_generations: dict[str, int] = {}
    progress: dict[str, int] = {}
    count_lock = threading.Lock()

    def installed(label):
        # Only the reader knows the boundary between the last old block and
        # the first new one. The control thread may still be waiting for a reply.
        with count_lock:
            level_generations[label] = level_generations.get(label, 0) + 1
            levels.pop(label, None)

    def reader_progress(label):
        # Only the actual reader advances this after completing its IO, including
        # availability/drain calls while paused. The sender cannot vouch for it.
        with count_lock:
            progress[label] = progress.get(label, 0) + 1

    def sink(label, data, rate, channels):
        # Primary WAV/journal never waits for IPC or live processing.
        peak, rms = block_levels(data)
        with count_lock:
            offset = counts.get(label, 0)
            counts[label] = offset + len(data)
            recorded_seconds[label] = counts[label] / rate
            level_generations.setdefault(label, 0)
            accumulate(levels, label, peak, rms)
        if dropped.is_set():
            return
        try:
            blocks.put_nowait((label, data.copy(), rate, channels, offset))
        except queue.Full:
            dropped.set()

    def sender():
        while not ended.is_set() or not blocks.empty():
            try:
                label, data, rate, channels, offset = blocks.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                emit(
                    {
                        "kind": "block",
                        "label": label,
                        "rate": rate,
                        "channels": channels,
                        "offset": offset,
                        "pcm": base64.b64encode(data.tobytes()).decode("ascii"),
                    }
                )
            except Exception:
                dropped.set()
                return

    sender_thread = threading.Thread(target=sender, daemon=True)
    sender_thread.start()
    journal = CaptureJournal.load(
        Path(parameters.pop("sessions_root")), parameters.pop("capture_id")
    )
    result_lock = threading.Lock()
    try:
        handle = _ThreadedWindowsRecording(
            **parameters,
            block_sink=sink,
            progress_sink=reader_progress,
            installed_sink=installed,
            journal=journal,
        )
        emit({"kind": "ready", "sources": [asdict(item) for item in handle.opened_sources]})

        def switch_result(message, error=None):
            # Take the snapshot in emission order even when both readers switch at once.
            with result_lock:
                if not ended.is_set():
                    with count_lock:
                        generation = level_generations.get(message["source"], 0)
                    emit(
                        {
                            "kind": "switch_result",
                            "request_id": message["request_id"],
                            "source": message["source"],
                            "generation": generation,
                            "ok": error is None,
                            "sources": [asdict(item) for item in handle.opened_sources],
                            "error": error,
                        }
                    )

        def switch(message, run_switch):
            try:
                run_switch()
            except Exception as exc:
                switch_result(message, str(exc)[:500])
            else:
                switch_result(message)

        def commands():
            # Raw reads avoid a daemon owning BufferedReader's lock at interpreter exit
            # when a device fails spontaneously before the parent sends stop.
            raw = getattr(sys.stdin.buffer, "raw", sys.stdin.buffer)
            while (message := _read(raw)) is not None:
                command = message.get("command")
                if command == "switch_device":
                    # Reserve before spawning, so blocked opens cannot accumulate workers.
                    try:
                        run_switch = handle.prepare_switch(message["source"], message["device_id"])
                    except Exception as exc:
                        switch_result(message, str(exc)[:500])
                    else:
                        threading.Thread(
                            target=switch, args=(message, run_switch), daemon=True
                        ).start()
                    continue
                if command not in {"pause", "resume", "stop", "cancel"}:
                    handle.stop()
                    return
                getattr(handle, command)()
                if command in {"stop", "cancel"}:
                    return
            handle.stop()

        threading.Thread(target=commands, daemon=True).start()
        while not handle._done_event.wait(0.2):
            with count_lock:
                tick = {
                    "kind": "tick",
                    "counts": counts.copy(),
                    "progress": progress.copy(),
                    "recorded_seconds": recorded_seconds.copy(),
                    "levels": levels.copy(),
                    "level_generations": level_generations.copy(),
                    "live_dropped": dropped.is_set(),
                }
                levels.clear()
            emit(tick)
        # wait joins the actual reader/writer and all hardware cleanup.
        handle.wait()
    except Exception as exc:
        raise _CaptureError(exc, journal) from exc
    finally:
        with result_lock:
            ended.set()
        sender_thread.join()
    return {
        "counts": counts,
        "live_dropped": dropped.is_set(),
        **journal.stage_report(),
    }
