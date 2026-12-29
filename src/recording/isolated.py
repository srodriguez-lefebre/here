"""Parent-owned capture with finite hardware open/read/stop deadlines."""

import base64
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future

import numpy as np
from here.audio_helper import OwnedHelper
from here.config.settings import get_settings
from here.output.ownership import _job, retain_for_job
from here.recording.control import OpenedSource
from here.recording.journal import CaptureJournal
from here.recording.levels import SourceLevels
from here.recording.models import CaptureFailed, RecordingSession


def _meter_sample(
    pair: object, frames: object, elapsed: object, rate: int | None
) -> tuple[int, float, tuple[float, float]] | None:
    # The PCM WAV data chunk has a 32-bit byte count. Bound JSON integers
    # before doing any floating-point arithmetic on untrusted counters.
    if type(frames) is not int or not 0 < frames < 2**32:
        return None
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    # Closed intervals also reject NaN and infinities, without coercing booleans.
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in pair):
        return None
    if type(elapsed) is not int and type(elapsed) is not float:
        return None
    if rate is not None:
        if rate <= 0 or elapsed != frames / rate:
            return None
    elif not frames / 384000 <= elapsed <= frames / 8000:
        # Helpers without source descriptors must still report a plausible audio rate.
        return None
    return frames, elapsed, (pair[0], pair[1])


class WindowsRecordingHandle:
    @property
    def meeting_id(self) -> str:
        return str(self._journal.document.capture_id)

    def __init__(
        self,
        mode="both",
        *,
        block_sink=None,
        microphone_device_id=None,
        system_device_id=None,
        sessions_root=None,
        offline_mode=None,
        helper_factory=OwnedHelper,
        timeout=10.0,
    ):
        self.opened_sources: tuple[OpenedSource, ...] = ()
        self.on_sources_changed: Callable[[str, tuple[OpenedSource, ...]], None] | None = None
        self.on_levels: Callable[[SourceLevels, dict[str, float]], None] | None = None
        self._switch_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._last_applied: dict[str, int] = {}
        self._applied_generations: dict[str, int] = {}
        self._switch_id = 0
        self._switch_closed = False
        self._pending: dict[int, Future[tuple[OpenedSource, ...]]] = {}
        self.live_error = None
        self._error = None
        self._result: RecordingSession | None = None
        self._stop_at = None
        self._cancelled = False
        self._ready = threading.Event()
        self._done = threading.Event()
        self._scoped_owner = retain_for_job(self.close_ownership)
        self._journal = CaptureJournal.create(
            sessions_root or get_settings().TRANSCRIPTIONS_DIR,
            owned=True,
            offline_mode=offline_mode,
        )
        helper = None
        try:
            helper = helper_factory(
                "capture",
                {
                    "mode": mode,
                    "microphone_device_id": microphone_device_id,
                    "system_device_id": system_device_id,
                    "sessions_root": str(self._journal.root),
                    "capture_id": self._journal.document.capture_id,
                },
            )
            self._helper = helper
            self._thread = threading.Thread(
                target=self._run, args=(block_sink, timeout), name="here-capture-owner", daemon=True
            )
            self._thread.start()
        except BaseException as exc:
            try:
                if helper is not None:
                    helper.close()
            except Exception:
                exc.add_note("Capture helper cleanup also failed.")
            finally:
                self._journal.release_ownership()
            raise
        self._ready.wait()
        if self._error is not None:
            self._thread.join()
            if not self._scoped_owner:
                self.close_ownership()
            elif isinstance(self._error, CaptureFailed) and (scope := _job.get()) is not None:
                self._error._retain_startup_owner(self._journal, scope)
            raise self._error

    def close_ownership(self):
        """Close only after native closure and the enclosing application's outcome."""
        thread = getattr(self, "_thread", None)
        if thread is not None and thread.is_alive():
            self.stop()
            thread.join()
        journal = getattr(self, "_journal", None)
        if journal is not None:
            journal.release_ownership()

    def switch_device(
        self, source: str, device_id: int | None, *, timeout: float = 8.0
    ) -> tuple[OpenedSource, ...]:
        if source not in {"microphone", "system audio"}:
            raise ValueError(f"Unsupported audio source: {source}")
        response: Future[tuple[OpenedSource, ...]] = Future()
        # Preserve request order on the wire without serializing response waits.
        with self._send_lock:
            request_id = self._submit_switch(source, device_id, response)
        try:
            return response.result(timeout)
        except TimeoutError:
            # Resolve a reply racing the deadline under the same lock as delivery.
            with self._switch_lock:
                if response.done():
                    return response.result()
                self._pending.pop(request_id, None)
            raise TimeoutError("Timed out switching audio device") from None
        finally:
            with self._switch_lock:
                self._pending.pop(request_id, None)

    def _submit_switch(self, source, device_id, response):
        with self._switch_lock:
            if self._switch_closed or self._stop_at is not None:
                raise RuntimeError("Capture ended before device switch completed")
            if len(self._pending) >= 8:
                raise RuntimeError("Too many pending audio device switches")
            self._switch_id += 1
            request_id = self._switch_id
            self._pending[request_id] = response
        try:
            self._helper.send(
                {
                    "command": "switch_device",
                    "request_id": request_id,
                    "source": source,
                    "device_id": device_id,
                }
            )
        except Exception:
            with self._switch_lock:
                self._pending.pop(request_id, None)
            raise
        return request_id

    def _drain_switches(self):
        events = getattr(self._helper, "events", None)
        while events is not None:
            try:
                message = events.get_nowait()
            except queue.Empty:
                break
            with self._switch_lock:
                request_id = message["request_id"]
                source = message["source"]
                response = self._pending.get(request_id)
                if request_id <= self._last_applied.get(source, 0):
                    if response is not None and not response.done():
                        response.set_exception(RuntimeError("Device switch superseded"))
                    continue
                if message["ok"]:
                    # A timed-out request can still complete on the hardware.
                    # A reply only owns its own channel, never the sibling snapshot.
                    changed = next(
                        OpenedSource(**s) for s in message["sources"] if s["label"] == source
                    )
                    self.opened_sources = tuple(
                        changed if item.label == source else item for item in self.opened_sources
                    )
                    self._last_applied[source] = request_id
                    generation = message.get("generation")
                    if type(generation) is int and generation >= 0:
                        self._applied_generations[source] = max(
                            generation, self._applied_generations.get(source, 0)
                        )
                    if response is not None:
                        response.set_result(self.opened_sources)
                elif response is not None:
                    response.set_exception(RuntimeError(message["error"]))
            # Never enter the controller while holding the capture lock.
            if message["ok"] and response is None and self.on_sources_changed is not None:
                self.on_sources_changed(message["source"], self.opened_sources)

    def _run(self, sink, timeout):
        helper = self._helper
        received: dict[str, int] = {}
        wav_rates: dict[str, int] = {}
        last_counts: dict[str, int] = {}
        last_received: dict[str, int] = {}
        consumed = threading.Event()

        def meter(tick: dict) -> None:
            if (helper.dropped or tick.get("live_dropped") is True) and self.live_error is None:
                self.live_error = RuntimeError(
                    "Live audio IPC incomplete; offline fallback required"
                )
            if self.on_levels is None:
                return
            samples = tick.get("levels")
            counts = tick.get("counts")
            times = tick.get("recorded_seconds")
            if not (
                isinstance(samples, dict) and isinstance(counts, dict) and isinstance(times, dict)
            ):
                return
            levels: SourceLevels = {}
            seconds = {}
            generations = tick.get("level_generations")
            if not isinstance(generations, dict):
                generations = {}
            for label in wav_rates or ("microphone", "system audio"):
                # Legacy untagged ticks belong to the initial device. A newer
                # reader can deliver its first pulse before its switch reply.
                generation = generations.get(label, 0)
                applied = self._applied_generations.get(label, 0)
                if type(generation) is not int or generation < applied:
                    continue
                sample = _meter_sample(
                    samples.get(label), counts.get(label), times.get(label), wav_rates.get(label)
                )
                if sample is None:
                    continue
                frames, elapsed, pair = sample
                if frames <= last_counts.get(label, 0):
                    continue  # The owner polls the same tick until the next interval.
                last_counts[label] = frames
                delivered = received.get(label, 0)
                stalled = delivered == last_received.get(label, 0) and delivered < frames
                last_received[label] = delivered
                if self.live_error is not None or stalled:
                    levels[label] = pair
                    seconds[label] = elapsed
            if levels:
                self.on_levels(levels, seconds)

        def consume():
            while not consumed.is_set() or not helper.messages.empty():
                try:
                    block = helper.messages.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    if self.live_error is not None:
                        continue
                    label, channels = block["label"], block["channels"]
                    if block["offset"] != received.get(label, 0):
                        raise RuntimeError(
                            "Live audio IPC omitted frames; offline fallback required"
                        )
                    data = np.frombuffer(
                        base64.b64decode(block["pcm"], validate=True), dtype=np.int16
                    ).reshape(-1, channels)
                    if sink is not None:
                        sink(label, data, block["rate"], channels)
                    received[label] = block["offset"] + len(data)
                except Exception as exc:
                    self.live_error = exc

        consumer = None
        deadline = time.monotonic() + timeout
        last_progress: dict[str, int] = {}
        progressed: dict[str, float] = {}
        try:
            consumer = threading.Thread(target=consume, name="here-capture-live", daemon=True)
            consumer.start()
            while helper.process.poll() is None:
                now = time.monotonic()
                if helper.error is not None:
                    raise helper.error
                if not self._ready.is_set():
                    if ready := helper.get("ready"):
                        self.opened_sources = tuple(
                            OpenedSource(**item) for item in ready["sources"]
                        )
                        # Hot swaps change the device rate, not the WAV clock.
                        wav_rates = {item.label: item.sample_rate for item in self.opened_sources}
                        progressed = {item.label: now for item in self.opened_sources}
                        self._ready.set()
                    elif now >= deadline:
                        raise TimeoutError("Timed out while opening Windows audio devices")
                else:
                    self._drain_switches()
                    tick = helper.get("tick")
                    if not isinstance(tick, dict):
                        tick = {}
                    meter(tick)
                    progress = tick.get("progress")
                    if not isinstance(progress, dict):
                        progress = {}
                    for label in progressed:
                        value = progress.get(label)
                        # Missing, cached or older ticks cannot renew a reader's lease.
                        if type(value) is int and value > last_progress.get(label, 0):
                            last_progress[label] = value
                            progressed[label] = now
                        elif self._stop_at is None and now - progressed[label] > timeout:
                            raise TimeoutError("Windows audio reader stopped responding")
                if self._stop_at is not None and now - self._stop_at >= timeout:
                    raise TimeoutError("Timed out closing Windows audio devices")
                time.sleep(0.01)
            helper.reader.join()
            self._drain_switches()
            if error := helper.get("error"):
                raise RuntimeError(error["message"])
            if helper.get("result") is None or helper.process.returncode:
                raise RuntimeError("Windows audio helper ended unexpectedly")
        except Exception as exc:
            self._error = exc
        finally:
            with self._switch_lock:
                self._switch_closed = True
                for response in self._pending.values():
                    if not response.done():
                        response.set_exception(
                            RuntimeError("Capture ended before device switch completed")
                        )
                self._pending.clear()
            helper.close()
            consumed.set()
            if consumer is not None and consumer.ident is not None:
                consumer.join()  # Callback ownership cannot be abandoned on a UI timer.
            result = helper.get("result")
            final = result["value"] if result else {}
            if helper.dropped or final.get("live_dropped") or final.get("counts", {}) != received:
                self.live_error = RuntimeError(
                    "Live audio IPC incomplete; offline fallback required"
                )
            try:
                stages = final if result else helper.get("error") or {}
                journal = CaptureJournal.load(
                    self._journal.root,
                    self._journal.document.capture_id,
                    protected_stages=stages.get("protected_stages", ()),
                    pending_stage=stages.get("pending_stage"),
                )
                if self._cancelled:
                    journal.discard()
                    self._error = RuntimeError("Windows audio capture was cancelled")
                else:
                    # The child owns the original device exception in durable storage.
                    # IPC wraps it for transport; don't append that wrapper as a new cause.
                    # Parent-only timeout/death failures still finalize unfinished journals.
                    if self._error is not None and journal.document.state != "interrupted":
                        journal.finish(self._error)
                    self._result = journal.recording_session()
                    if self._error is not None and self._result.sources:
                        self._error = CaptureFailed(self._result, self._error)
            except Exception as exc:
                if self._error is None:
                    self._error = exc
            self._ready.set()
            self._done.set()

    def pause(self):
        self._helper.send({"command": "pause"})

    def resume(self):
        self._helper.send({"command": "resume"})

    def stop(self):
        if self._stop_at is None:
            self._stop_at = time.monotonic()
            self._helper.send({"command": "stop"})

    def cancel(self):
        # Parent removes only its owned journal after actual child closure.
        self._cancelled = True
        self.stop()

    def wait(self, timeout: float | None = None) -> RecordingSession:
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("Timed out waiting for audio capture to stop")
        if not self._scoped_owner:
            self.close_ownership()
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError("Windows audio capture produced no result")
        return self._result
