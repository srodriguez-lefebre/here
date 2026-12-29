"""The loss of live PCM must not stop per-source silence detection."""

from base64 import b64encode
from itertools import count
from queue import Queue
from types import SimpleNamespace

import pytest
from here.application import (
    ApplicationEvent,
    ApplicationState,
    EventKind,
    HereApplicationController,
    StartRequest,
)
from here.recording.isolated import WindowsRecordingHandle
from here.ui.silence_alert import MIC, SYSTEM, SilenceMonitor
from test_application_controller import FakeLive, FakeProcessor, wait_for_state
from test_isolated_capture import wait_for


class _Helper:
    error = None
    dropped = False
    tick: dict | None = None
    polls = 0

    def __init__(self):
        self.messages: Queue[dict] = Queue()
        self.reader = SimpleNamespace(join=lambda: None)
        self.process: SimpleNamespace = SimpleNamespace(
            returncode=None, poll=lambda: self.process.returncode
        )

    def get(self, kind):
        if kind == "ready":
            return {"sources": []}
        if kind == "tick":
            self.polls += 1
            return self.tick
        if kind == "result":
            return {"value": self.tick}

    def send(self, message):
        if message["command"] == "stop":
            self.process.returncode = 0

    def close(self):
        self.process.returncode = 0


def _recording(tmp_path):
    helper = _Helper()
    invalidated = []
    levels: Queue[ApplicationEvent] = Queue()

    class Live(FakeLive):
        def invalidate(self, error):
            invalidated.append(error)

    def capture(request, sink):
        return WindowsRecordingHandle(
            sessions_root=request.output_dir,
            block_sink=sink,
            helper_factory=lambda *_: helper,
        )

    live = Live()
    processor = FakeProcessor(tmp_path / "session")
    processor.release.set()
    core = HereApplicationController(
        capture_factory=capture,
        live_factory=lambda *_: live,  # type: ignore[arg-type]
        processor=processor,  # type: ignore[arg-type]
        # Every invocation would pass the throttle if a cached tick were replayed.
        monotonic=count(1).__next__,
    )
    core.subscribe(lambda e: levels.put(e) if e.kind is EventKind.AUDIO_LEVEL else None)
    return core, helper, live, processor, invalidated, levels


@pytest.mark.parametrize(("rate", "blocks"), [(48000, 9), (44100, 30)])
def test_pcm_catchup_never_repeats_levels_already_metered_by_tick(tmp_path, rate, blocks):
    core, helper, live, _, invalidated, levels = _recording(tmp_path)
    frames = blocks * 1024
    core.start(StartRequest(output_dir=tmp_path))
    try:
        wait_for_state(core, ApplicationState.RECORDING, timeout=5)
        handle = core._capture
        assert isinstance(handle, WindowsRecordingHandle)
        helper.tick = {
            "levels": {MIC: [0.5, 0.5]},
            "counts": {MIC: frames},
            "recorded_seconds": {MIC: frames / rate},
        }
        assert levels.get(timeout=2).audio_level.peak == 0.5
        for i in range(blocks + 1):
            sample = 16384 if i < blocks else 8192
            helper.messages.put(
                {
                    "label": MIC,
                    "rate": rate,
                    "channels": 1,
                    "offset": i * 1024,
                    "pcm": b64encode(sample.to_bytes(2, "little") * 1024).decode("ascii"),
                }
            )
        helper.tick = {"counts": {MIC: frames + 1024}}
        assert levels.get(timeout=2).audio_level.peak == 0.25
    finally:
        core.stop()
        result = core.wait_until_terminal(5)
    assert result.state is ApplicationState.COMPLETED
    assert handle.live_error is None and not invalidated
    assert len(live.blocks) == blocks + 1
    assert levels.empty()


@pytest.mark.parametrize("loss", ["parent", "child", "bad_offset", "no_pcm"])
def test_tick_levels_survive_pcm_loss_without_reviving_live_transcription(tmp_path, loss):
    core, helper, live, processor, invalidated, levels = _recording(tmp_path)
    now = 0
    monitor = SilenceMonitor(lambda: now)

    def tick(mic, system):
        helper.tick = {
            "levels": {MIC: list(mic), SYSTEM: list(system)},
            "counts": {MIC: 48000 * now, SYSTEM: 44100 * now},
            "recorded_seconds": {MIC: float(now), SYSTEM: float(now)},
            "live_dropped": loss == "child",
        }
        event = levels.get(timeout=2)
        measured = {item.source: (item.peak, item.rms) for item in event.source_levels}
        assert measured == {MIC: mic, SYSTEM: system}
        assert event.audio_level is not None and event.audio_level.source == "combined"
        assert event.audio_level.peak == max(mic[0], system[0])
        assert event.audio_level.rms == max(mic[1], system[1])
        monitor.record_levels(measured)
        assert core._recorded_duration() == now
        polls = helper.polls
        wait_for(lambda: helper.polls >= polls + 3)
        assert levels.empty(), "A cached tick must not renew the last signal"

    core.start(StartRequest(output_dir=tmp_path))
    try:
        wait_for_state(core, ApplicationState.RECORDING, timeout=5)
        monitor.update(core.snapshot)
        handle = core._capture
        assert isinstance(handle, WindowsRecordingHandle)
        if loss == "parent":
            helper.dropped = True
        elif loss == "bad_offset":
            helper.messages.put({"label": MIC, "channels": 1, "offset": 42})
            wait_for(lambda: handle.live_error)
        now = 61
        tick((0.0, 0.0), (0.0, 0.0))
        assert {alert.source for alert in monitor.active_alerts()} == {MIC, SYSTEM}
        now = 121
        tick((0.75, 0.125), (0.0, 0.0))
        assert [(a.source, a.tier) for a in monitor.active_alerts()] == [(SYSTEM, 2)]
        now = 182
        tick((0.0, 0.0), (0.5, 0.25))
        assert [(a.source, a.tier) for a in monitor.active_alerts()] == [(MIC, 1)]
    finally:
        core.stop()
        result = core.wait_until_terminal(5)
    assert result.state is ApplicationState.COMPLETED
    assert processor.called.is_set()
    assert handle.live_error is not None
    assert invalidated == [handle.live_error]
    assert not live.blocks
