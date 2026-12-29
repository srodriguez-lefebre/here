"""The loss of live PCM must not stop per-source silence detection."""

from base64 import b64encode
from dataclasses import asdict, replace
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
from here.recording.control import OpenedSource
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
        self.sources: tuple[OpenedSource, ...] = ()
        self.events: Queue[dict] = Queue()
        self.messages: Queue[dict] = Queue()
        self.reader = SimpleNamespace(join=lambda: None)
        self.process: SimpleNamespace = SimpleNamespace(
            returncode=None, poll=lambda: self.process.returncode
        )

    def get(self, kind):
        if kind == "ready":
            return {"sources": [asdict(source) for source in self.sources]}
        if kind == "tick":
            self.polls += 1
            return self.tick
        if kind == "result":
            return {"value": self.tick}

    def send(self, message):
        if message["command"] == "stop":
            self.process.returncode = 0
        elif message["command"] == "switch_device":
            mic, system = self.sources
            mic = replace(mic, device_name="Silent", device_index=message["device_id"])
            self.events.put(
                {
                    "kind": "switch_result",
                    "request_id": message["request_id"],
                    "source": message["source"],
                    "ok": True,
                    "generation": 1,
                    "sources": [asdict(mic), asdict(system)],
                }
            )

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


@pytest.mark.parametrize("overflow", ["parent", "child"])
def test_confirmed_switch_rejects_delayed_tick_for_that_channel_only(tmp_path, overflow):
    core, helper, _, _, _, levels = _recording(tmp_path)
    helper.sources = (
        OpenedSource(MIC, "Original", 1, 48000, 1),
        OpenedSource(SYSTEM, "Loopback", 2, 44100, 2),
    )
    helper.dropped = overflow == "parent"

    def tick(second, peak, generation):
        return {
            "counts": {MIC: 48000 * second},
            "recorded_seconds": {MIC: float(second)},
            "levels": {MIC: [peak, peak]},
            "level_generations": {MIC: generation},
            "live_dropped": overflow == "child",
        }

    core.start(StartRequest(output_dir=tmp_path))
    try:
        wait_for_state(core, ApplicationState.RECORDING, timeout=5)
        helper.tick = tick(1, 0.25, 0)
        assert levels.get(timeout=2).audio_level.peak == 0.25
        # The child took a snapshot before the switch but the pipe held it back.
        held = tick(2, 0.5, 0)
        held["levels"][SYSTEM] = [0.125, 0.125]
        held["level_generations"][SYSTEM] = 0
        held["counts"][SYSTEM] = 88200
        held["recorded_seconds"][SYSTEM] = 2.0
        assert core.switch_device(MIC, 3)[0].device_name == "Silent"
        helper.tick = held
        event = levels.get(timeout=2)
        assert [(s.source, s.peak) for s in event.source_levels] == [(SYSTEM, 0.125)]
        assert event.audio_level.peak == 0.125
        helper.tick = {
            **held,
            "level_generations": None,
            "counts": {MIC: 144000, SYSTEM: 132300},
            "recorded_seconds": {MIC: 3.0, SYSTEM: 3.0},
        }
        event = levels.get(timeout=2)
        assert [(s.source, s.peak) for s in event.source_levels] == [(SYSTEM, 0.125)]
        # Invalid tags cannot reserve even a much larger frame count.
        invalid_generations: tuple[object, ...] = (None, True, 1.0, "1", -1, [], {})
        for generation in invalid_generations:
            bad = tick(10, 0.5, generation)
            if generation is None:
                del bad["level_generations"]
            helper.tick = bad
            polls = helper.polls
            wait_for(lambda: helper.polls >= polls + 2)
            assert levels.empty() and core._captured_seconds[MIC] == 1.0
        # A newer pulse can precede its own switch_result.
        for second, peak, generation in [(2, 0.0, 1), (3, 0.75, 1), (4, 0.875, 2)]:
            helper.tick = tick(second, peak, generation)
            event = levels.get(timeout=2)
            assert [(s.source, s.peak, s.rms) for s in event.source_levels] == [(MIC, peak, peak)]
            assert event.audio_level.peak == peak
    finally:
        core.stop()
        result = core.wait_until_terminal(5)
    assert result.state is ApplicationState.COMPLETED


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("levels", None),
        ("levels", [0.25]),
        ("recorded_seconds", None),
        ("counts", "bad"),
        ("levels", [float("nan"), 0.1]),
        ("levels", [float("inf"), 0.1]),
        ("recorded_seconds", float("inf")),
        ("recorded_seconds", float("nan")),
        ("counts", 10**15),
        ("counts", 96000),
        ("counts", None),
        ("counts", -1),
        ("levels", [0.5, True]),
        ("levels", [1.1, 0.1]),
        ("counts", True),
        ("recorded_seconds", -1.0),
        ("recorded_seconds", True),
    ],
)
def test_invalid_tick_does_not_stop_capture_or_poison_channel_progress(tmp_path, field, invalid):
    core, helper, _, _, _, levels = _recording(tmp_path)
    core._transition(ApplicationState.RECORDING)
    helper.sources = (
        OpenedSource(MIC, "Original", 1, 48000, 1),
        OpenedSource(SYSTEM, "Loopback", 2, 44100, 2),
    )
    handle = WindowsRecordingHandle(sessions_root=tmp_path, helper_factory=lambda *_: helper)
    # The replacement mic runs at 96 kHz. The reader still writes a 48 kHz WAV.
    mic, system = handle.opened_sources
    handle.opened_sources = (replace(mic, sample_rate=96000), system)
    handle.on_levels = core._record_levels
    tick: dict = {
        "levels": {MIC: [0.25, 0.1], SYSTEM: [0.5, 0.25]},
        "counts": {MIC: 48000, SYSTEM: 44100},
        "recorded_seconds": {MIC: 1.0, SYSTEM: 1.0},
    }
    if invalid is not None:
        tick[field][MIC] = invalid
    elif field == "levels":
        tick[field] = None
    else:
        del tick[field]

    def publish(message):
        helper.tick = message
        polls = helper.polls
        wait_for(lambda: helper.polls >= polls + 2 or handle._done.is_set())
        assert not handle._done.is_set()

    try:
        publish(tick)
        assert MIC not in core._captured_seconds and MIC not in core._levels
        if invalid is not None:
            (other,) = levels.get_nowait().source_levels
            assert (other.source, other.peak, other.rms) == (SYSTEM, 0.5, 0.25)
        assert levels.empty()
        # The rejected microphone count must not suppress this legitimate first second.
        publish(
            {"levels": {MIC: [0.25, 0.1]}, "counts": {MIC: 48000}, "recorded_seconds": {MIC: 1.0}}
        )
        (recovered,) = levels.get_nowait().source_levels
        assert (recovered.source, recovered.peak, recovered.rms) == (MIC, 0.25, 0.1)
        assert core._recorded_duration() == 1.0
    finally:
        helper.tick = {"counts": {}}
        handle.stop()
        handle.wait(5)
    assert handle.live_error is None


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_controller_rejects_nonfinite_measurements_before_updating_state(tmp_path, invalid):
    core, _, _, _, _, levels = _recording(tmp_path)
    core._transition(ApplicationState.RECORDING)
    for peak, rms, seconds in [(invalid, 0.1, 1.0), (0.5, invalid, 1.0), (0.5, 0.1, invalid)]:
        core._record_levels({MIC: (peak, rms)}, {MIC: seconds})
        assert levels.empty() and not core._levels and not core._captured_seconds
    core._record_levels({MIC: (0.5, 0.1)}, {MIC: 1.0})
    assert levels.get_nowait().audio_level.peak == 0.5
    assert core._recorded_duration() == 1.0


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
