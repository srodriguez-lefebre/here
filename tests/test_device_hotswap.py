import queue
import sys
import threading
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from itertools import count
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import test_isolated_capture as isolated
from here.application import (
    ApplicationState,
    EventKind,
    HereApplicationController,
    InvalidApplicationCommand,
    StartRequest,
)
from here.application.contracts import LivePipeline
from here.application.diagnostics import AudioDiagnosticsService
from here.application.models import ApplicationEvent
from here.application.processing import SessionProcessor
from here.recording import diagnostics, windows
from here.recording.control import OpenedSource
from here.recording.isolated import WindowsRecordingHandle
from here.recording.reservation import audio_reservation
from test_application_controller import FakeCapture, FakeLive, FakeProcessor, wait_for_state

MIC = "microphone"
SYS = "system audio"


def test_all_wasapi_devices(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="Windows"):
        diagnostics.list_windows_audio_devices()
    monkeypatch.setattr(sys, "platform", "win32")
    devices = [
        dict(
            name=name,
            index=i,
            defaultSampleRate=48000,
            maxInputChannels=int(i != 6),
            hostApi=1 if i != 7 else 2,
            isLoopbackDevice=3 <= i <= 5,
        )
        for i, name in enumerate(["b", "Z", "A", "Y", "c", "B", "output", "other host"])
    ]
    closed = threading.Event()
    audio = SimpleNamespace(
        get_host_api_info_by_type=lambda api: dict(index=1, deviceCount=7, defaultInputDevice=1),
        get_device_count=lambda: len(devices),
        get_device_info_by_index=devices.__getitem__,
        get_device_info_by_host_api_device_index=lambda host, i: devices[i],
        get_default_input_device_info=lambda: devices[1],
        get_default_wasapi_loopback=lambda: devices[3],
        get_loopback_device_info_generator=lambda: iter(devices[3:6] + [devices[3]]),
        terminate=closed.set,
    )
    monkeypatch.setitem(
        sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=lambda: audio, paWASAPI=13)
    )
    listed = diagnostics.list_windows_audio_devices()
    assert closed.is_set()
    assert [(d.source, d.index, d.is_default) for d in listed] == [
        (MIC, 1, True),
        (MIC, 2, False),
        (MIC, 0, False),
        (SYS, 3, True),
        (SYS, 5, False),
        (SYS, 4, False),
    ]


def test_read_only_enumeration_during_capture():
    calls = []

    def factory(action, params):
        def result(timeout):
            calls.append((action, params, timeout))
            return []

        return SimpleNamespace(result=result)

    service = AudioDiagnosticsService(helper_factory=factory)
    audio_reservation.acquire()
    try:
        assert service.available_devices(during_capture=True) == ()
        for command in (
            service.devices,
            service.available_devices,
            lambda: service.test_signal(MIC, 7),
        ):
            with pytest.raises(RuntimeError, match="ocupados"):
                command()
    finally:
        audio_reservation.release()
    assert calls == [("devices", {"all": True}, 10)]


@pytest.mark.parametrize(
    "src,dst", [(48000, 48000), (44100, 48000), (16000, 48000), (48000, 44100)]
)
def test_audio_geometry(src, dst):
    n = src // 100
    ramp = np.arange(n, dtype=np.int16)[:, None] * 40
    stereo = windows._adapt_audio_block(ramp, src, dst, 2, dst // 100)
    assert stereo.shape == (dst // 100, 2) and stereo.dtype == np.int16
    np.testing.assert_array_equal(stereo[:, 0], stereo[:, 1])
    np.testing.assert_allclose(stereo[:, 0], np.linspace(0, ramp[-1, 0], dst // 100), atol=40)
    same = windows._adapt_audio_block(stereo, dst, dst, 2, len(stereo))
    np.testing.assert_array_equal(same, stereo)
    stereo[:, 1] += 100
    mono = windows._adapt_audio_block(stereo, dst, dst, 1, len(stereo))
    np.testing.assert_array_equal(mono, stereo[:, :1] + 50)


def test_switch_in_child_preserves_live_and_disk_geometry(tmp_path, monkeypatch):
    backend = isolated.FAKE_BACKEND.replace(
        'return b"\\x01\\x00" * frames',
        'return self.index.to_bytes(2,"little") * frames * (2 if self.index==41 else 1)',
    ).replace(
        "    def open(self, **kwargs):",
        """
    def get_device_info_by_index(self,index):
        if index not in (41,44,45): raise OSError("missing")
        return dict(name=f"USB {index}", index=index, isLoopbackDevice=index==44,
                    defaultSampleRate=44100 if index==41 else 16000,
                    maxInputChannels=2 if index==41 else 1)
    def open(self, **kwargs):
        if kwargs["input_device_index"]==45: raise OSError("exclusive")
""",
    )
    monkeypatch.setattr(isolated, "FAKE_BACKEND", backend)
    launch, _ = isolated.factory(tmp_path)
    blocks = []

    def sink(label, data, rate, channels):
        blocks.append((label, int(data.max()), rate, channels, data.shape))

    handle = WindowsRecordingHandle(
        "both", sessions_root=tmp_path, helper_factory=launch, block_sink=sink, timeout=4
    )

    def heard(label, value, start=0):
        isolated.wait_for(lambda: any(b[:2] == (label, value) for b in blocks[start:]))

    try:
        heard(MIC, 7)
        heard(SYS, 8)
        for index in (99, 45, 44):
            with pytest.raises(RuntimeError):
                handle.switch_device(MIC, index)
            heard(MIC, 7, len(blocks))
        with pytest.raises(RuntimeError):
            handle.switch_device(SYS, 41)
        heard(SYS, 8, len(blocks))
        handle.switch_device(MIC, 41)
        heard(MIC, 41)
        handle.switch_device(SYS, 44)
        heard(SYS, 44)
        handle.pause()
        isolated.wait_for(lambda: (tmp_path / "fake_hardware.paused-7").exists())
        updated = handle.switch_device(MIC, None)
        assert updated == handle.opened_sources
        assert {(s.device_index, s.device_name) for s in updated} == {
            (7, "Actual fake USB"),
            (44, "USB 44"),
        }
        handle.resume()
        heard(MIC, 7, len(blocks))
    finally:
        handle.stop()
        session = handle.wait(5)
    assert handle.live_error is None
    assert all(b[2:] == (48000, 1, (1024, 1)) for b in blocks)
    assert session.journal is not None
    changes = [
        e["details"] for e in session.journal.document.events if e["kind"] == "device_switched"
    ]
    assert [d["device_index"] for d in changes] == [41, 44, 7]
    assert len(session.sources) == 2
    for source in session.sources:
        with wave.open(str(source.path)) as wav:
            assert (wav.getframerate(), wav.getnchannels()) == (48000, 1)
            pcm = np.frombuffer(wav.readframes(source.frames), dtype=np.int16)
            assert len(pcm) == source.frames
            expected = [b[1] for b in blocks if b[0] == source.label]
            np.testing.assert_array_equal(pcm.reshape(-1, 1024).max(axis=1), expected)


def test_controller_switch_and_independent_levels(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class Capture(FakeCapture):
        opened_sources: tuple[OpenedSource, ...] = ()

        def switch_device(self, source, device_id):
            entered.set()
            assert release.wait(3)
            return (OpenedSource(source, "Speakers", device_id, 48000, 2),)

    capture = Capture()
    processor = FakeProcessor(tmp_path / "saved")
    core = HereApplicationController(
        capture_factory=lambda *args: capture,
        live_factory=lambda *args: cast(LivePipeline, FakeLive()),
        processor=cast(SessionProcessor, processor),
        monotonic=iter((0.02, 0.08)).__next__,
    )
    events: list[ApplicationEvent] = []
    core.subscribe(events.append)
    with pytest.raises(InvalidApplicationCommand):
        core.switch_device(SYS, 44)
    core.start(StartRequest(output_dir=tmp_path))
    try:
        wait_for_state(core, ApplicationState.RECORDING)
        with pytest.raises((ValueError, InvalidApplicationCommand)):
            core.switch_device("other", 44)
        with ThreadPoolExecutor() as pool:
            pending = pool.submit(core.switch_device, SYS, 44)
            try:
                assert entered.wait(1)
                core._block_sink(MIC, np.array([[16384]], dtype=np.int16), 48000, 1)
                core._block_sink(SYS, np.zeros((1, 2), dtype=np.int16), 48000, 2)
                event = events[-1]
                assert event.kind is EventKind.AUDIO_LEVEL
                assert event.audio_level is not None
                assert event.audio_level.peak == event.audio_level.rms == 0.5
                assert [(level.source, level.peak, level.rms) for level in event.source_levels] == [
                    (MIC, 0.5, 0.5),
                    (SYS, 0.0, 0.0),
                ]
            finally:
                release.set()
            assert pending.result() == core.snapshot.opened_sources
        assert core.snapshot.opened_sources[0].device_index == 44
        assert events[-1].kind is EventKind.STATE_CHANGED
        assert events[-1].details == {"device_switched": SYS}
        assert core._events[-1].kind == "device_switched"
        assert core._events[-1].details == dict(source=SYS, device_id=44, device_name="Speakers")
        assert SYS not in core._levels
        core.stop()
        assert processor.called.wait(1)
        with pytest.raises(InvalidApplicationCommand):
            core.switch_device(SYS, 44)
    finally:
        processor.release.set()
        capture.done.set()
        core.wait_until_terminal(3)


@pytest.mark.parametrize("mode,loopback", [(MIC, True), ("system_audio", False)])
def test_wrong_direction_rejected_before_initial_open(tmp_path, monkeypatch, mode, loopback):
    device = dict(
        name="USB", index=7, maxInputChannels=1, defaultSampleRate=48000, isLoopbackDevice=loopback
    )
    audio = SimpleNamespace(terminate=lambda: None)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=lambda: audio))
    monkeypatch.setattr(windows, "_get_windows_device_by_index", lambda i: device)
    monkeypatch.setattr(
        windows, "_open_windows_input_stream", lambda *args: pytest.fail("opened wrong direction")
    )
    with pytest.raises(RuntimeError):
        windows._record_windows_controlled(
            mode,
            stop_event=threading.Event(),
            pause_event=threading.Event(),
            cancel_event=threading.Event(),
            ready_event=threading.Event(),
            sessions_root=tmp_path,
            microphone_device_id=7,
            system_device_id=7,
        )


@pytest.mark.parametrize("stop_while_opening", [True, False])
def test_switch_timeout_does_not_abort_or_steal_next_reply(
    tmp_path, monkeypatch, stop_while_opening
):
    backend = isolated.FAKE_BACKEND.replace(
        "    def open(self, **kwargs):",
        """
    def get_device_info_by_index(self,index):
        return dict(self.get_default_input_device_info(), index=index)
    def open(self, **kwargs):
        if kwargs["input_device_index"] == 12:
            marker("opening").touch()
            while not marker("release").exists(): time.sleep(0.01)
""",
    )
    monkeypatch.setattr(isolated, "FAKE_BACKEND", backend)
    launch, _ = isolated.factory(tmp_path)
    heard = threading.Event()
    watchdog = 1.5
    handle = WindowsRecordingHandle(
        "microphone",
        sessions_root=tmp_path,
        helper_factory=launch,
        block_sink=lambda *args: heard.set(),
        timeout=watchdog,
    )
    release = tmp_path / "fake_hardware.release"
    try:
        assert heard.wait(3)
        with pytest.raises(TimeoutError, match="Timed out switching audio device"):
            handle.switch_device(MIC, 12, timeout=0.1)
        isolated.wait_for(lambda: (tmp_path / "fake_hardware.opening").exists())
        # Keep the replacement blocked beyond the reader lease. The old stream
        # must still deliver fresh blocks after the watchdog interval.
        time.sleep(watchdog + 0.25)
        heard.clear()
        assert heard.wait(1)
        assert handle.opened_sources[0].device_index == 7
        if stop_while_opening:
            handle.stop()
            assert handle.wait(5).sources[0].frames > 0
            return
        release.touch()
        isolated.wait_for(lambda: handle.opened_sources[0].device_index == 12)
        assert handle.switch_device(MIC, 13)[0].device_index == 13
    finally:
        release.touch()
        handle.stop()
        handle.wait(5)
    with pytest.raises(RuntimeError, match="Capture ended"):
        handle.switch_device(MIC, None)


@pytest.fixture
def gated_switch(tmp_path, monkeypatch):
    backend = (
        isolated.FAKE_BACKEND.replace(
            'return b"\\x01\\x00" * frames', 'return self.index.to_bytes(2, "little") * frames'
        )
        .replace(
            'self.gate("read")',
            """self.gate("read")
        if marker("delay-read").exists():
            marker("delay-read").unlink()
            time.sleep(0.12)""",
        )
        .replace(
            "    def stop_stream(self):",
            """
    def stop_stream(self):
        marker(f"stopping-{self.index}").touch()
        while marker(f"hold-close-{self.index}").exists(): time.sleep(0.01)
""",
        )
        .replace(
            "    def close(self): pass",
            '    def close(self): marker(f"closed-{self.index}").touch()',
        )
        .replace(
            "    def open(self, **kwargs):",
            """
    def get_device_info_by_index(self, index):
        return dict(self.get_default_wasapi_loopback(), index=index, isLoopbackDevice=True)
    def open(self, **kwargs):
        index = kwargs["input_device_index"]
        marker(f"opening-{index}").touch()
        while marker(f"hold-open-{index}").exists(): time.sleep(0.01)
""",
        )
    )
    monkeypatch.setattr(isolated, "FAKE_BACKEND", backend)
    launch, _ = isolated.factory(tmp_path)
    blocks = []
    watchdog = 1.5
    handle = WindowsRecordingHandle(
        "system_audio",
        sessions_root=tmp_path,
        helper_factory=launch,
        block_sink=lambda label, data, *args: blocks.append(int(data.max())),
        timeout=watchdog,
    )

    def marker(name):
        return tmp_path / f"fake_hardware.{name}"

    try:
        isolated.wait_for(lambda: 8 in blocks)
        yield handle, marker, blocks, watchdog
    finally:
        for gate in tmp_path.glob("fake_hardware.hold-*"):
            gate.unlink()
        handle.stop()
        assert handle.wait(5).sources[0].frames > 0
        assert handle.live_error is None


def test_slow_retired_close_does_not_stall_new_reader(gated_switch):
    handle, marker, blocks, watchdog = gated_switch
    marker("hold-close-8").touch()
    with ThreadPoolExecutor() as pool:
        switch = pool.submit(handle.switch_device, SYS, 42, timeout=1)
        isolated.wait_for(marker("stopping-8").exists)
        time.sleep(watchdog + 0.25)
        assert switch.result()[0].device_index == 42
        assert not marker("closed-8").exists()
        assert 42 in blocks
        start = len(blocks)
        isolated.wait_for(lambda: 42 in blocks[start:])
        marker("hold-close-8").unlink()
        isolated.wait_for(marker("closed-8").exists)


def test_slow_open_cannot_block_or_overwrite_newer_switch(gated_switch):
    handle, marker, blocks, _ = gated_switch
    marker("hold-open-41").touch()
    with pytest.raises(TimeoutError):
        handle.switch_device(SYS, 41, timeout=0.1)
    isolated.wait_for(marker("opening-41").exists)
    assert handle.switch_device(SYS, 42, timeout=1)[0].device_index == 42
    isolated.wait_for(lambda: 42 in blocks)
    marker("hold-open-41").unlink()
    isolated.wait_for(marker("closed-41").exists)
    start = len(blocks)
    marker("delay-read").touch()
    isolated.wait_for(lambda: 0 in blocks[start:])
    # Gap padding preserves WAV timing. Require real audio after the gap
    # and check every device block since the replacement first became audible.
    gap = blocks.index(0, start)
    isolated.wait_for(lambda: blocks[gap:].count(42) >= 5)
    assert {b for b in blocks[blocks.index(42) :] if b != 0} == {42}
    assert 41 not in blocks
    assert handle.opened_sources[0].device_index == 42


def test_stale_success_cannot_rewind_parent_snapshot(gated_switch):
    handle, _, _, _ = gated_switch
    old = handle.switch_device(SYS, 41)
    current = handle.switch_device(SYS, 42)

    handle._helper.events.put(dict(request_id=1, source=SYS, ok=True, sources=[asdict(old[0])]))
    # A later error acts as a barrier for delivery of the queued response.
    with pytest.raises(RuntimeError):
        handle.switch_device(SYS, -1)
    assert handle.opened_sources == current


def test_slow_opens_are_bounded_per_source(gated_switch):
    handle, marker, blocks, _ = gated_switch
    marker("delay-read").touch()
    isolated.wait_for(lambda: 0 in blocks)
    for index in (41, 43, 44):
        marker(f"hold-open-{index}").touch()
        with pytest.raises(TimeoutError):
            handle.switch_device(SYS, index, timeout=0.1)
    for index in (45, 46, 47):
        with pytest.raises(
            RuntimeError,
            match="Ya hay demasiados cambios de dispositivo pendientes para este canal",
        ):
            handle.switch_device(SYS, index, timeout=1)
        assert not marker(f"opening-{index}").exists()
    assert all(marker(f"opening-{index}").exists() for index in (41, 43, 44))
    start = len(blocks)
    isolated.wait_for(lambda: blocks[start:].count(8) >= 5)
    assert {b for b in blocks if b != 0} == {8}


def test_selected_signal_uses_index_and_rejects_output_only(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    device = dict(index=9, name="USB", defaultSampleRate=8000, maxInputChannels=1)
    stream = SimpleNamespace(read=lambda frames, **kw: bytes(frames * 2))
    audio = SimpleNamespace(terminate=lambda: None, open=lambda **kw: stream)
    monkeypatch.setitem(
        sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=lambda: audio, paInt16=8)
    )
    monkeypatch.setattr(diagnostics, "_get_windows_device_by_index", {9: device}.__getitem__)
    result = diagnostics.test_windows_audio_signal(MIC, duration_seconds=0.1, device_id=9)
    assert result.device.index == 9 and not result.has_signal
    device["maxInputChannels"] = 0
    with pytest.raises(RuntimeError, match="input channels"):
        diagnostics.test_windows_audio_signal(SYS, device_id=9)


def test_fractional_reads_and_short_block_padding(monkeypatch):
    stop = threading.Event()
    reads: list[int] = []
    output: list[np.ndarray] = []
    errors: list[Exception] = []
    ticks = count()
    monkeypatch.setattr(
        windows, "time", SimpleNamespace(perf_counter=lambda: next(ticks) * 1024 / 48000)
    )

    def read(frames, **kwargs):
        reads.append(frames)
        if len(reads) == 100:
            stop.set()
            frames //= 2
        return np.full((frames, 2), 30000, dtype=np.int16).tobytes()

    stream = SimpleNamespace(read=read, get_read_available=lambda: 2048)
    requests: windows.SwitchQueue = queue.Queue(maxsize=1)
    reply: Future[None] = Future()
    requests.put((lambda: (stream, 44100, 2), reply))
    windows._capture_windows_stream_to_file(
        stream,
        chunk=1024,
        sample_rate=48000,
        channels=1,
        start_time=0,
        writer=SimpleNamespace(write=output.append),
        stop_event=stop,
        errors=errors,
        label=MIC,
        written_frames=[0],
        switch_queue=requests,
    )
    assert not errors and reply.done()
    assert sum(reads) == 1024 * 100 * 44100 // 48000
    assert len(output) == 100
    assert np.all(np.stack(output[:-1]) == 30000)
    assert np.all(output[-1][520:] == 0)
