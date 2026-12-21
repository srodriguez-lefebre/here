import pytest
from here.ui import capture_options as module
from here.ui.contract import ApplicationSnapshot, ApplicationState, ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.overlay import LiveLogoOverlay
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QSignalSpy


@pytest.fixture
def panel(qtbot, tmp_path, monkeypatch):
    monkeypatch.delenv("HERE_WHISPER_CLI", raising=False)
    monkeypatch.delenv("HERE_WHISPER_MODEL", raising=False)
    result = module.CaptureOptions(output_dir=tmp_path)
    qtbot.addWidget(result)
    return result


@pytest.mark.parametrize("mode", ["live", "realtime"])
def test_interval_has_room_for_three_digits(panel, mode):
    panel.load({"mode": mode, "interval_seconds": 300})
    panel.show()
    box = panel.interval
    edit = box.lineEdit()
    assert edit.text() == "300"
    assert box.width() > box.fontMetrics().horizontalAdvance("900") + 36
    assert edit.width() > edit.fontMetrics().horizontalAdvance("300")
    assert edit.alignment() & Qt.AlignmentFlag.AlignLeft
    assert edit.alignment() & Qt.AlignmentFlag.AlignVCenter


def test_options_roundtrip_does_not_leak_across_projects(panel):
    changes = QSignalSpy(panel.changed)
    defaults = panel.options()
    assert defaults["mode"] == "audio_only"
    assert panel.mode.findData("local") < 0
    panel.load(dict(mode="live", interval_seconds=77, before_seconds=19, stop_minutes=1))
    assert panel.options()["interval_seconds"] == 77
    assert panel.options()["before_seconds"] == 19
    assert "OpenAI" in panel.notice()
    panel.load({})
    assert panel.options() == defaults
    assert changes.count() == 0
    panel.mode.setCurrentIndex(panel.mode.findData("realtime"))
    assert changes.count() == 1
    assert not panel.interval.isHidden() and not panel.unit.isHidden()
    hint = panel.mode.toolTip().lower()
    assert "openai" in hint and "diariz" in hint and "halo" in hint
    panel.load({"mode": "live"})
    assert not panel.interval.isHidden() and not panel.unit.isHidden()
    panel.load({"mode": "local"})
    assert panel.options()["mode"] == "audio_only"


def test_optional_local(monkeypatch, tmp_path, qtbot):
    for key in ["HERE_WHISPER_CLI", "HERE_WHISPER_MODEL"]:
        path = tmp_path / key
        path.touch()
        monkeypatch.setenv(key, str(path))
    widget = module.CaptureOptions()
    qtbot.addWidget(widget)
    widget.load({"mode": "local"})
    assert widget.options()["mode"] == "local"


def test_mark_and_timer_exclude_pauses_and_clip_to_stop(panel, monkeypatch):
    now = 100.0
    monkeypatch.setattr(module, "monotonic", lambda: now)
    stopped = QSignalSpy(panel.stopRequested)
    panel.load(dict(stop_minutes=1, before_seconds=15, after_seconds=5))
    panel.mark()
    assert not panel.highlights()
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    now += 3
    panel.mark()
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.PAUSED))
    now += 75
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    panel._tick()
    assert stopped.count() == 0
    now += 57
    panel._tick()
    panel._tick()
    assert stopped.count() == 1
    panel.mark()
    now += 1
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.STOPPING))
    assert [(m["start"], m["end"]) for m in panel.highlights()] == [(0, 8), (45, 61)]


def test_alerts_distinguish_no_samples_and_silence(monkeypatch, panel):
    now = 100.0
    monkeypatch.setattr(module, "monotonic", lambda: now)
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    now += 12
    panel._tick()
    assert "desconexión" in panel.status.text()
    panel.set_level(0.0)
    panel._tick()
    assert "Silencio" in panel.status.text()
    panel.set_level(1.0)
    panel._tick()
    assert "saturación" in panel.status.text()


def test_overlay_exposes_connected_actions(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    overlay = LiveLogoOverlay(
        ApplicationUiAdapter(FakeApplicationController(), tmp_path), VisualPreferences(settings)
    )
    qtbot.addWidget(overlay)
    overlay.set_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    marks = QSignalSpy(overlay.highlightRequested)
    help_requested = QSignalSpy(overlay.assistantRequested)
    menu = overlay.build_context_menu()
    for action in menu.actions():
        if action.text() in ("Destacar momento", "Asistencia"):
            action.trigger()
    assert marks.count() == help_requested.count() == 1


def test_trial_normalizes_only_temporary_synthetic_audio(monkeypatch):
    import wave

    from here.application import capture_options_trial as trial
    from here.recording.models import RecordedAudioSource, RecordingSession

    calls: list = []

    class FakeHandle:
        def __init__(self, mode, sessions_root):
            calls.append((mode, sessions_root))
            self.path = sessions_root / "fake.wav"
            with wave.open(str(self.path), "wb") as stream:
                stream.setparams((1, 2, 16000, 160000, "NONE", ""))
                stream.writeframes(bytes(320000))

        def stop(self):
            calls.append("stop")

        def wait(self):
            return RecordingSession([RecordedAudioSource(self.path, 16000, 1, 160000, "fake")])

        def close_ownership(self):
            calls.append("done")

    monkeypatch.setattr(trial, "WindowsRecordingHandle", FakeHandle)
    monkeypatch.setattr(trial, "sleep", calls.append)
    assert trial.record_trial("both").startswith(b"RIFF")
    assert calls[0][0] == "both"
    assert not calls[0][1].exists()
    assert calls[1:] == [10, "stop", "done"]


def test_trial_uses_separate_explicit_actions(panel, monkeypatch, qtbot):
    from PySide6.QtWidgets import QDialog

    calls: list = []

    def record(mode):
        calls.append(mode)
        return b"audio"

    monkeypatch.setattr(module, "record_trial", record)
    monkeypatch.setattr(module, "play_trial", calls.append)

    def exercise(dialog):
        assert not calls
        panel._record.click()
        qtbot.waitUntil(lambda: not panel._jobs.busy)
        assert calls == ["both"]
        panel._play.click()
        qtbot.waitUntil(lambda: not panel._jobs.busy)
        assert calls == ["both", b"audio"]
        dialog.reject()

    monkeypatch.setattr(QDialog, "exec", exercise)
    panel.more.click()
    assert calls == ["both", b"audio"]
    assert panel._trial_audio is None


def test_global_key_parsing():
    assert module.shortcut("Ctrl+Shift+D") == (0x4006, ord("D"))
    for invalid in ("X", "Meta+K", "Ctrl+,", "Shift+1", "Alt+Ctrl+K, C"):
        with pytest.raises(ValueError):
            module.shortcut(invalid)


@pytest.mark.parametrize(("budget", "expected"), [(45, 45), (120, 60), (None, 60)])
def test_budget_and_timer_stop_at_first_limit(panel, monkeypatch, budget, expected):
    now = 100.0
    monkeypatch.setattr(module, "monotonic", lambda: now)
    panel.load({"stop_minutes": 1})
    panel.set_budget(budget)
    stopped = QSignalSpy(panel.stopRequested)
    panel.apply_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    now += expected - 1
    panel._tick()
    assert not stopped.count()
    now += 1
    panel._tick()
    assert stopped.count() == 1


def test_native_hotkey_dispatch_and_release(monkeypatch, qapp):
    import ctypes
    from ctypes.wintypes import MSG
    from types import SimpleNamespace

    from here.ui import capture_options_keys as keys

    calls: list = []

    class Registry:
        def RegisterHotKey(self, hwnd, key, modifiers, letter):
            calls.append((key, modifiers, letter))
            return True

        def UnregisterHotKey(self, hwnd, key):
            calls.append(key)

    monkeypatch.setattr(keys, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(keys, "ctypes", SimpleNamespace(windll=SimpleNamespace(user32=Registry())))
    hotkeys = keys.GlobalKeys()
    try:
        assert hotkeys.bind({"mark": "Ctrl+Alt+D"}, {"mark": lambda: calls.append("mark")}) == []
        assert calls == [(0x5C00, 0x4003, ord("D"))]
        message = MSG(message=0x0312, wParam=0x5C00)
        assert hotkeys.nativeEventFilter(b"windows_dispatcher_MSG", ctypes.addressof(message))[0]
        assert calls[-1] == "mark"
    finally:
        hotkeys.close()
    assert calls[-1] == 0x5C00
