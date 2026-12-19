"""The project reader must own one real playback controller per selected source."""

from threading import Event

import pytest
import test_ui_playback_root_admission as admission
from here.application import ApplicationState
from here.application.composition import RootAdmission
from here.memory.models import Citation
from here.output.ownership import LeaseBusy
from here.transcription.client import TranscriptionResult
from here.ui.playback import PlaybackDetachPending
from memory_fixtures import make_session
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QMessageBox
from test_ui_playback import _ready

fake_media = admission.fake_media
playback_desktop = admission.playback_desktop
pytestmark = pytest.mark.usefixtures("owned_desktops")


def test_clip_exit_waits_for_backend_destruction(playback_desktop, qtbot, monkeypatch):
    desktop, view, citation, url, source, target, _, players, _ = playback_desktop
    view._open_detail(citation.meeting_id)
    qtbot.waitUntil(lambda: view._clips.wave.source is not None and not desktop.jobs.busy)
    view._clips.play.click()
    (player,) = players
    _ready(player)
    assert player.source() == url
    delete_later = player.deleteLater
    requested, exits = [], []

    def fail_to_detach(url):
        assert url.isEmpty()
        raise RuntimeError("synthetic clip detach failure")

    monkeypatch.setattr(player, "setSource", fail_to_detach)
    monkeypatch.setattr(player, "deleteLater", lambda: requested.append(True))
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: exits.append(True)))
    try:
        desktop.request_exit()
        assert requested == [True] and not exits and not view.playback_settled
        with pytest.raises(LeaseBusy), RootAdmission().relocation(source, target):
            pytest.fail("Relocation admitted before releasing the clip")
    finally:
        delete_later()
        QCoreApplication.sendPostedEvents(player, QEvent.Type.DeferredDelete)
    qtbot.waitUntil(lambda: bool(exits))
    assert exits == [True] and view.playback_settled
    with RootAdmission().relocation(source, target):
        pass


def test_current_citation_uses_one_player_and_waits_for_play(playback_desktop, qtbot):
    desktop, view, first, url, _, _, _, players, actions = playback_desktop
    detail = desktop.controller.get_meeting(first.meeting_id)
    second = detail.segments[1]
    view.open_target(Citation(first.meeting_id, first.revision_id, second.id))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    panel = view._clips
    assert panel.isVisible() and not view._playback.isVisible()
    (player,) = players
    _ready(player)
    assert player.source() == url
    assert view._transcript.currentRow() == 1
    assert panel.wave.position == 1.0
    assert not any(a[0] in {"seek", "play"} for a in actions)
    assert not panel.play.icon().isNull()
    assert "00:01" in panel.play.accessibleName()
    panel.volume.setValue(35)
    panel.speed.setCurrentIndex(panel.speed.findData(1.25))
    panel.play.click()
    assert player.audioOutput().volume() == pytest.approx(0.35)
    assert player.playbackRate() == 1.25
    assert player.position() == 1000
    assert player.playbackState() == player.PlaybackState.PlayingState
    view.set_application_state(ApplicationState.RECORDING)
    assert player.playbackState() == player.PlaybackState.PausedState
    assert all(not control.isEnabled() for control in (panel.play, panel.volume, panel.speed))


def test_switch_to_historical_citation_releases_current_audio(playback_desktop, qtbot):
    desktop, view, first, url, _, _, _, players, actions = playback_desktop
    memory = desktop.controller._memory_backend()
    revised = make_session(
        desktop.controller.output_dir / "new-version",
        meeting_id=first.meeting_id,
        transcript_text="Synthetic replacement.",
    )
    data = revised.audio.read_bytes()
    revised.audio.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert (
        memory.ingest_session(revised.directory, revision_of=first.revision_id).status == "revised"
    )
    view._open_detail(first.meeting_id)
    qtbot.waitUntil(lambda: view._clips.wave.source is not None and not desktop.jobs.busy)
    view._clips.play.click()
    _ready(players[-1])
    current_path = players[-1].source().toLocalFile()
    assert current_path != url.toLocalFile()
    view.open_target(first)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert view._clips.isHidden() and view._playback.isVisible()
    assert players[-1].source() == url
    assert actions.index(("stop", current_path)) < actions.index(("source", url.toLocalFile()))
    view._current_revision.click()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert view._clips.isVisible() and view._playback.isHidden()
    assert view._clips.wave.source.path.as_posix() == current_path


def test_clip_delete_refuses_to_ack_pending_release(playback_desktop, qtbot, monkeypatch):
    desktop, view, first, _, _, _, _, players, _ = playback_desktop
    view._open_detail(first.meeting_id)
    qtbot.waitUntil(lambda: view._clips.wave.source is not None and not desktop.jobs.busy)
    view._clips.play.click()
    (player,) = players
    _ready(player)

    def fail_to_detach(url):
        raise RuntimeError("synthetic clip detach failure")

    monkeypatch.setattr(player, "setSource", fail_to_detach)
    try:
        for sequence in (1, 2):
            with pytest.raises(PlaybackDetachPending):
                desktop.main_window.pause_for_delete(sequence, first.meeting_id)
    finally:
        QCoreApplication.sendPostedEvents(player, QEvent.Type.DeferredDelete)
    assert view.playback_settled


def test_new_full_transcript_revokes_old_assistant_context(playback_desktop, qtbot):
    desktop, view, first, *_ = playback_desktop
    with qtbot.waitSignal(view.assistantContextRevoked):
        view._clips.refreshed.emit(first.meeting_id)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)


@pytest.mark.parametrize("route", ["search", "segment"])
def test_untimed_current_citation_keeps_manual_audio_and_clips(playback_desktop, qtbot, route):
    desktop, view, first, url, _, _, _, players, actions = playback_desktop
    memory = desktop.controller._memory_backend()
    revised = make_session(
        desktop.controller.output_dir / "untimed",
        meeting_id=first.meeting_id,
        transcript_text="Untimed words.",
        segments=[{"text": "Untimed words."}],
    )
    result = memory.ingest_session(revised.directory, revision_of=first.revision_id)
    assert result.status == "revised"
    detail = memory.get_meeting(first.meeting_id)
    current = detail.meeting.active_revision_id
    segment = next(s for s in detail.segments if s.revision_id == current)
    assert segment.start_ms is None
    panel = view._clips
    if route == "search":
        view.open_target(Citation(first.meeting_id, current, segment.id))
    else:
        view._open_detail(first.meeting_id)
        qtbot.waitUntil(lambda: panel.wave.source is not None and not desktop.jobs.busy)
        panel.wave.seek.emit(0.75)
        view._transcript.itemClicked.emit(view._transcript.item(0))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert panel.isVisible() and panel.toggle.isVisible() and panel.play.isEnabled()
    assert view._playback.isHidden() and view._citation_message.isVisible()
    assert "Sin marca de tiempo" in view._citation_message.text()
    assert not any(a[0] in {"seek", "play"} for a in actions)
    assert panel.wave.position == (0.75 if route == "segment" else 0)
    panel.play.click()
    (player,) = players
    _ready(player)
    assert player.source() == url and player.playbackState() == player.PlaybackState.PlayingState
    assert player.position() == (750 if route == "segment" else 0)


def test_full_transcript_after_close_revokes_without_repainting(
    playback_desktop, qtbot, monkeypatch
):
    desktop, view, first, *_ = playback_desktop
    entered, release = Event(), Event()
    updates: list[str] = []
    revoked: list[bool] = []

    def transcribe(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return TranscriptionResult("Synthetic revision.", "Synthetic revision.")

    monkeypatch.setattr("here.memory.clips.transcribe_recording_session", transcribe)
    monkeypatch.setattr(
        "here.memory.clips.resolve_transcription_models", lambda **kwargs: ("fake", "", False)
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    view._open_detail(first.meeting_id)
    panel = view._clips
    qtbot.waitUntil(lambda: panel.wave.source is not None and not desktop.jobs.busy)
    panel.refreshed.connect(updates.append)
    view.assistantContextRevoked.connect(lambda: revoked.append(True))
    panel._process(False)
    try:
        qtbot.waitUntil(entered.is_set)
        view.close_detail()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=10000)
    detail = desktop.controller.get_meeting(first.meeting_id)
    assert detail.meeting.active_revision_id != first.revision_id
    assert updates == [first.meeting_id] and revoked == [True]
    assert panel.isHidden() and panel.wave.source is None and not panel.status.text()
