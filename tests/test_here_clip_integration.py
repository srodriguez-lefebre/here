"""The project reader must own one real playback controller per selected source."""

import pytest
import test_ui_playback_root_admission as admission
from here.application import ApplicationState
from here.application.composition import RootAdmission
from here.memory.models import Citation
from here.output.ownership import LeaseBusy
from here.ui.playback import PlaybackDetachPending
from memory_fixtures import make_session
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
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
