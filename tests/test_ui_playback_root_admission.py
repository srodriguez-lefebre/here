"""Exercise the root fence at Qt's synthetic local WAV boundary."""

from pathlib import Path
from threading import Event

import pytest
import test_ui_playback as playback_tests
from here.application.composition import RootAdmission
from here.config.preferences import PreferencesService
from here.memory.models import Citation
from here.memory.service import MemoryService
from here.output.ownership import LeaseBusy
from here.ui.gui import create_production_desktop
from memory_fixtures import MEETING_ID, make_session
from PySide6.QtCore import QCoreApplication, QEvent, QUrl

fake_media = playback_tests.playback
pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def playback_desktop(fake_media, monkeypatch, qtbot, tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "destination"
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    target.mkdir()
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(sessions))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "visual.ini"))
    preferences = PreferencesService()
    preferences.update(data_dir=source)

    memory = MemoryService(source, sessions_root=sessions)
    native = make_session(sessions / "synthetic-recording", meeting_id=MEETING_ID)
    assert memory.ingest_session(native.directory).meeting_id == MEETING_ID
    segment = memory.get_meeting(MEETING_ID).segments[0]
    citation = Citation(MEETING_ID, segment.revision_id, segment.id)
    resolved = memory.resolve_citation(citation)
    assert resolved.audio_path is not None and resolved.audio_path.is_file()
    assert resolved.start_ms is not None
    wav_url = QUrl.fromLocalFile(str(resolved.audio_path))
    _, players, actions = fake_media

    desktop = create_production_desktop()
    desktop.show()
    view = desktop.main_window.library
    desktop.main_window.tabs.setCurrentWidget(view)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    try:
        yield desktop, view, citation, wav_url, source, target, preferences, players, actions
    finally:
        view.close_detail()
        qtbot.waitUntil(lambda: not desktop.jobs.busy)


def test_cutover_after_citation_resolution_cannot_publish_old_wav(
    playback_desktop, monkeypatch, qtbot, tmp_path
):
    desktop, view, citation, wav_url, source, target, preferences, players, actions = (
        playback_desktop
    )
    # Establish that the real detail/citation/render path can open this WAV.
    view.open_target(citation)
    qtbot.waitUntil(lambda: any(player.source() == wav_url for player in players))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    actions.clear()

    resolved = Event()
    cutover = []
    original = desktop.controller.resolve_citation

    def resolve_then_contend(request):
        result = original(request)
        try:
            with RootAdmission().relocation(source, target):
                preferences.activate_library(
                    target, tmp_path / "absent.env", expected=preferences.load()
                )
        except LeaseBusy:
            cutover.append(False)
        else:
            cutover.append(True)
        finally:
            resolved.set()
        return result

    # Run after the real guarded resolver returns, before the worker can deliver
    # its result to the Qt renderer. A handoff lease may safely exclude cutover.
    monkeypatch.setattr(desktop.controller, "resolve_citation", resolve_then_contend)
    view.open_target(citation)
    qtbot.waitUntil(resolved.is_set)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)

    assert cutover in ([False], [True]), "The guarded cutover attempt did not finish"
    if cutover == [False]:
        assert preferences.load().data_dir == source
        return
    assert preferences.load().data_dir == target
    assert ("source", wav_url.toLocalFile()) not in actions, (
        "Qt published a superseded WAV after the active root changed"
    )


def test_loaded_wav_excludes_relocation_until_close_detail(playback_desktop, qtbot):
    desktop, view, citation, wav_url, source, target, _, players, actions = playback_desktop
    view.open_target(citation)
    qtbot.waitUntil(lambda: any(player.source() == wav_url for player in players))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    player = next(player for player in players if player.source() == wav_url)
    playback_tests._ready(player)

    blocked_while_loaded = False
    try:
        with RootAdmission().relocation(source, target):
            pass
    except LeaseBusy:
        blocked_while_loaded = True

    view.close_detail()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert actions.index(("stop", wav_url.toLocalFile())) < actions.index(("source", None))
    # The actual teardown must release admission, even if Qt deletes the backend later.
    with RootAdmission().relocation(source, target):
        pass
    assert blocked_while_loaded, "A still-loaded, idle WAV did not exclude relocation"


def test_failed_wav_detach_refuses_ack_until_qt_destroys_player(
    playback_desktop, monkeypatch, qtbot, tmp_path
):
    desktop, view, citation, wav_url, source, target, preferences, players, _ = (
        playback_desktop
    )
    view.open_target(citation)
    qtbot.waitUntil(lambda: any(player.source() == wav_url for player in players))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    player = next(player for player in players if player.source() == wav_url)
    playback_tests._ready(player)

    destroyed = Event()
    player.destroyed.connect(lambda *_: destroyed.set())
    original = player.setSource

    def fail_to_detach(url):
        if url.isEmpty():
            raise RuntimeError("synthetic Qt source detach failure")
        return original(url)

    monkeypatch.setattr(player, "setSource", fail_to_detach)
    try:
        # Call the real Qt acknowledgement receiver's invalidation callback
        # synchronously to observe refusal before any deferred event can run.
        with pytest.raises(RuntimeError, match="synthetic Qt source detach failure"):
            desktop.main_window.pause_for_delete(1, citation.meeting_id)
        assert not destroyed.is_set()
        assert player.source() == wav_url
        with pytest.raises(RuntimeError):
            desktop.main_window.pause_for_delete(2, citation.meeting_id)
        with pytest.raises(LeaseBusy), RootAdmission().relocation(source, target):
            pytest.fail("Relocation entered while the failed Qt backend still owned the WAV")
        assert not destroyed.is_set()
    finally:
        if not destroyed.is_set():
            QCoreApplication.sendPostedEvents(player, QEvent.Type.DeferredDelete)

    assert destroyed.is_set(), "Failed detach did not schedule Qt backend destruction"
    with RootAdmission().relocation(source, target):
        preferences.activate_library(
            target, tmp_path / "absent.env", expected=preferences.load()
        )
    assert preferences.load().data_dir == target
