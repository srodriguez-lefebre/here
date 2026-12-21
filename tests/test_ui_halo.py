"""Observable behavior of the floating halo and its appearance controls."""

import pytest
from here.application import ApplicationSnapshot, ApplicationState
from here.config.paths import get_preferences_path
from here.config.preferences import Preferences, PreferencesService
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.halo import HALO_SIZE, draw_halo, halo_frame
from here.ui.overlay import LiveLogoOverlay
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QRectF, QSettings, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QAbstractButton, QColorDialog, QDialog, QSlider


@pytest.fixture
def legacy(tmp_path):
    return QSettings(str(tmp_path / "legacy.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def halo_factory(qtbot, tmp_path, legacy):
    def create():
        preferences = VisualPreferences(legacy)
        adapter = ApplicationUiAdapter(FakeApplicationController(), tmp_path)
        overlay = LiveLogoOverlay(adapter, preferences)
        qtbot.addWidget(overlay)
        overlay.set_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
        return overlay, preferences

    return create


def test_recording_halo_is_compact_with_a_clear_center_and_no_backplate(halo_factory):
    overlay, _ = halo_factory()
    assert overlay.size() == QSize(72, 72)
    image = overlay.grab().toImage()
    w, h = image.width(), image.height()
    # Leave room for nearly transparent pixels used for hit testing on Windows.
    for x, y in ((0, 0), (0, h - 1), (w - 1, 0), (w - 1, h - 1), (w // 2, h // 2)):
        assert image.pixelColor(x, y).alpha() <= 2
    for x0 in (0, w // 2):
        for y0 in (0, h // 2):
            assert any(
                image.pixelColor(x, y).alpha() > 20
                for y in range(y0, y0 + h // 2)
                for x in range(x0, x0 + w // 2)
            )


def test_quiet_recording_has_a_substantial_stationary_rim():
    color = QColor("#8967ff")
    frame = halo_frame(ApplicationState.RECORDING, color, phase=0, level=0)
    assert frame == halo_frame(ApplicationState.RECORDING, color, phase=1.5, level=0)
    # Count only the nearly opaque core, excluding the translucent glow and outline.
    core = sum(
        frame.pixelColor(x, y).alpha() >= 240
        for y in range(frame.height())
        for x in range(frame.width())
    )
    assert 900 <= core <= 1150


@pytest.mark.parametrize(("level", "minimum"), [(0.2, 55), (0.5, 330)])
def test_voice_moves_the_outer_folds_even_at_low_levels(level, minimum):
    def outer_alpha(phase):
        frame = halo_frame(ApplicationState.RECORDING, QColor("#8967ff"), phase, level)
        center = (frame.width() - 1) / 2
        # Beyond 24 display pixels the ripples dominate the 2x image, not the solid rim.
        return [
            frame.pixelColor(x, y).alpha()
            for y in range(frame.height())
            for x in range(frame.width())
            if (x - center) ** 2 + (y - center) ** 2 >= (2 * 24) ** 2
        ]

    frames = [outer_alpha(phase) for phase in (0.0, 0.8, 1.6, 2.4)]
    # Express average motion as the equivalent number of fully opaque pixels changing.
    motion = sum(
        abs(a - b)
        for before, after in zip(frames, frames[1:])
        for a, b in zip(before, after, strict=True)
    ) / (255 * (len(frames) - 1))
    assert motion >= minimum


def test_halo_reacts_to_combined_level_at_equal_animation_time_and_freezes_on_pause(halo_factory):
    quiet, _ = halo_factory()
    loud, _ = halo_factory()
    for overlay, level in ((quiet, 0.0), (loud, 0.9)):
        assert overlay.animation_timer.isActive()
        overlay.set_audio_level(level)
        for _ in range(8):
            overlay.animation_timer.timeout.emit()
    assert loud.grab().toImage() != quiet.grab().toImage()
    loud.set_snapshot(ApplicationSnapshot(state=ApplicationState.PAUSED))
    paused = loud.grab().toImage()
    loud.set_audio_level(1.0)
    assert not loud.animation_timer.isActive()
    assert loud.grab().toImage() == paused


def test_gap_after_loud_audio_settles_until_the_next_sample(halo_factory, qtbot):
    overlay, _ = halo_factory()
    qtbot.waitUntil(lambda: not overlay.animation_timer.isActive())
    quiet = overlay.grab().toImage()
    overlay.set_audio_level(0.8)
    assert overlay.animation_timer.isActive()
    overlay.animation_timer.timeout.emit()
    assert overlay.grab().toImage() != quiet
    qtbot.waitUntil(lambda: not overlay.animation_timer.isActive())
    assert overlay.grab().toImage() == quiet


@pytest.mark.parametrize("state", [ApplicationState.RECORDING, ApplicationState.PROCESSING])
def test_appearance_changes_affect_visible_halo_and_never_hide_it(halo_factory, state):
    overlay, preferences = halo_factory()
    overlay.set_snapshot(ApplicationSnapshot(state=state))

    def visible_color(color, transparency):
        preferences.set_indicator(QColor(color), transparency)
        image = overlay.grab().toImage()
        pixels = [
            image.pixelColor(x, y) for y in range(image.height()) for x in range(image.width())
        ]
        alpha = sum(p.alpha() for p in pixels) * overlay.windowOpacity()
        tint = sum((p.red() - p.blue()) * p.alpha() for p in pixels)
        return alpha, tint

    opaque, red = visible_color("#ff0000", 0)
    faint, _ = visible_color("#ff0000", 85)
    _, blue = visible_color("#0000ff", 0)
    assert 0 < faint < opaque
    assert red > 0 > blue


def test_existing_settings_get_a_bounded_transparency_default():
    previous = Preferences.model_validate_json('{"schema_version":1,"accent":"#315efa"}')
    assert previous.indicator_transparency == 12
    for invalid in (-1, 86, 12.5):
        with pytest.raises(ValueError):
            Preferences.model_validate({"indicator_transparency": invalid})


def test_indicator_commits_both_values_once_and_preserves_them_on_write_failure(
    legacy, monkeypatch
):
    service = PreferencesService()
    service.complete_first_run("#abcdef")
    preferences = VisualPreferences(legacy)
    preferences.configure_persistence(service.load(), readable=True)
    assert preferences.transparency == 12
    original = PreferencesService.update
    calls = []

    def save(store, **changes):
        calls.append(changes)
        if len(calls) > 1:
            raise OSError("Synthetic write failure")
        return original(store, **changes)

    monkeypatch.setattr(PreferencesService, "update", save)
    preferences.set_indicator(QColor("#21ceda"), 45)
    assert calls == [{"accent": "#21ceda", "indicator_transparency": 45}]
    committed = service.load()
    assert (committed.accent, committed.indicator_transparency) == ("#21ceda", 45)
    restarted = VisualPreferences(legacy)
    restarted.configure_persistence(committed, readable=True)
    failed = QSignalSpy(restarted.saveFailed)
    restarted.set_indicator(QColor("#ca2199"), 30)
    assert failed.count() == 1
    assert (restarted.accent.name(), restarted.transparency) == ("#21ceda", 45)
    assert service.load() == committed and not legacy.allKeys()


@pytest.mark.parametrize("live", [False, True])
def test_indicator_dialog_supports_escape_and_explicit_apply(
    owned_desktops, qtbot, qapp, tmp_path, legacy, monkeypatch, live
):
    # Guard the regression path against an unattended modal native color dialog.
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor())
    monkeypatch.setattr(QDialog, "exec", lambda dialog: dialog.reject())
    core = FakeApplicationController()
    desktop = HereDesktop(qapp, ApplicationUiAdapter(core, tmp_path), settings=legacy)
    window = desktop.main_window
    service = PreferencesService()
    service.complete_first_run("#abcdef")
    desktop.preferences.configure_persistence(service.load(), readable=True)
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    if live:
        core.set_state(ApplicationState.RECORDING)
        qtbot.waitUntil(desktop.overlay.isVisible)
    button = window.findChild(QAbstractButton, "liveAccent" if live else "accentButton")
    assert button is not None and button.isVisible() and button.isEnabled()
    saved = get_preferences_path().read_bytes()
    for apply in (False, True):
        button.click()
        dialogs = window.findChildren(QDialog, "indicatorDialog")
        assert any(d.isVisible() for d in dialogs)
        dialog = next(d for d in dialogs if d.isVisible())
        slider = dialog.findChild(QSlider, "indicatorTransparency")
        assert slider is not None
        assert (slider.minimum(), slider.maximum(), slider.value()) == (0, 85, 12)
        mint = next(
            b for b in dialog.findChildren(QAbstractButton) if b.accessibleName() == "Menta"
        )
        mint.click()
        assert mint.isChecked()
        slider.setValue(54)
        assert get_preferences_path().read_bytes() == saved
        assert desktop.preferences.accent.name() == "#abcdef"
        if apply:
            save = dialog.findChild(QAbstractButton, "applyIndicator")
            assert save is not None
            save.click()
            assert service.load().indicator_transparency == 54
            assert service.load().accent == desktop.preferences.accent.name() == "#19dda7"
            assert desktop.preferences.transparency == 54
        else:
            qtbot.keyClick(dialog, Qt.Key.Key_Escape)
            assert get_preferences_path().read_bytes() == saved
            assert desktop.preferences.transparency == 12
    assert core.command_log == []


def test_preview_keeps_indicator_changes_in_memory(owned_desktops, qapp, qtbot, tmp_path, legacy):
    desktop = HereDesktop(
        qapp, ApplicationUiAdapter(FakeApplicationController(), tmp_path), settings=legacy
    )
    desktop.main_window.set_preview()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    preferences = desktop.preferences
    preferences.set_indicator(QColor("#41ca79"), 63)
    assert (preferences.accent.name(), preferences.transparency) == ("#41ca79", 63)
    assert not legacy.allKeys()
    assert not get_preferences_path().exists()


@pytest.mark.parametrize("accent", ["#ffffff", "#000000"])
@pytest.mark.parametrize(
    "state", [ApplicationState.RECORDING, ApplicationState.PAUSED, ApplicationState.PROCESSING]
)
def test_halo_stays_legible_against_a_matching_background(accent, state):
    color = QColor(accent)
    surface = QImage(HALO_SIZE, HALO_SIZE, QImage.Format.Format_RGB32)
    surface.fill(color)
    frame = halo_frame(state, color, phase=0.3, level=0.0)
    with QPainter(surface) as painter:
        draw_halo(painter, QRectF(surface.rect()), frame, transparency=0)

    # Require a visible stroke at display size, not just a bright tip or rounding noise.
    center = HALO_SIZE // 2
    visible = {
        (x - center, y - center)
        for x in range(HALO_SIZE)
        for y in range(HALO_SIZE)
        if abs(surface.pixelColor(x, y).lightness() - color.lightness()) >= 45
    }
    assert len(visible) >= 32
    if state is ApplicationState.PAUSED:
        # Check the two pause bars independently of the surrounding ring.
        for side in (-1, 1):
            rows = {y for x, y in visible if 0 < x * side <= 10 and abs(y) <= 8}
            assert len(rows) >= 6


def test_closing_compact_halo_restores_window_without_interrupting_recording(
    owned_desktops, qapp, qtbot, tmp_path, legacy
):
    core = FakeApplicationController()
    desktop = HereDesktop(qapp, ApplicationUiAdapter(core, tmp_path), settings=legacy)
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    core.set_state(ApplicationState.RECORDING)
    qtbot.waitUntil(desktop.overlay.isVisible)
    window = desktop.main_window
    compact = window.findChild(QAbstractButton, "compactButton")
    assert compact is not None and compact.isVisible()
    compact.click()
    qtbot.waitUntil(desktop.overlay.hasFocus)
    assert not window.isVisible()

    desktop.overlay.close()  # Window-manager close request, as with Alt+F4.

    assert desktop.overlay.isVisible()
    qtbot.waitUntil(window.isVisible)
    assert core.command_log == [] and core.snapshot.state is ApplicationState.RECORDING
    core.complete()
    qtbot.waitUntil(desktop.overlay.terminal_timer.isActive)
    desktop.overlay.terminal_timer.timeout.emit()
    assert window.isVisible() and not desktop.overlay.isVisible()
