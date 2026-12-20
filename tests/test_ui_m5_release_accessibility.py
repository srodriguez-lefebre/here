"""Offscreen keyboard and theme checks for the release accessibility matrix."""

from __future__ import annotations

import pytest
from here.ui.bridge import BackgroundJobs
from here.ui.first_run import FirstRunDialog
from here.ui.settings import SettingsDialog
from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible, QColor, QPalette
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QLineEdit, QPushButton
from test_ui_intelligence import ui_intelligence as ui_intelligence
from test_ui_library import _detail, _luminance, _open_detail, dto, library  # noqa: F401

pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def first_run(qtbot, tmp_path):
    dialog = FirstRunDialog(tmp_path / "library", tmp_path / "sessions", credential_available=False)
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


@pytest.fixture
def settings(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "library"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    parent = QLabel()
    qtbot.addWidget(parent)
    jobs = BackgroundJobs()
    dialog = SettingsDialog(tmp_path / "library", jobs, device_names=tuple, parent=parent)
    qtbot.addWidget(dialog)
    dialog.show()
    yield dialog
    jobs.close()


@pytest.fixture
def ask(ui_intelligence):
    create, *_ = ui_intelligence
    return create()


def _button(screen, caption):
    (button,) = [
        candidate
        for candidate in screen.findChildren(QPushButton)
        if candidate.isVisibleTo(screen) and candidate.text().replace("&", "") == caption
    ]
    return button


def _name(control):
    interface = QAccessible.queryAccessibleInterface(control)
    assert interface is not None
    return interface.text(QAccessible.Text.Name).strip()


def _activate(screen, qtbot):
    window = screen.window()
    QApplication.setActiveWindow(window)
    qtbot.waitUntil(window.isActiveWindow)


def _tab_through(screen, qtbot, expected):
    remaining = list(expected)
    for _ in range(60):
        before = screen.focusWidget()
        qtbot.keyClick(before or screen, Qt.Key.Key_Tab)
        focused = screen.focusWidget()
        if focused is remaining[0]:
            remaining.pop(0)
            if not remaining:
                return
        else:
            assert focused not in remaining, "Tab reached a later control out of order"
    pytest.fail(f"Tab did not reach the remaining controls: {[_name(w) for w in remaining]}")


def test_settings_preferences_have_spoken_labels_and_follow_form_order(settings, qtbot):
    (model,) = settings.findChildren(QLineEdit)
    mode, log_level = settings.findChildren(QComboBox)
    tray, *_ = settings.findChildren(QCheckBox)
    save = _button(settings, "Guardar y cerrar")
    cancel = _button(settings, "Cancelar")
    export = _button(settings, "Exportar diagnóstico…")

    for control, description in (
        (mode, "modo de inteligencia"),
        (model, "modelo del proveedor"),
        (log_level, "nivel de registro"),
        (tray, "bandeja"),
        (save, "guardar y cerrar"),
        (cancel, "cancelar"),
        (export, "exportar diagnóstico"),
    ):
        assert description in _name(control).casefold()

    _activate(settings, qtbot)
    mode.setFocus()
    qtbot.waitUntil(mode.hasFocus)
    _tab_through(settings, qtbot, (model, log_level, tray, export, cancel, save))


def test_ask_scope_input_mode_and_submit_are_named_and_keyboard_reachable(ask, qtbot):
    (scope,) = ask.findChildren(QCheckBox)
    (question,) = ask.findChildren(QLineEdit)
    (mode,) = ask.findChildren(QComboBox)
    submit = _button(ask, "Preguntar")

    for control, description in (
        (scope, "toda la biblioteca"),
        (question, "pregunta"),
        (mode, "modo"),
        (submit, "preguntar"),
    ):
        assert description in _name(control).casefold()

    _activate(ask, qtbot)
    scope.setFocus()
    qtbot.waitUntil(scope.hasFocus)
    _tab_through(ask, qtbot, (question, mode, submit))


def _apply_theme(screen, dark):
    palette = QPalette(screen.palette())
    foreground, background = ("#f0f0f0", "#212121") if dark else ("#212121", "#f0f0f0")
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(role, QColor(foreground))
    for role in (QPalette.ColorRole.Window, QPalette.ColorRole.Base, QPalette.ColorRole.Button):
        palette.setColor(role, QColor(background))
    screen.setPalette(palette)


def _assert_text_contrast(control, foreground, background):
    palette = control.palette()
    low, high = sorted(_luminance(palette.color(role)) for role in (foreground, background))
    assert (high + 0.05) / (low + 0.05) >= 4.5, f"Low text contrast in {_name(control)!r}"


@pytest.mark.parametrize("dark", (False, True), ids=("light", "dark"))
@pytest.mark.parametrize(
    ("screen_name", "caption"),
    (
        ("first_run", "Continuar"),
        ("settings", "Exportar diagnóstico…"),
        ("library", "Iniciar grabación"),
        ("detail", "Reuniones"),
        ("ask", "Preguntar"),
    ),
)
def test_keyboard_focus_changes_rendering_in_both_themes(
    request, qtbot, screen_name, caption, dark
):
    if screen_name in {"library", "detail"}:
        library = request.getfixturevalue("library")
        screen = _open_detail(library, qtbot, _detail()) if screen_name == "detail" else library[2]
    else:
        screen = request.getfixturevalue(screen_name)
    _apply_theme(screen, dark)
    _activate(screen, qtbot)
    button = _button(screen, caption)
    assert _name(button)
    if screen_name == "detail":
        assert _name(button) == "Cerrar detalle de reunión"
    _assert_text_contrast(button, QPalette.ColorRole.ButtonText, QPalette.ColorRole.Button)
    for label in screen.findChildren(QLabel):
        if label.isVisibleTo(screen) and label.text().strip():
            _assert_text_contrast(label, label.foregroundRole(), label.backgroundRole())

    for field in screen.findChildren(QLineEdit):
        if field.isVisibleTo(screen) and field.isEnabled():
            _assert_text_contrast(field, QPalette.ColorRole.Text, QPalette.ColorRole.Base)

    button.clearFocus()
    assert not button.hasFocus()
    blurred = button.grab().toImage()
    assert not blurred.isNull()

    _tab_through(screen, qtbot, (button,))
    assert button.hasFocus()
    focused = button.grab().toImage()
    assert not focused.isNull()
    assert focused != blurred, f"No rendered keyboard-focus cue for {caption!r}"
