"""Exercise the non-secret preferences editor through the production Settings action."""

import re

import pytest
from here.config.paths import get_preferences_path
from here.config.preferences import PreferencesService
from here.config.settings import get_settings, settings_operation
from here.ui.gui import create_production_desktop
from here.ui.preferences_editor import PreferencesEditor
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QPushButton, QVBoxLayout, QWidget
from test_ui_settings import _activate, _isolate_settings, _visible_labels

pytestmark = pytest.mark.usefixtures("owned_desktops")

SETTINGS = r"^(ajustes|settings)(…|\.\.\.)?$"
CANCEL = r"^(cancelar|cancel|cerrar)$"
SAVE = r"^(guardar( ajustes)?|save( settings)?)$"


def _choice(dialog, title):
    matches = [
        combo
        for combo in dialog.findChildren(QComboBox)
        if combo.isVisible() and title in _option_values(combo, combo.currentIndex())
    ]
    assert len(matches) == 1, f"Settings must show the currently saved choice {title!r}"
    return matches[0]


def _option_values(combo, row):
    return {
        str(combo.itemText(row)).strip().casefold(),
        str(combo.itemData(row)).strip().casefold(),
    }


def _set_choice(combo, *choices):
    indices = [
        row
        for row in range(combo.count())
        if _option_values(combo, row).intersection(choices)
    ]
    assert len(indices) == 1, f"Expected one option for {choices!r}"
    combo.setCurrentIndex(indices[0])


@settings_operation
def _effective_intelligence():
    settings = get_settings()
    return settings.INTELLIGENCE_MODE, settings.INTELLIGENCE_MODEL


def test_settings_save_edits_nonsecret_preferences_and_keeps_override_precedence(
    monkeypatch, tmp_path, qtbot
):
    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    monkeypatch.delenv("INTELLIGENCE_MODE", raising=False)
    monkeypatch.delenv("INTELLIGENCE_MODEL", raising=False)
    credential = "synthetic-editor-key"
    monkeypatch.setenv("OPENAI_API_KEY", credential)
    root = tmp_path / "settings library"
    root.mkdir()
    service = PreferencesService()
    original = service.update(
        data_dir=root,
        accent="#19aa75",
        intelligence_mode="local",
        intelligence_model="gpt-6-luna",
        log_level="INFO",
    )
    fixed = get_preferences_path()
    original_bytes = fixed.read_bytes()

    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)

    def edit():
        _activate(qtbot, SETTINGS)
        dialog = QApplication.activeModalWidget()
        assert dialog is not None
        mode = _choice(dialog, "local")
        log_level = _choice(dialog, "info")
        models = [
            field
            for field in dialog.findChildren(QLineEdit)
            if field.isVisible() and field.text() == original.intelligence_model
        ]
        assert len(models) == 1, "Settings must show the currently saved model"
        assert credential not in _visible_labels()
        assert all(credential not in field.text() for field in dialog.findChildren(QLineEdit))
        _set_choice(mode, "provider", "proveedor")
        models[0].setText("synthetic-editor-model")
        _set_choice(log_level, "debug")
        assert fixed.read_bytes() == original_bytes

    edit()
    _activate(qtbot, CANCEL)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    assert fixed.read_bytes() == original_bytes

    edit()
    _activate(qtbot, SAVE)
    expected = original.model_copy(
        update={
            "intelligence_mode": "provider",
            "intelligence_model": "synthetic-editor-model",
            "log_level": "DEBUG",
        }
    )
    qtbot.waitUntil(lambda: service.load() == expected)
    assert credential.encode() not in fixed.read_bytes()
    assert not (root / "settings.json").exists()
    assert _effective_intelligence() == ("provider", "synthetic-editor-model")

    env = tmp_path / "synthetic-overrides.env"
    env.write_text("INTELLIGENCE_MODE=provider\nINTELLIGENCE_MODEL=synthetic-dotenv-model\n",
                   encoding="utf-8")
    monkeypatch.setenv("HERE_ENV_FILE", str(env))
    monkeypatch.setenv("INTELLIGENCE_MODE", "local")
    assert _effective_intelligence() == ("local", "synthetic-dotenv-model")
    assert service.load() == expected


def test_open_preferences_editors_preserve_disjoint_changes(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    service = PreferencesService()
    original = service.update(
        data_dir=tmp_path / "library",
        implicit_env_file=tmp_path / "absent.env",
        accent="#19aa75",
        intelligence_mode="local",
        intelligence_model="gpt-6-luna",
        log_level="INFO",
    )
    fixed = get_preferences_path()
    original_bytes = fixed.read_bytes()

    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    first = PreferencesEditor(window)
    second = PreferencesEditor(window)
    layout.addWidget(first)
    layout.addWidget(second)
    window.show()

    def save(editor):
        buttons = [
            button
            for button in editor.findChildren(QPushButton)
            if button.isVisible() and re.fullmatch(SAVE, button.text(), re.IGNORECASE)
        ]
        assert len(buttons) == 1
        buttons[0].click()

    _set_choice(_choice(first, "local"), "provider", "proveedor")
    _set_choice(_choice(first, "info"), "debug")
    assert fixed.read_bytes() == original_bytes

    save(first)
    after_first = original.model_copy(
        update={"intelligence_mode": "provider", "log_level": "DEBUG"}
    )
    assert service.load() == after_first
    after_first_bytes = fixed.read_bytes()

    models = second.findChildren(QLineEdit)
    assert len(models) == 1
    assert models[0].text() == original.intelligence_model
    models[0].setText("synthetic-second-editor-model")
    assert fixed.read_bytes() == after_first_bytes

    save(second)
    assert service.load() == after_first.model_copy(
        update={"intelligence_model": "synthetic-second-editor-model"}
    ), "Saving only the model must preserve the mode and log level saved by another editor"
