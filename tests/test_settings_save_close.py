"""The Settings dialog closes only on a successful save or an explicit cancellation."""

import pytest
from here.config.preferences import PreferencesService
from here.ui.bridge import BackgroundJobs
from here.ui.settings import SettingsDialog
from PySide6.QtWidgets import QCheckBox, QDialog, QLabel, QLineEdit, QPushButton, QWidget
from test_ui_settings import _isolate_settings


@pytest.fixture
def settings(qtbot, monkeypatch, tmp_path):
    _isolate_settings(monkeypatch, tmp_path)
    original = PreferencesService().update(intelligence_model="synthetic-original")
    parent = QWidget()
    qtbot.addWidget(parent)
    jobs = BackgroundJobs()
    dialog = SettingsDialog(tmp_path / "library", jobs, device_names=tuple, parent=parent)
    finished = []
    dialog.finished.connect(finished.append)
    dialog.open()
    yield dialog, original, finished
    jobs.close()


def _button(dialog, caption):
    buttons = [b for b in dialog.findChildren(QPushButton) if b.isVisible()]
    assert not {"Guardar ajustes", "Cerrar"}.intersection(b.text() for b in buttons)
    (button,) = [b for b in buttons if b.text() == caption]
    assert button.isEnabled()
    return button


def test_save_and_close_commits_edits_and_updates_tray_before_finishing(settings):
    dialog, original, finished = settings
    events = []
    dialog.closeToTraySaved.connect(lambda enabled: events.append(("tray", enabled)))
    dialog.finished.connect(lambda code: events.append(("finished", code)))
    (tray,) = [c for c in dialog.findChildren(QCheckBox) if "bandeja" in c.text()]
    tray.setChecked(True)
    dialog.findChild(QLineEdit).setText("synthetic-edited")
    assert PreferencesService().load() == original
    _button(dialog, "Guardar y cerrar").click()
    assert finished == [QDialog.DialogCode.Accepted]
    assert events == [("tray", True), ("finished", QDialog.DialogCode.Accepted)]
    assert PreferencesService().load() == original.model_copy(
        update={"intelligence_model": "synthetic-edited", "close_to_tray": True}
    )


@pytest.mark.parametrize(
    ("button", "result"),
    [("Cancelar", QDialog.DialogCode.Rejected), ("Guardar y cerrar", QDialog.DialogCode.Accepted)],
)
def test_cancel_discards_edits_and_unchanged_save_closes_without_writing(
    settings, monkeypatch, button, result
):
    dialog, original, finished = settings
    if button == "Cancelar":
        dialog.findChild(QLineEdit).setText("synthetic-discarded")
    monkeypatch.setattr(
        PreferencesService, "update", lambda *_a, **_kw: pytest.fail("Unexpected settings write")
    )
    _button(dialog, button).click()
    assert finished == [result]
    assert PreferencesService().load() == original


@pytest.mark.parametrize(
    ("value", "message"),
    [("   ", "Ingresá un modelo"), ("synthetic-retry", "No se pudieron guardar")],
)
def test_failed_save_keeps_dialog_and_draft_open_for_retry(settings, monkeypatch, value, message):
    dialog, original, finished = settings
    model = dialog.findChild(QLineEdit)
    model.setText(value)
    save = _button(dialog, "Guardar y cerrar")

    def unavailable(*_args, **_kwargs):
        raise OSError("Synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(PreferencesService, "update", unavailable)
        save.click()
    assert not finished and dialog.isVisible()
    assert any(
        message in label.text() and label.isVisible() for label in dialog.findChildren(QLabel)
    )
    assert PreferencesService().load() == original and model.text() == value
    model.setText("synthetic-retried")
    save.click()
    assert finished == [QDialog.DialogCode.Accepted]
    assert PreferencesService().load().intelligence_model == "synthetic-retried"
