"""Exercise the standalone first-run dialog with synthetic inputs."""

import re
from html import unescape
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import REDACTION_CANARIES
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractButton, QDialog, QLabel, QTextEdit


def _visible_copy(dialog: QDialog) -> str:
    labels = [
        unescape(re.sub(r"<[^>]*>", " ", label.text()))
        for label in dialog.findChildren(QLabel)
        if label.isVisibleTo(dialog)
    ]
    text_widgets = [
        widget.toPlainText()
        for widget in dialog.findChildren(QTextEdit)
        if widget.isVisibleTo(dialog)
    ]
    return "\n".join((*labels, *text_widgets))


@pytest.mark.parametrize(
    ("credential_available", "status"),
    (
        (True, r"disponible|configurada|detectada"),
        (False, r"ausente|no (?:disponible|configurada|detectada)|sin (?:clave|credencial)"),
    ),
)
def test_first_run_explains_paths_local_work_and_explicit_provider_use(
    qtbot, tmp_path: Path, monkeypatch, credential_available: bool, status: str
):
    from here.ui.first_run import FirstRunDialog

    data = tmp_path / "Biblioteca sintética"
    sessions = tmp_path / "Grabaciones sintéticas"
    fake_key = REDACTION_CANARIES["credential"]
    monkeypatch.setenv("OPENAI_API_KEY", fake_key)
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    dialog = FirstRunDialog(data, sessions, credential_available=credential_available)
    qtbot.addWidget(dialog)
    dialog.show()

    copy = _visible_copy(dialog)
    assert str(data) in copy
    assert str(sessions) in copy
    assert fake_key not in copy
    assert re.search(status, copy, re.IGNORECASE)
    assert re.search(r"grab\w*", copy, re.IGNORECASE)
    assert re.search(r"recuper\w*", copy, re.IGNORECASE)
    assert re.search(r"local\w*", copy, re.IGNORECASE)
    assert re.search(r"OpenAI", copy, re.IGNORECASE)
    assert re.search(r"audio", copy, re.IGNORECASE)
    assert re.search(r"texto", copy, re.IGNORECASE)
    assert re.search(
        r"expl[ií]cit\w*|(?:solo|únicamente)\s+(?:si|cuando|al)|\bsi eliges\b",
        copy,
        re.IGNORECASE,
    )
    assert not data.exists() and not sessions.exists()


def test_first_run_continue_is_keyboard_reachable_and_accepts(qtbot, tmp_path: Path):
    from here.ui.first_run import FirstRunDialog

    dialog = FirstRunDialog(
        tmp_path / "library",
        tmp_path / "sessions",
        credential_available=False,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    (continue_button,) = [
        button
        for button in dialog.findChildren(QAbstractButton)
        if button.isVisibleTo(dialog) and button.text().replace("&", "") == "Continuar"
    ]
    assert continue_button.isEnabled()
    for _ in range(12):
        if dialog.focusWidget() is continue_button:
            break
        qtbot.keyClick(dialog.focusWidget() or dialog, Qt.Key.Key_Tab)
    assert dialog.focusWidget() is continue_button
    with qtbot.waitSignal(dialog.accepted):
        qtbot.keyClick(continue_button, Qt.Key.Key_Space)
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_first_run_discloses_audio_sent_during_capture(qtbot, tmp_path: Path):
    from here.ui.first_run import FirstRunDialog

    dialog = FirstRunDialog(
        tmp_path / "library",
        tmp_path / "sessions",
        credential_available=True,
    )
    qtbot.addWidget(dialog)
    dialog.show()

    disclosures = _visible_copy(dialog).casefold().splitlines()
    assert any(
        re.search(r"guard\w*|almacen\w*", paragraph)
        and re.search(r"local\w*|equipo|disco", paragraph)
        for paragraph in disclosures
    ), "The first-run copy should identify local storage"
    assert any(
        re.search(r"(?:inici|empez|comenz)\w*[^.!?]*grab\w*|\bal grabar\b", paragraph)
        and re.search(r"envi\w*", paragraph)
        and "audio" in paragraph
        and "openai" in paragraph
        and re.search(
            r"en vivo|durante (?:la )?(?:grabaci[oó]n|captura)|"
            r"mientras (?:se )?grab\w*|en segundo plano|antes de detener",
            paragraph,
        )
        for paragraph in disclosures
    ), "Starting a recording should be disclosed as sending audio to OpenAI during capture"
