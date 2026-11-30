"""Preserve terminal output under the private product log boundary."""

import json
from pathlib import Path

from fixtures.m5_settings_cases import REDACTION_CANARIES
from loguru import logger
from memory_fixtures import MEETING_ID, make_session
from typer.testing import CliRunner

OPERATION_ID = "110bd884-7f66-4ebe-a33f-b1eeea5afc6c"


def test_memory_show_keeps_user_output_out_of_product_logs(tmp_path: Path, monkeypatch):
    from here.cli import app
    from here.logging_setup import configure_logging
    from here.memory.models import MeetingPatch
    from here.memory.service import MemoryService

    root = tmp_path / "catalog"
    local_settings = tmp_path / "local settings"
    monkeypatch.setenv("LOCALAPPDATA", str(local_settings))
    monkeypatch.setenv("XDG_DATA_HOME", str(local_settings))
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "preferences.ini"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    title = REDACTION_CANARIES["title"]
    passage = REDACTION_CANARIES["transcript"]
    source = make_session(
        tmp_path / "private synthetic recording",
        meeting_id=MEETING_ID,
        transcript_text=passage,
        segments=[{"text": passage, "start": 0.0, "end": 1.0}],
    )
    memory = MemoryService(root)
    memory.ingest_session(source.directory)
    shown = memory.show(MEETING_ID)
    assert shown is not None
    memory.update_meeting(MEETING_ID, MeetingPatch(title=title), shown["meeting"]["row_version"])

    monkeypatch.setattr(logger, "_core", type(logger._core)())
    runner = CliRunner()
    args = ["memory", "show", MEETING_ID]
    try:
        configure_logging(root)
        logger.bind(stage="search", operation_id=OPERATION_ID).info("synthetic control")
        structured = runner.invoke(app, [*args, "--json"])
        plain = runner.invoke(app, args)
        logger.complete()
    finally:
        logger.remove()

    assert structured.exit_code == 0, structured.output
    payload = json.loads(structured.stdout)
    assert payload["meeting"]["id"] == MEETING_ID
    assert payload["meeting"]["title"] == title
    assert payload["segments"][0]["text"] == passage

    log = (root / "logs" / "here.log").read_text(encoding="utf-8")
    assert OPERATION_ID in log
    for private in (title, passage, str(root), str(source.directory)):
        assert private not in log
        assert json.dumps(private)[1:-1] not in log

    assert plain.exit_code == 0, plain.output
    assert title in plain.output
    assert passage in plain.output


def test_trans_reports_safe_failure_with_product_logging_enabled(tmp_path: Path, monkeypatch):
    from here import cli
    from here.logging_setup import configure_logging

    root = tmp_path / "catalog"
    source = tmp_path / "private synthetic input.wav"
    source.write_bytes(b"synthetic input")
    destination = tmp_path / "transcriptions"
    canary = REDACTION_CANARIES["transcript"]
    attempts: list[tuple[Path, Path]] = []

    def fail_transcription(audio_path: Path, output_dir: Path) -> None:
        attempts.append((audio_path, output_dir))
        raise RuntimeError(f"{canary} {audio_path}")

    monkeypatch.setattr(cli, "_transcribe_audio_path", fail_transcription)
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        configure_logging(root)
        logger.bind(stage="transcription", operation_id=OPERATION_ID).info("synthetic control")
        result = CliRunner().invoke(
            cli.app, ["trans", str(source), "--output-dir", str(destination)]
        )
        logger.complete()
    finally:
        logger.remove()

    assert attempts == [(source, destination)]
    assert result.exit_code == 1, result.output
    log = (root / "logs" / "here.log").read_text(encoding="utf-8")
    assert OPERATION_ID in log
    for private in (canary, str(source)):
        assert private not in result.output
        assert private not in log
        assert json.dumps(private)[1:-1] not in log
    assert "Transcription failed." in result.stderr
