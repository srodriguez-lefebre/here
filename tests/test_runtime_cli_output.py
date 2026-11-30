"""Preserve terminal output under the private product log boundary."""

import json
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import REDACTION_CANARIES
from loguru import logger
from memory_fixtures import MEETING_ID, make_session
from typer.testing import CliRunner

OPERATION_ID = "110bd884-7f66-4ebe-a33f-b1eeea5afc6c"


@pytest.fixture
def product_log(tmp_path: Path, monkeypatch):
    from here.logging_setup import configure_logging

    root = tmp_path / "catalog"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "local"))
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "preferences.ini"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        configure_logging(root)
        logger.bind(stage="capture", operation_id=OPERATION_ID).info("synthetic control")
        yield root / "logs" / "here.log"
    finally:
        logger.remove()


def _assert_private_log(log_path: Path, *private_values: str) -> None:
    logger.complete()
    log = log_path.read_text(encoding="utf-8")
    assert OPERATION_ID in log
    for private in private_values:
        assert private not in log
        assert json.dumps(private)[1:-1] not in log
        assert json.dumps(private, ensure_ascii=False)[1:-1] not in log


@pytest.mark.parametrize(
    ("command", "source", "failure"),
    [
        pytest.param(["devices"], "device", RuntimeError, id="devices"),
        pytest.param(["test", "mic"], "microphone", RuntimeError, id="mic"),
        pytest.param(["test", "os"], "system audio", OSError, id="os"),
    ],
)
def test_audio_diagnostic_reports_safe_failure(
    command, source, failure, tmp_path: Path, monkeypatch, product_log: Path
):
    from here import cli

    private = (*REDACTION_CANARIES.values(), str(tmp_path / "private-device.txt"), "0.8731")
    calls = []

    def fail_diagnostic(*args, **kwargs):
        calls.append((args, kwargs))
        raise failure(" | ".join(private))

    monkeypatch.setattr(cli, "get_windows_audio_devices", fail_diagnostic)
    monkeypatch.setattr(cli, "test_windows_audio_signal", fail_diagnostic)
    result = CliRunner().invoke(cli.app, command)

    expected_calls = (
        [((), {})] if command == ["devices"] else [((source,), {"duration_seconds": 3})]
    )
    assert calls == expected_calls
    assert result.exit_code == 1
    assert result.stdout == ""
    _assert_private_log(product_log, *private)
    for value in private:
        assert value not in result.stderr
    feedback = result.stderr.casefold()
    assert source in feedback
    assert "failed" in feedback


@pytest.mark.parametrize(
    ("command", "source"),
    [
        (["devices"], "microphone"),
        (["test", "mic"], "microphone"),
        (["test", "os"], "system audio"),
    ],
    ids=["devices", "mic", "os"],
)
def test_audio_diagnostic_keeps_intentional_success_output(
    command, source, monkeypatch, product_log: Path
):
    from here import cli
    from here.recording.diagnostics import AudioDeviceInfo, SignalTestResult

    name = REDACTION_CANARIES["device_name"]
    device = AudioDeviceInfo(source=source, name=name, index=7, sample_rate=48000, channels=2)
    monkeypatch.setattr(cli, "get_windows_audio_devices", lambda: [device])
    monkeypatch.setattr(
        cli,
        "test_windows_audio_signal",
        lambda source, duration_seconds: SignalTestResult(
            source, device, duration_seconds, 0.8731, 0.125, True
        ),
    )
    result = CliRunner().invoke(cli.app, command)

    expected = f"{source}: {name} (index=7, 2 channel(s), 48000 Hz)\n"
    if command[0] == "test":
        expected += "duration=3.0s peak=0.8731 rms=0.1250 status=signal detected\n"
    assert result.exit_code == 0, result.output
    assert result.stdout == expected
    assert result.stderr == ""
    _assert_private_log(product_log, name, "0.8731")


@pytest.mark.parametrize("command", ["record", "trans"])
def test_capture_cli_reports_known_missing_credential(
    command, tmp_path: Path, monkeypatch, product_log: Path
):
    from here import cli
    from here.application import controller, processing
    from here.config.settings import ProviderConfigurationError

    location = str(tmp_path / "private-provider-settings")
    value = REDACTION_CANARIES["credential"]
    calls = []

    def missing_key():
        calls.append(command)
        raise ProviderConfigurationError(f"synthetic error: {location} {value}")

    monkeypatch.setattr(controller, "require_provider_key", missing_key)
    monkeypatch.setattr(processing, "require_provider_key", missing_key)
    args = [command]
    if command == "trans":
        source = tmp_path / "input.wav"
        source.write_bytes(b"unread synthetic input")
        args.append(str(source))
    result = CliRunner().invoke(cli.app, [*args, "--output-dir", str(tmp_path / "output")])

    assert calls == [command]
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    for private in (location, value, "synthetic error"):
        assert private not in result.stderr
    _assert_private_log(product_log, location, value, "synthetic error")
    assert "OPENAI_API_KEY" in result.stderr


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
    assert result.stdout == ""
    assert "OPENAI_API_KEY" not in result.stderr
    log = (root / "logs" / "here.log").read_text(encoding="utf-8")
    assert OPERATION_ID in log
    for private in (canary, str(source)):
        assert private not in result.output
        assert private not in log
        assert json.dumps(private)[1:-1] not in log
    assert "Transcription failed." in result.stderr
