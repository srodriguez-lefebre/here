"""M5 startup reports unusable preferences without replacing or leaking them."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import REDACTION_CANARIES
from loguru import logger

_DIAGNOSTIC_CANARY = REDACTION_CANARIES["credential"]
_COMMAND_OUTPUT = '{"status":"ok"}\n'


@pytest.fixture
def fixed_preferences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    local_data = tmp_path / "per user"
    monkeypatch.setenv("LOCALAPPDATA", str(local_data))
    monkeypatch.setenv("XDG_DATA_HOME", str(local_data))
    path = local_data / "here" / "settings.json"
    path.parent.mkdir(parents=True)
    return path


def test_unknown_log_level_makes_saved_preferences_unreadable(fixed_preferences: Path):
    from here.config.preferences import PreferencesService, SettingsUnreadable

    original = json.dumps({"schema_version": 1, "log_level": "INVALID_M5_LEVEL"}).encode()
    fixed_preferences.write_bytes(original)

    with pytest.raises(SettingsUnreadable):
        PreferencesService().load()

    assert fixed_preferences.read_bytes() == original


def test_default_and_supported_log_level_round_trip(fixed_preferences: Path):
    from here.config.preferences import PreferencesService

    service = PreferencesService()
    assert service.load().log_level == "INFO"
    assert not fixed_preferences.exists()
    service.update(log_level="WARNING")
    assert PreferencesService().load().log_level == "WARNING"
    assert json.loads(fixed_preferences.read_bytes())["log_level"] == "WARNING"


@pytest.mark.parametrize(
    ("entry_name", "callback_name"),
    (("cli_main", "app"), ("record_main", "record_app")),
)
def test_console_warns_with_valid_override_and_preserves_command_output(
    tmp_path: Path,
    fixed_preferences: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    entry_name: str,
    callback_name: str,
):
    from here import cli, distribution, entrypoints
    from here.config.paths import get_data_dir

    root = tmp_path / "authorized library"
    root.mkdir()
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "preferences.ini"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    original = f'{{"schema_version": 1, "{_DIAGNOSTIC_CANARY}":'.encode()
    fixed_preferences.write_bytes(original)

    monkeypatch.setattr(sys, "argv", ["here"])
    monkeypatch.setattr(distribution, "ApplicationMutex", nullcontext)
    monkeypatch.setattr(logger, "_core", type(logger._core)())

    def command() -> None:
        assert get_data_dir() == root
        sys.stdout.write(_COMMAND_OUTPUT)

    monkeypatch.setattr(cli, callback_name, command)
    try:
        getattr(entrypoints, entry_name)()
    finally:
        logger.remove()

    output = capsys.readouterr()
    assert output.out == _COMMAND_OUTPUT
    assert _DIAGNOSTIC_CANARY not in output.err
    assert str(fixed_preferences) not in output.err
    assert fixed_preferences.read_bytes() == original
    assert "settings" in output.err.casefold() or "ajustes" in output.err.casefold()
