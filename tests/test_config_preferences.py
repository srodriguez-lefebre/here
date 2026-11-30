import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from here.config import paths, settings


@pytest.fixture
def fixed_file(tmp_path, monkeypatch):
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("INTELLIGENCE_MODEL", raising=False)
    monkeypatch.delenv("INTELLIGENCE_MODE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    monkeypatch.setattr(
        paths, "sys", type("Windows", (), {"platform": "win32", "frozen": True})
    )
    return tmp_path / "user" / "here" / "settings.json"


def test_stored_model_respects_process_and_dotenv_precedence(fixed_file, tmp_path, monkeypatch):
    fixed_file.parent.mkdir(parents=True)
    fixed_file.write_text(json.dumps({"schema_version": 1, "intelligence_model": "saved-model"}))

    configured = settings.get_settings()
    assert configured.OPENAI_API_KEY is None
    assert configured.INTELLIGENCE_MODE == "local"
    assert configured.INTELLIGENCE_MODEL == "saved-model"

    dotenv = tmp_path / "explicit.env"
    dotenv.write_text("INTELLIGENCE_MODEL=dotenv-model\n")
    monkeypatch.setenv("HERE_ENV_FILE", str(dotenv))
    assert settings.get_settings().INTELLIGENCE_MODEL == "dotenv-model"
    monkeypatch.setenv("INTELLIGENCE_MODEL", "process-model")
    assert settings.get_settings().INTELLIGENCE_MODEL == "process-model"


def test_bootstrap_defaults_are_keyless_and_read_only(fixed_file):
    configured = settings.get_settings()
    assert configured.OPENAI_API_KEY is None
    assert configured.INTELLIGENCE_MODE == "local"
    assert configured.INTELLIGENCE_MODEL == "gpt-6-luna"
    assert configured.TRANSCRIPTIONS_DIR == fixed_file.parent / "sessions"
    assert not fixed_file.parent.exists()


def test_preferences_snapshot_refreshes_at_operation_boundary(fixed_file, tmp_path):
    fixed_file.parent.mkdir(parents=True)
    first_library = tmp_path / "first-library"
    next_library = tmp_path / "next-library"

    def write(root, model):
        temporary = fixed_file.with_suffix(".staged")
        temporary.write_text(
            json.dumps({"schema_version": 1, "data_dir": str(root), "intelligence_model": model})
        )
        temporary.replace(fixed_file)

    write(first_library, "first-model")

    @settings.settings_operation
    def operation():
        captured = settings.get_settings()
        assert captured.TRANSCRIPTIONS_DIR == first_library / "sessions"
        assert captured.INTELLIGENCE_MODEL == "first-model"
        write(next_library, "next-model")
        assert settings.get_settings() is captured

    operation()
    assert settings.get_settings().TRANSCRIPTIONS_DIR == next_library / "sessions"
    assert settings.get_settings().INTELLIGENCE_MODEL == "next-model"


def test_missing_preferences_are_read_only_and_first_save_stays_at_fixed_anchor(
    fixed_file, tmp_path, monkeypatch
):
    from here.config.paths import get_preferences_path
    from here.config.preferences import PreferencesService

    library = tmp_path / "new-library"
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "runtime-override"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "legacy.ini"))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-preferences-credential")
    assert get_preferences_path() == fixed_file

    service = PreferencesService()
    default = service.load()
    assert default.schema_version == 1
    assert default.data_dir is None
    assert default.accent == "#6c63ff"
    assert default.close_to_tray is False
    assert default.launch_at_login is False
    assert default.intelligence_mode == "local"
    assert default.log_level == "INFO"
    assert default.retention == "manual"
    assert not fixed_file.exists()

    service.update(data_dir=library, accent="#123456")
    persisted = json.loads(fixed_file.read_bytes())
    assert persisted["data_dir"] == str(library)
    assert persisted["accent"] == "#123456"
    assert "OPENAI_API_KEY" not in persisted
    assert b"synthetic-preferences-credential" not in fixed_file.read_bytes()
    assert not library.exists()
    assert not (tmp_path / "legacy.ini").exists()
    assert PreferencesService().load().data_dir == library


def test_unreadable_fixed_file_remains_intact(fixed_file):
    from here.config.preferences import PreferencesService, SettingsUnreadable

    fixed_file.parent.mkdir(parents=True)
    original = b'{"schema_version": 1, "accent": "#123456"}'
    fixed_file.write_bytes(original)
    service = PreferencesService()
    original_open = Path.open

    def deny_settings_read(path, *args, **kwargs):
        if path == fixed_file:
            raise PermissionError("synthetic denied preferences")
        return original_open(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", deny_settings_read)
        with pytest.raises(SettingsUnreadable):
            service.load()
        with pytest.raises(SettingsUnreadable):
            service.update(accent="#654321")

    assert fixed_file.read_bytes() == original


def test_explicit_root_preserves_unreadable_preferences_and_reports_safe_error(
    fixed_file, tmp_path, monkeypatch
):
    override = tmp_path / "runtime-override"
    monkeypatch.setenv("HERE_DATA_DIR", str(override))
    missing = paths.configuration_paths()
    assert missing.data_dir == override
    assert not fixed_file.exists()

    fixed_file.parent.mkdir(parents=True)
    canary = "synthetic-private-preference-value"
    original = b'{"truncated": "' + canary.encode("ascii")
    fixed_file.write_bytes(original)
    unreadable = paths.configuration_paths()

    assert unreadable.data_dir == override
    assert fixed_file.read_bytes() == original
    assert not override.exists()
    diagnostic = unreadable.preferences_error
    assert isinstance(diagnostic, str)
    assert "settings" in diagnostic.casefold()
    assert canary not in diagnostic
    assert str(fixed_file) not in diagnostic
    assert missing.preferences_error is None


def test_failed_replace_keeps_previous_preferences(fixed_file, monkeypatch):
    from here.config.preferences import PreferencesService

    service = PreferencesService()
    service.update(accent="#123456")
    original = fixed_file.read_bytes()
    actual_replace = os.replace

    def deny_settings_replace(source, destination, *args, **kwargs):
        if Path(destination) == fixed_file:
            raise PermissionError("synthetic preferences replace failure")
        return actual_replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", deny_settings_replace)
        with pytest.raises((OSError, ValueError)):
            service.update(accent="#654321")

    assert fixed_file.read_bytes() == original
    assert PreferencesService().load().accent == "#123456"
    service.update(accent="#654321")
    assert PreferencesService().load().accent == "#654321"


def test_disjoint_preference_writers_preserve_each_others_updates(fixed_file, tmp_path):
    from here.config.preferences import PreferencesService

    service = PreferencesService()
    old_library = tmp_path / "old-library"
    relocated = tmp_path / "relocated"
    service.update(data_dir=old_library, accent="#123456")
    ready = Barrier(2, timeout=5)

    def write(**changes):
        writer = PreferencesService()
        assert writer.load().data_dir == old_library
        ready.wait()
        writer.update(**changes)

    with ThreadPoolExecutor(max_workers=2) as workers:
        move = workers.submit(write, data_dir=relocated)
        appearance = workers.submit(write, accent="#654321")
        move.result()
        appearance.result()

    actual = PreferencesService().load()
    assert actual.data_dir == relocated
    assert actual.accent == "#654321"
    assert paths.get_data_dir() == relocated


def test_activate_library_publishes_root_and_dotenv_without_losing_appearance(
    fixed_file, tmp_path, monkeypatch
):
    from here.config.preferences import PreferencesService

    original_root = tmp_path / "old-library"
    new_root = tmp_path / "new-library"
    previous_dotenv = tmp_path / "previous-source" / ".env"
    effective_dotenv = original_root / ".env"
    service = PreferencesService()
    expected = service.update(data_dir=original_root, implicit_env_file=previous_dotenv)
    PreferencesService().update(accent="#123456")

    replacements = []
    actual_replace = os.replace

    def record_snapshot(source, destination, *args, **kwargs):
        if Path(destination) == fixed_file:
            replacements.append(json.loads(Path(source).read_bytes()))
        return actual_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", record_snapshot)
    actual = service.activate_library(new_root, effective_dotenv, expected=expected)

    assert actual == PreferencesService().load()
    assert actual.data_dir == new_root
    assert actual.implicit_env_file == effective_dotenv
    assert actual.accent == "#123456"
    assert replacements == [json.loads(fixed_file.read_bytes())]
    assert not original_root.exists()
    assert not new_root.exists()


@pytest.mark.parametrize("changed_field", ["data_dir", "implicit_env_file"])
def test_activate_library_rejects_changed_root_or_dotenv(fixed_file, tmp_path, changed_field):
    from here.config.preferences import PreferencesService

    original_root = tmp_path / "old-library"
    new_root = tmp_path / "new-library"
    service = PreferencesService()
    expected = service.update(data_dir=original_root, implicit_env_file=original_root / ".env")
    latest = PreferencesService().update(**{changed_field: tmp_path / "concurrent-change"})
    latest_bytes = fixed_file.read_bytes()

    activate = service.activate_library
    from here.config.preferences import PreferencesConflict

    with pytest.raises(PreferencesConflict):
        activate(new_root, original_root / ".env", expected=expected)

    assert fixed_file.read_bytes() == latest_bytes
    assert service.load() == latest
    assert not original_root.exists()
    assert not new_root.exists()
