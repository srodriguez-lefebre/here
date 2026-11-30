import sys
from types import SimpleNamespace

import pytest
from here.config import settings


@pytest.mark.parametrize(
    ("platform", "override", "relative"),
    [
        ("win32", True, "local/here/sessions"),
        ("linux", True, "xdg/here/sessions"),
        ("win32", False, "home/AppData/Local/here/sessions"),
        ("linux", False, "home/.local/share/here/sessions"),
    ],
)
def test_optional_key_and_user_paths(tmp_path, monkeypatch, platform, override, relative):
    from here.config import paths

    # Keep platform selection local: background workers share the real sys module.
    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(paths.Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("HERE_DATA_DIR")
    for variable, directory in [("LOCALAPPDATA", "local"), ("XDG_DATA_HOME", "xdg")]:
        monkeypatch.delenv(variable, raising=False)
        if override:
            monkeypatch.setenv(variable, str(tmp_path / directory))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "missing.env"))
    value = settings.Settings()
    assert value.OPENAI_API_KEY is None
    assert value.TRANSCRIPTIONS_DIR == tmp_path / relative


@pytest.mark.parametrize(
    "platform,variable,relative",
    [
        ("win32", "LOCALAPPDATA", "home/AppData/Local/here"),
        ("linux", "XDG_DATA_HOME", "home/.local/share/here"),
    ],
)
def test_empty_user_data_environment_uses_absolute_home_fallback(
    tmp_path, monkeypatch, platform, variable, relative
):
    from here.config import paths

    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform=platform, frozen=True))
    monkeypatch.setattr(paths.Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("HERE_ENV_FILE")
    monkeypatch.setenv(variable, "")
    monkeypatch.chdir(tmp_path)

    expected = tmp_path / relative
    assert paths.get_data_dir() == expected
    assert paths.get_data_dir().is_absolute()
    assert paths.get_env_file() == expected / ".env"
    assert settings.Settings().TRANSCRIPTIONS_DIR == expected / "sessions"
    assert not (tmp_path / "here").exists()


@pytest.mark.parametrize(
    "platform,variable", [("win32", "LOCALAPPDATA"), ("linux", "XDG_DATA_HOME")]
)
def test_user_data_paths_preserve_nonempty_values_and_explicit_overrides(
    tmp_path, monkeypatch, platform, variable
):
    from here.config import paths

    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform=platform, frozen=True))
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("HERE_ENV_FILE")
    user_directory = tmp_path / "user data with spaces"
    monkeypatch.setenv(variable, str(user_directory))
    assert settings.Settings().TRANSCRIPTIONS_DIR == user_directory / "here" / "sessions"
    assert paths.get_env_file() == user_directory / "here" / ".env"

    explicit = tmp_path / "explicit data"
    monkeypatch.setenv("HERE_DATA_DIR", str(explicit))
    monkeypatch.setenv(variable, "")
    assert settings.Settings().TRANSCRIPTIONS_DIR == explicit / "sessions"
    assert paths.get_env_file() == explicit / ".env"
    # An explicitly present empty env-file selection keeps its existing meaning.
    monkeypatch.setenv("HERE_ENV_FILE", "")
    assert paths.get_env_file() == paths.Path("")


def test_effective_file_precedence_and_refresh(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("HERE_ENV_FILE")
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path))
    user = tmp_path / ".env"
    user.write_text("OPENAI_API_KEY=user-placeholder\n")
    assert settings.get_settings().OPENAI_API_KEY.get_secret_value() == "user-placeholder"
    user.write_text("OPENAI_API_KEY=edited-placeholder\n")
    assert settings.get_settings().OPENAI_API_KEY.get_secret_value() == "edited-placeholder"
    explicit = tmp_path / "chosen.env"
    explicit.write_text("OPENAI_API_KEY=explicit-placeholder\n")
    monkeypatch.setenv("HERE_ENV_FILE", str(explicit))
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == "explicit-placeholder"
    monkeypatch.setenv("OPENAI_API_KEY", "process-placeholder")
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == "process-placeholder"


def test_frozen_does_not_fall_back_to_project_env(tmp_path, monkeypatch):
    from here.config.paths import get_env_file

    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delenv("HERE_ENV_FILE")
    assert get_env_file() == tmp_path / ".env"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_default_live_fails_before_temporary_allocation(tmp_path, monkeypatch, key):
    import here.live_processing as live

    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "missing.env"))
    if key is None:
        monkeypatch.delenv("OPENAI_API_KEY")
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(live.tempfile, "mkdtemp", lambda **kw: pytest.fail("allocated temp"))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        live.LiveTranscriptionController(expected_source_count=1)


def test_operation_keeps_configuration_snapshot_then_refreshes(tmp_path, monkeypatch):
    from here.config.settings import settings_operation

    chosen = tmp_path / "selected.env"
    chosen.write_text("TRANSCRIPTION_MODEL=first\n")
    monkeypatch.setenv("HERE_ENV_FILE", str(chosen))

    @settings_operation
    def operation():
        assert settings.get_settings().TRANSCRIPTION_MODEL == "first"
        chosen.write_text("TRANSCRIPTION_MODEL=second\n")
        assert settings.get_settings().TRANSCRIPTION_MODEL == "first"

    operation()
    assert settings.get_settings().TRANSCRIPTION_MODEL == "second"


def test_development_fallback_and_explicit_missing_file(tmp_path, monkeypatch):
    import here.config.paths as paths

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("HERE_ENV_FILE")
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=development-placeholder\n")
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == "development-placeholder"
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "missing.env"))
    assert settings.Settings().OPENAI_API_KEY is None
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(tmp_path / "chosen"))
    assert settings.Settings().TRANSCRIPTIONS_DIR == tmp_path / "chosen"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_default_start_fails_before_capture_or_live_allocation(tmp_path, monkeypatch, key):
    import here.application.controller as controller
    import here.live_processing as live
    from here.application import ApplicationState, HereApplicationController, StartRequest

    if key is None:
        monkeypatch.delenv("OPENAI_API_KEY")
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(controller, "start_recording", lambda *a, **kw: pytest.fail("hardware"))
    monkeypatch.setattr(live.tempfile, "mkdtemp", lambda **kw: pytest.fail("live allocation"))
    instance = HereApplicationController()
    instance.start(StartRequest(output_dir=tmp_path / "sessions"))
    snapshot = instance.wait_until_terminal(2)
    assert snapshot.state is ApplicationState.FAILED
    assert "OPENAI_API_KEY" in snapshot.last_error.message
    assert not (tmp_path / "sessions").exists()


def test_missing_key_retry_keeps_recovery_untouched(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from here.application.processing import SessionProcessor, session_from_audio_file
    from here.transcription.client import TranscriptionResult

    original = tmp_path / "original.wav"
    sf.write(original, np.zeros(80), 8000)
    saved = SessionProcessor(transcribe=lambda *a, **kw: TranscriptionResult("ok", "ok")).process(
        session_from_audio_file(original), tmp_path / "sessions"
    )
    before = {p.name: p.read_bytes() for p in saved.session_dir.iterdir()}
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        SessionProcessor().retry(saved.session_dir)
    assert {p.name: p.read_bytes() for p in saved.session_dir.iterdir()} == before


def test_retry_metadata_uses_current_operation_model(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from here.application.processing import SessionProcessor, session_from_audio_file
    from here.transcription.client import TranscriptionResult

    path = tmp_path / "original.wav"
    sf.write(path, np.zeros(80), 8000)
    processor = SessionProcessor(transcribe=lambda *a, **kw: TranscriptionResult("ok", "ok"))
    first = processor.process(session_from_audio_file(path), tmp_path / "sessions")
    monkeypatch.setenv("TRANSCRIPTION_MODEL", "new-operation-model")
    second = processor.retry(first.session_dir)
    assert second.metadata.transcription_model == "new-operation-model"


@pytest.mark.usefixtures("owned_desktops")
def test_production_gui_opens_without_key_or_provider(tmp_path, monkeypatch, qtbot):
    import here.transcription.client as client
    import here.ui.gui as gui
    from here.ui.app import create_desktop
    from PySide6.QtCore import QSettings

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(client, "OpenAI", lambda **kw: pytest.fail("provider construction"))
    preferences = QSettings(str(tmp_path / "gui.ini"), QSettings.IniFormat)
    monkeypatch.setattr(
        gui,
        "create_desktop",
        lambda app, controller, **kw: create_desktop(app, controller, settings=preferences, **kw),
    )
    desktop = gui.create_production_desktop()
    desktop.show()
    assert desktop.main_window.isVisible()
    desktop.bridge.close()


def test_stored_root_is_selected_before_settings_composition(tmp_path, monkeypatch):
    import json

    from here.config import paths

    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32", frozen=True))
    monkeypatch.delenv("HERE_DATA_DIR")
    anchor = tmp_path / "local-app-data" / "here" / "settings.json"
    anchor.parent.mkdir(parents=True)
    library = tmp_path / "stored library"
    anchor.write_text(json.dumps({"schema_version": 1, "data_dir": str(library)}))
    ini = tmp_path / "isolated.ini"
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(ini))
    monkeypatch.chdir(tmp_path / "local-app-data")

    assert paths.get_data_dir() == library
    assert settings.Settings().TRANSCRIPTIONS_DIR == library / "sessions"
    assert not library.exists()
    assert not ini.exists()

    explicit = tmp_path / "runtime override"
    monkeypatch.setenv("HERE_DATA_DIR", str(explicit))
    assert paths.get_data_dir() == explicit
    assert settings.Settings().TRANSCRIPTIONS_DIR == explicit / "sessions"


@pytest.mark.parametrize("payload", [b'{"schema_version":', b'{"schema_version":999}'])
def test_invalid_fixed_settings_blocks_implicit_root(tmp_path, monkeypatch, payload):
    from here.config import paths

    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32", frozen=True))
    monkeypatch.delenv("HERE_DATA_DIR")
    anchor = tmp_path / "local-app-data" / "here" / "settings.json"
    anchor.parent.mkdir(parents=True)
    anchor.write_bytes(payload)
    before = set(anchor.parent.iterdir())

    with pytest.raises(Exception) as raised:
        paths.get_data_dir()

    from here.config.preferences import SettingsUnreadable

    assert isinstance(raised.value, SettingsUnreadable)
    assert anchor.read_bytes() == payload
    assert set(anchor.parent.iterdir()) == before

    explicit = tmp_path / "runtime override"
    monkeypatch.setenv("HERE_DATA_DIR", str(explicit))
    assert paths.get_data_dir() == explicit
    assert anchor.read_bytes() == payload
    assert not explicit.exists()


@pytest.mark.parametrize(
    ("frozen", "prior_directory"),
    [(True, "old-library"), (False, "development-project")],
)
def test_relocated_library_resolves_legacy_implicit_dotenv(
    tmp_path, monkeypatch, frozen, prior_directory
):
    import json

    from here.config import paths

    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32", frozen=frozen))
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("HERE_ENV_FILE")
    monkeypatch.delenv("OPENAI_API_KEY")
    anchor = tmp_path / "local-app-data" / "here" / "settings.json"
    anchor.parent.mkdir(parents=True)
    (anchor.parent / ".env").write_text("OPENAI_API_KEY=synthetic-default\n")
    prior_source = tmp_path / prior_directory / ".env"
    prior_source.parent.mkdir()
    prior_source.write_text("OPENAI_API_KEY=synthetic-prior\n")
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "development-project")
    library = tmp_path / "relocated"
    library.mkdir()
    destination_dotenv = library / ".env"
    destination_dotenv.write_text("OPENAI_API_KEY=synthetic-destination\n")
    anchor.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "data_dir": str(library),
                "implicit_env_file": str(prior_source),
            }
        )
    )
    other_cwd = tmp_path / "new-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    implicit = anchor.parent / ".env" if frozen else prior_source
    implicit_key = "synthetic-default" if frozen else "synthetic-prior"
    assert paths.get_env_file() == implicit
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == implicit_key

    explicit = tmp_path / "operator.env"
    explicit.write_text("OPENAI_API_KEY=synthetic-operator\n")
    monkeypatch.setenv("HERE_ENV_FILE", str(explicit))
    assert paths.get_env_file() == explicit
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == "synthetic-operator"

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-process")
    assert settings.Settings().OPENAI_API_KEY.get_secret_value() == "synthetic-process"
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("HERE_ENV_FILE", "")
    assert paths.get_env_file() == paths.Path("")
    assert settings.Settings().OPENAI_API_KEY is None
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "missing-operator.env"))
    assert settings.Settings().OPENAI_API_KEY is None
    monkeypatch.delenv("HERE_ENV_FILE")

    assert paths.get_env_file() == implicit
    assert destination_dotenv.read_text() == "OPENAI_API_KEY=synthetic-destination\n"
    assert "synthetic-prior" not in anchor.read_text()
