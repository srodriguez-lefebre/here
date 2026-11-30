import json
import sys
from pathlib import Path

import pytest
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config import paths, settings
from here.config.preferences import PreferencesService
from here.memory.service import MemoryService

REPOSITORY_KEY = "synthetic-development"
USER_KEY = "synthetic-user"
DESTINATION_KEY = "synthetic-destination"


def _dotenv(file: Path, key: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(f"OPENAI_API_KEY={key}\n", encoding="utf-8")


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for variable in ("HERE_DATA_DIR", "HERE_ENV_FILE", "OPENAI_API_KEY", "TRANSCRIPTIONS_DIR"):
        monkeypatch.delenv(variable, raising=False)
    for variable in ("LOCALAPPDATA", "XDG_DATA_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / "per-user"))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    project = tmp_path / "checkout"
    monkeypatch.setattr(paths, "PROJECT_ROOT", project)
    repository_file = project / ".env"
    _dotenv(repository_file, REPOSITORY_KEY)
    return repository_file


def _relocate(destination: Path) -> None:
    _dotenv(destination / ".env", DESTINATION_KEY)
    migration = MigrateDataRoot(
        MemoryService(paths.get_data_dir()),
        admission=RootAdmission().relocation,
    )
    result = migration.run(destination)
    assert result.status == "completed", result
    assert paths.get_data_dir() == destination


def _start_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "installed"
    bundle.mkdir()
    cwd = tmp_path / "different-cwd"
    _dotenv(cwd / ".env", "synthetic-cwd")
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(paths, "PROJECT_ROOT", bundle)


def _write_historical_preferences(file: Path, source: Path) -> None:
    # Preserve real receipts while constructing the old v1 path-only representation.
    saved = json.loads(file.read_text(encoding="utf-8"))
    v1 = {
        "schema_version": 1,
        "data_dir": saved["data_dir"],
        "implicit_env_file": str(source),
        "retained_library": saved["retained_library"],
        "retained_history": saved["retained_history"],
    }
    file.write_text(json.dumps(v1), encoding="utf-8")


def _assert_startup(root: Path, env_file: Path, key: str | None) -> None:
    snapshot = paths.configuration_paths()
    assert snapshot.data_dir == root
    assert snapshot.env_file == env_file
    assert paths.get_env_file() == env_file
    config = settings.get_settings()
    assert config.TRANSCRIPTIONS_DIR == root / "sessions"
    secret = config.OPENAI_API_KEY
    assert (secret.get_secret_value() if secret is not None else None) == key


@pytest.mark.parametrize("moves", [1, 2], ids=["A-to-B", "A-to-B-to-C"])
@pytest.mark.parametrize("historical", [False, True], ids=["current", "historical-v1"])
@pytest.mark.parametrize("user_file_exists", [False, True], ids=["missing-user", "present-user"])
def test_frozen_start_uses_user_dotenv_after_repository_only_relocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout: Path,
    moves: int,
    historical: bool,
    user_file_exists: bool,
) -> None:
    fixed_file = paths.get_preferences_path()
    user_file = fixed_file.parent / ".env"
    _assert_startup(fixed_file.parent, checkout, REPOSITORY_KEY)

    for index in range(moves):
        destination = tmp_path / f"library-{index}"
        _relocate(destination)
        _assert_startup(destination, checkout, REPOSITORY_KEY)
    if historical:
        _write_historical_preferences(fixed_file, checkout)
    if user_file_exists:
        # The user's first credential can be provisioned after the dev moves.
        _dotenv(user_file, USER_KEY)

    _start_frozen(tmp_path, monkeypatch)
    _assert_startup(destination, user_file, USER_KEY if user_file_exists else None)


def test_frozen_start_can_use_repository_dotenv_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkout: Path
) -> None:
    destination = tmp_path / "relocated"
    _relocate(destination)
    _dotenv(paths.get_preferences_path().parent / ".env", USER_KEY)

    _start_frozen(tmp_path, monkeypatch)
    monkeypatch.setenv("HERE_ENV_FILE", str(checkout))
    _assert_startup(destination, checkout, REPOSITORY_KEY)


@pytest.mark.parametrize("historical", [False, True], ids=["current", "historical-v1"])
def test_frozen_start_preserves_earlier_user_dotenv_outside_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkout: Path, historical: bool
) -> None:
    source = tmp_path / "original-library"
    PreferencesService().update(data_dir=source)
    user_file = source / ".env"
    _dotenv(user_file, USER_KEY)
    _dotenv(paths.get_preferences_path().parent / ".env", "synthetic-anchor")
    _assert_startup(source, user_file, USER_KEY)

    _relocate(tmp_path / "intermediate")
    destination = tmp_path / "relocated"
    _relocate(destination)
    if historical:
        _write_historical_preferences(paths.get_preferences_path(), user_file)

    _start_frozen(tmp_path, monkeypatch)
    _assert_startup(destination, user_file, USER_KEY)


def _reject_prior_path_access(
    monkeypatch: pytest.MonkeyPatch, directory: Path, method: str
) -> None:
    original = getattr(Path, method)

    def guarded(path: Path, *args, **kwargs):
        if path.absolute().is_relative_to(directory):
            pytest.fail(f"Implicit frozen startup attempted {method} on the old location")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, method, guarded)


@pytest.mark.parametrize("prior", ["repository", "library", "missing"])
@pytest.mark.parametrize("anchor_present", [False, True], ids=["missing-anchor", "present-anchor"])
def test_frozen_start_resolves_historical_path_only_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout: Path,
    prior: str,
    anchor_present: bool,
) -> None:
    fixed_file = paths.get_preferences_path()
    anchor_dotenv = fixed_file.parent / ".env"
    previous_file = checkout
    previous_key = REPOSITORY_KEY
    if prior == "library":
        source = tmp_path / "retained-original-library"
        PreferencesService().update(data_dir=source)
        previous_file = source / ".env"
        previous_key = USER_KEY
        _dotenv(previous_file, previous_key)

    destination = tmp_path / "relocated"
    _relocate(destination)
    if prior == "library":
        assert (previous_file.parent / "library.sqlite3").is_file()
    elif prior == "missing":
        previous_file = tmp_path / "absent-origin" / ".env"
        previous_key = None

    # Older v1 writers recorded only the active root and implicit dotenv path.
    original = json.dumps(
        {
            "schema_version": 1,
            "data_dir": str(destination),
            "implicit_env_file": str(previous_file),
        },
        indent=2,
    ).encode("utf-8")
    fixed_file.write_bytes(original)
    anchor_key = "synthetic-anchor" if anchor_present else None
    if anchor_key is not None:
        _dotenv(anchor_dotenv, anchor_key)
    _start_frozen(tmp_path, monkeypatch)

    with monkeypatch.context() as startup:
        for method in ("stat", "lstat", "open", "iterdir", "resolve"):
            _reject_prior_path_access(startup, previous_file.parent, method)
        _assert_startup(destination, anchor_dotenv, anchor_key)

    assert fixed_file.read_bytes() == original
    monkeypatch.setenv("HERE_ENV_FILE", str(previous_file))
    _assert_startup(destination, previous_file, previous_key)
    assert fixed_file.read_bytes() == original
