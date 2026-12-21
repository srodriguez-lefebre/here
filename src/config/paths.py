"""Per-user storage and single-file configuration selection."""

import os
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from here.config.preferences import Preferences, PreferencesService, SettingsUnreadable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_development_root: Path | None = None


def is_development() -> bool:
    return _development_root is not None


def use_development_root(root: Path) -> None:
    """Select this process's settings and IPC anchor before creating any desktop."""
    global _development_root
    if getattr(sys, "frozen", False) or not root.is_absolute():
        raise ValueError("Here Dev requires a source checkout and an absolute path")
    _development_root = root


def _platform_data_dir() -> Path:
    if sys.platform == "win32":
        configured_home = os.environ.get("LOCALAPPDATA")
        fallback = ("AppData", "Local")
    else:
        configured_home = os.environ.get("XDG_DATA_HOME")
        fallback = (".local", "share")
    if configured_home and (directory := Path(configured_home)).is_absolute():
        return directory / "here"
    return Path.home().joinpath(*fallback, "here")


def get_preferences_path() -> Path:
    return (_development_root or _platform_data_dir()) / "settings.json"


@dataclass(frozen=True)
class ConfigurationPaths:
    data_dir: Path
    preferences: Preferences
    env_file: Path
    preferences_error: str | None = None


_operation_paths: ContextVar[ConfigurationPaths | None] = ContextVar(
    "here_configuration_paths", default=None
)


def _explicit_data_dir() -> Path | None:
    if override := os.environ.get("HERE_DATA_DIR"):
        return Path(override).expanduser()
    return None


def get_data_dir() -> Path:
    if operation := _operation_paths.get():
        return operation.data_dir
    if override := _explicit_data_dir():
        return override
    return PreferencesService().load().data_dir or _platform_data_dir()


def installed_env_file(preferences: Preferences) -> Path:
    """Resolve the installed desktop's storage settings before selecting Here Dev."""
    root = _explicit_data_dir() or preferences.data_dir or _platform_data_dir()
    return _explicit_env_file() or _implicit_env_file(root, preferences, frozen=True)


def _implicit_env_file(
    data_dir: Path, preferences: Preferences, *, frozen: bool | None = None
) -> Path:
    if frozen is None:
        frozen = getattr(sys, "frozen", False)
    if (previous := preferences.implicit_env_file) is not None:
        if not frozen:
            return previous
        # The first cutover records the original library. Older path-only
        # preferences cannot identify a user source outside the fixed anchor.
        moves = preferences.retained_moves
        if moves and previous == moves[0].source.path / ".env":
            return previous
        return get_preferences_path().with_name(".env")
    user_file = data_dir / ".env"
    if frozen or user_file.exists():
        return user_file
    development_file = PROJECT_ROOT / ".env"
    return development_file if development_file.exists() else user_file


def _resolve_data_dir() -> tuple[Path, Preferences, str | None]:
    override = _explicit_data_dir()
    try:
        preferences = PreferencesService().load()
    except SettingsUnreadable:
        if override is None:
            raise
        return override, Preferences(), "Cannot read Here settings safely."
    return override or preferences.data_dir or _platform_data_dir(), preferences, None


def configuration_paths() -> ConfigurationPaths:
    """Capture the library, preference and dotenv selections from one file read."""
    if operation := _operation_paths.get():
        return operation
    data_dir, preferences, preferences_error = _resolve_data_dir()
    env_file = _explicit_env_file() or _implicit_env_file(data_dir, preferences)
    return ConfigurationPaths(data_dir, preferences, env_file, preferences_error)


def _explicit_env_file() -> Path | None:
    if "HERE_ENV_FILE" in os.environ:
        return Path(os.environ["HERE_ENV_FILE"]).expanduser()
    return None


def get_implicit_env_file() -> Path:
    """Resolve R87's implicit source for relocation, independently of HERE_ENV_FILE."""
    operation = _operation_paths.get()
    if operation is None:
        data_dir, preferences, _ = _resolve_data_dir()
    else:
        data_dir, preferences = operation.data_dir, operation.preferences
    return _implicit_env_file(data_dir, preferences).absolute()


def get_env_file() -> Path:
    if operation := _operation_paths.get():
        return operation.env_file
    return _explicit_env_file() or configuration_paths().env_file
