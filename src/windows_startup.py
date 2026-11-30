"""Manage Here's opt-in login entry in the current user's Windows registry."""

import sys
from pathlib import Path

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_VALUE_NAME = "here"


class NotFrozen(RuntimeError):
    """A development process cannot change startup registration."""


def _require_frozen() -> None:
    if not getattr(sys, "frozen", False):
        raise NotFrozen("Iniciar con Windows requiere la versión empaquetada de Here.")


class StartupRegistration:
    def enable(self, executable: Path) -> None:
        _require_frozen()
        import winreg

        command = f'"{executable.absolute()}" --minimized'
        access = winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, access) as key:
            try:
                existing = winreg.QueryValueEx(key, _VALUE_NAME)
            except FileNotFoundError:
                existing = None
            if existing != (command, winreg.REG_SZ):
                winreg.SetValueEx(key, _VALUE_NAME, 0, winreg.REG_SZ, command)

    def disable(self) -> None:
        _require_frozen()
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, _VALUE_NAME)
        except FileNotFoundError:
            return

    def is_enabled(self) -> bool:
        if not getattr(sys, "frozen", False):
            return False
        import winreg

        access = winreg.KEY_QUERY_VALUE
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, access) as key:
                value, kind = winreg.QueryValueEx(key, _VALUE_NAME)
        except FileNotFoundError:
            return False
        return kind == winreg.REG_SZ and bool(value)
