"""User-configured, thread-owned Windows shortcuts. Never monitor keystrokes."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from ctypes.wintypes import MSG

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, Qt
from PySide6.QtGui import QKeySequence


def shortcut(value: str) -> tuple[int, int]:
    sequence = QKeySequence.fromString(value)
    if sequence.count() != 1:
        raise ValueError("Expected a single shortcut")
    combo = sequence[0]  # type: ignore[index]  # Missing PySide __getitem__ stub.
    mods = combo.keyboardModifiers()
    mask = 0
    for modifier, bit in (
        (Qt.KeyboardModifier.AltModifier, 1),
        (Qt.KeyboardModifier.ControlModifier, 2),
        (Qt.KeyboardModifier.ShiftModifier, 4),
    ):
        if mods & modifier:
            mask |= bit
    key = combo.key().value
    if (
        not mask & 3
        or mods & (Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.KeypadModifier)
        or not (65 <= key <= 90 or 48 <= key <= 57)
    ):
        raise ValueError("Use Ctrl or Alt with a letter or a digit")
    return mask | 0x4000, key  # MOD_NOREPEAT


class GlobalKeys(QAbstractNativeEventFilter):
    def __init__(self) -> None:
        super().__init__()
        self._active: dict[int, Callable[[], None]] = {}

    def bind(self, keys: dict[str, str], actions: dict[str, Callable]) -> list[str]:
        self.close()
        failed = []
        for i, (name, action) in enumerate(actions.items(), start=0x5C00):
            if not (value := keys.get(name)):
                continue
            try:
                modifiers, key = shortcut(value)
            except ValueError:
                failed.append(value)
                continue
            if sys.platform != "win32" or not ctypes.windll.user32.RegisterHotKey(
                None, i, modifiers, key
            ):
                failed.append(value)
                continue
            self._active[i] = action
        app = QCoreApplication.instance()
        if app and self._active:
            app.installNativeEventFilter(self)
        return failed

    def close(self) -> None:
        if self._active:
            app = QCoreApplication.instance()
            if app:
                app.removeNativeEventFilter(self)
            for key in self._active:
                ctypes.windll.user32.UnregisterHotKey(None, key)
            self._active.clear()

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        if event_type == b"windows_dispatcher_MSG":
            msg = MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam in self._active:  # WM_HOTKEY
                self._active[msg.wParam]()
                return True, 0
        return False, 0
