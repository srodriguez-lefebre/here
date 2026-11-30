"""Cross-process exclusion for capture in one library."""

import os
from pathlib import Path

from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import validate_session_directory


CAPTURE_BUSY_MESSAGE = "Ya hay una grabación activa en esta biblioteca."


class CaptureBusy(LeaseBusy):
    """A recording already owns the library's capture lease."""


class CaptureLock:
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir.absolute()
        self._lease: FileLease | None = None

    def acquire(self, timeout: float = 0.25) -> "CaptureLock":
        if self._lease is not None:
            raise RuntimeError("Capture lock is already held")
        # Validate even components erased by a lexical alias before resolving it.
        for prefix in (*reversed(self._data_dir.parents), self._data_dir):
            if prefix.name == "..":
                validate_session_directory(Path(os.path.normpath(prefix.parent)))
        root = Path(os.path.normpath(self._data_dir))
        validate_session_directory(root)
        directory = root.resolve() / ".locks"
        validate_session_directory(directory)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            self._lease = FileLease(directory / "capture.lock", timeout=timeout)
        except LeaseBusy:
            raise CaptureBusy(CAPTURE_BUSY_MESSAGE) from None
        return self

    def release(self) -> None:
        if self._lease is not None:
            self._lease.close()
            self._lease = None
