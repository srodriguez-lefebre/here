"""Validate managed session entries and publish through owned temporary files.

These checks reject pre-existing redirects; they do not synchronize concurrent
filesystem attackers or concurrent session writers.
"""

from __future__ import annotations

import os
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath


class UnsafeSessionPath(ValueError):
    """A managed session entry must not be accessed or recovered through."""


def _is_redirect(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def validate_session_directory(directory: Path) -> None:
    if ".." in directory.parts:
        raise UnsafeSessionPath(f"Unsafe session directory: {directory}")
    absolute = directory.absolute()
    for parent in (*reversed(absolute.parents), absolute):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if _is_redirect(info) or not stat.S_ISDIR(info.st_mode):
            raise UnsafeSessionPath(f"Unsafe session directory: {parent}")


def validate_artifact_filename(filename: str) -> None:
    """Apply the shared Windows-safe basename policy without accessing the filesystem."""
    windows_path = PureWindowsPath(filename)
    reserved_stems = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
        f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"
    }
    if (
        not filename
        or Path(filename).name != filename
        or windows_path.name != filename
        or windows_path.drive
        or windows_path.root
        or filename in {".", ".."}
        or filename.rstrip(" .") != filename
        or any(character in filename for character in ':<>"|?*')
        or any(ord(character) < 32 for character in filename)
        or filename.split(".", 1)[0].upper() in reserved_stems
    ):
        raise UnsafeSessionPath("Artifact must be a filename inside the session")


def _regular_artifact_identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if _is_redirect(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise UnsafeSessionPath(f"Unsafe session artifact: {path}")
    return info.st_dev, info.st_ino


def session_artifact_path(directory: Path, filename: str) -> Path:
    validate_session_directory(directory)
    validate_artifact_filename(filename)
    path = directory / filename
    if _regular_artifact_identity(path) and not path.resolve().is_relative_to(directory.resolve()):
        raise UnsafeSessionPath("Artifact must resolve inside the session")
    return path


def _directory_identity(directory: Path) -> tuple[int, int]:
    info = directory.lstat()
    if _is_redirect(info) or not stat.S_ISDIR(info.st_mode):
        raise UnsafeSessionPath(f"Unsafe session directory: {directory}")
    return info.st_dev, info.st_ino


@contextmanager
def preflight_session_artifacts(directory: Path) -> Iterator[Callable[[str], Path]]:
    """Validate an ordered batch under the caller's lock before opening its artifacts."""
    validate_session_directory(directory)
    try:
        identity = _directory_identity(directory)
    except FileNotFoundError:
        identity = (0, 0)
    if not all(identity):
        # The caller decides whether an absent directory is allowed.
        # Without stable metadata, retain the per-artifact policy.
        yield lambda filename: session_artifact_path(directory, filename)
        return
    resolved_directory = directory.resolve()

    def check(filename: str) -> Path:
        validate_artifact_filename(filename)
        path = directory / filename
        if _regular_artifact_identity(path) and not path.resolve().is_relative_to(
            resolved_directory
        ):
            raise UnsafeSessionPath("Artifact must resolve inside the session")
        return path

    yield check
    # The caller consumes payloads only after this revalidation succeeds.
    validate_session_directory(directory)
    if _directory_identity(directory) != identity or directory.resolve() != resolved_directory:
        raise UnsafeSessionPath(f"Session directory changed during preflight: {directory}")


def reserve_artifact_path(destination: Path, suffix: str) -> Path:
    session_artifact_path(destination.parent, destination.name)
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=suffix
    )
    os.close(descriptor)
    return Path(name)


# Windows may deny an atomic replacement while another handle lacks delete sharing.
# Only the rename is replayable. Never repeat a writer, seal or transcription.
_REPLACE_DELAYS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.25, 0.25)


def _windows_contention(error: OSError) -> bool:
    return getattr(error, "winerror", None) in (5, 32, 33)


def replace_artifact(source: Path, destination: Path, *, defer_if_busy: bool = False) -> bool:
    """Return False only for a deferrable live checkpoint blocked by Windows."""
    delays = iter(_REPLACE_DELAYS)
    while True:
        try:
            source.replace(destination)
            return True
        except OSError as error:
            if not _windows_contention(error):
                raise
            if defer_if_busy:
                return False
            delay = next(delays, None)
            if delay is None:
                raise
            time.sleep(delay)
            session_artifact_path(source.parent, source.name)
            session_artifact_path(destination.parent, destination.name)


class LiveCheckpoint:
    """Serialize under the journal lock. Keep at most one busy stage per capture."""

    def __init__(self) -> None:
        self._pending: tuple[Path, os.stat_result] | None = None

    def cleanup(self) -> bool:
        if self._pending is None:
            return True
        path, identity = self._pending
        try:
            session_artifact_path(path.parent, path.name)
            if identity.st_ino and os.path.samestat(identity, path.lstat()):
                path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            if not _windows_contention(error):
                raise
            return False
        self._pending = None
        return True

    def publish(self, destination: Path, content: str) -> None:
        # A reader can hold the temporary file itself. Never build a queue of stale
        # snapshots: the next checkpoint always serializes the latest document.
        if not self.cleanup():
            return
        staged = reserve_artifact_path(destination, ".stage")
        self._pending = (staged, staged.lstat())
        try:
            staged.write_text(content, encoding="utf-8")
            if replace_artifact(staged, destination, defer_if_busy=True):
                self._pending = None
        finally:
            self.cleanup()


@contextmanager
def staged_artifact_path(destination: Path) -> Iterator[Path]:
    staged = reserve_artifact_path(destination, ".stage")
    try:
        yield staged
        replace_artifact(staged, destination)
    except BaseException as error:
        try:
            staged.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove staging file: {cleanup_error}")
        raise


def write_artifact_text(destination: Path, content: str, *, encoding: str = "utf-8") -> None:
    with staged_artifact_path(destination) as staged:
        staged.write_text(content, encoding=encoding)
