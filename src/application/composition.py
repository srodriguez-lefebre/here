import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from hashlib import sha256
from pathlib import Path

from here.application.controller import HereApplicationController
from here.config.paths import _operation_paths, get_data_dir, get_preferences_path
from here.config.preferences import SettingsUnreadable
from here.memory.database import LibraryError
from here.memory.service import MemoryService
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import (
    UnsafeSessionPath,
    reserve_artifact_path,
    session_artifact_path,
    validate_session_directory,
)


class RootAdmissionError(LibraryError):
    """The active library cannot accept work from this caller."""


def fresh_data_dir() -> Path:
    """Read the effective root directly, even inside a captured settings operation."""
    token = _operation_paths.set(None)
    try:
        return get_data_dir().absolute()
    finally:
        _operation_paths.reset(token)


class RootAdmission:
    """Fence library cutover against ordinary work across Here processes."""

    def __init__(self) -> None:
        self._anchor = get_preferences_path().parent / ".root_admission"

    def _registry(self, root: Path) -> Path:
        absolute = root.absolute()
        # Allow lexical aliases while still validating any component they would erase.
        for prefix in (*reversed(absolute.parents), absolute):
            if prefix.name == "..":
                validate_session_directory(Path(os.path.normpath(prefix.parent)))
        normalized = Path(os.path.normpath(absolute))
        validate_session_directory(normalized)
        canonical = os.path.normcase(str(normalized.resolve()))
        key = sha256(os.fsencode(canonical)).hexdigest()
        registry = self._anchor / key
        validate_session_directory(registry)
        registry.mkdir(parents=True, exist_ok=True)
        return registry

    @contextmanager
    def work(self, root: Path, *, gate_timeout: float = 0.25) -> Iterator[None]:
        """Enroll before root I/O and hold ownership through job cleanup."""
        registry = self._registry(root)
        jobs = registry / "jobs"
        with ExitStack() as lifetime:
            with ExitStack() as gate:
                gate.callback(FileLease(registry / "admission.lock", timeout=gate_timeout).close)
                validate_session_directory(jobs)
                jobs.mkdir(exist_ok=True)
                path = reserve_artifact_path(jobs / "job", ".lock")
                try:
                    lease = FileLease(path)
                except BaseException:
                    with suppress(OSError):
                        path.unlink()
                    raise
                lifetime.callback(self._finish_work, registry, lease, gate_timeout)
            yield

    @contextmanager
    def active_work(self, root: Path, *, gate_timeout: float = 0.25) -> Iterator[None]:
        """Enroll and reject a stale selection before opening root-bound resources."""
        with ExitStack() as work:
            try:
                work.enter_context(self.work(root, gate_timeout=gate_timeout))
                current = fresh_data_dir()
            except LeaseBusy:
                raise RootAdmissionError(
                    "La biblioteca está ocupada. Volvé a intentar cuando termine la operación."
                ) from None
            except (OSError, SettingsUnreadable, UnsafeSessionPath):
                raise RootAdmissionError("No se puede verificar la biblioteca activa.") from None
            if current != root.absolute():
                raise RootAdmissionError(
                    "La ubicación de la biblioteca cambió. Volvé a abrir Here."
                )
            yield

    @staticmethod
    def _finish_work(registry: Path, lease: FileLease, gate_timeout: float) -> None:
        # Keep close and unlink under the gate. A contender may have just listed
        # this entry. If the gate is busy, leave the unlocked record in place.
        with ExitStack() as cleanup:
            cleanup.callback(lease.close)
            with suppress(LeaseBusy, OSError, UnsafeSessionPath):
                cleanup.callback(FileLease(registry / "admission.lock", timeout=gate_timeout).close)
                lease.close()
                path = session_artifact_path(lease.path.parent, lease.path.name)
                path.unlink(missing_ok=True)

    @contextmanager
    def relocation(self, source: Path, target: Path) -> Iterator[None]:
        """Exclude new jobs on both roots until the caller finishes cutover."""
        registries = sorted({self._registry(source), self._registry(target)})
        with ExitStack() as gates:
            for registry in registries:
                gates.callback(FileLease(registry / "admission.lock").close)
            for registry in registries:
                jobs = registry / "jobs"
                validate_session_directory(jobs)
                try:
                    entries = list(jobs.iterdir())
                except FileNotFoundError:
                    continue
                for entry in entries:
                    if not entry.name.startswith(".job.") or entry.suffix != ".lock":
                        raise LeaseBusy("Cannot verify local jobs for library relocation")
                    # A surviving file is not a live job unless its OS lease is held.
                    lease = FileLease(entry, timeout=0, create=False)
                    lease.close()
            yield


def create_default_controller(
    *, memory_service: MemoryService | None = None
) -> HereApplicationController:
    """Build the production controller without importing CLI or UI modules."""

    return HereApplicationController(memory_service=memory_service)
