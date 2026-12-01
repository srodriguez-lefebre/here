"""Hold a portable job at the entry to its real resource finalizer."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Event
from typing import TypeVar

_CloseResult = TypeVar("_CloseResult")


class JobCleanupBarrier:
    """Use one barrier per worker, with a timeout as a teardown backstop."""

    def __init__(self, *, timeout: float = 10.0) -> None:
        self.entered = Event()
        self._released = Event()
        self._timeout = timeout

    def close(self, closer: Callable[[], _CloseResult]) -> _CloseResult:
        """Pause at the patched finalizer, then call the original closer once."""
        self.entered.set()
        released = self._released.wait(self._timeout)
        result = closer()
        if not released:
            raise TimeoutError("Portable job cleanup was not released")
        return result

    @contextmanager
    def release_and_drain(self, drain_started_worker: Callable[[], None]) -> Iterator[None]:
        """Wrap worker startup and assertions inside the finalizer patch's lifetime.

        The caller supplies a bounded drain that is a no-op if startup did not
        launch a worker. For Qt it must let queued completion events run.
        """
        try:
            yield
        finally:
            self._released.set()
            drain_started_worker()
