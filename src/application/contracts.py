from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from here.application.models import ApplicationEvent, ApplicationSnapshot, StartRequest
from here.output.metadata import ChunkMetadata
from here.recording.control import OpenedSource
from here.transcription.client import TranscriptionResult

EventListener = Callable[[ApplicationEvent], None]
Unsubscribe = Callable[[], None]


class LivePipeline(Protocol):
    """Common capture/teardown contract for interval and realtime transcribers."""

    def submit_block(
        self, label: str, data: np.ndarray, sample_rate: int, channels: int, /
    ) -> None: ...
    def complete(self) -> TranscriptionResult: ...
    def chunk_metadata(self) -> list[ChunkMetadata]: ...
    def request_abort(self) -> None: ...
    def abort(self) -> None: ...
    def cleanup(self) -> None: ...
    def invalidate(self, error: Exception, /) -> None: ...
    def wait_closed(self) -> None: ...


class ApplicationController(Protocol):
    """Commands and observations shared by every interface."""

    @property
    def snapshot(self) -> ApplicationSnapshot: ...

    def subscribe(self, listener: EventListener) -> Unsubscribe: ...

    def start(self, request: StartRequest) -> None: ...

    def switch_device(self, source: str, device_id: int | None) -> tuple[OpenedSource, ...]: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

    def stop(self) -> None:
        """Idempotent stop/save; PREPARING accepts an atomic stop intent.

        Terminal state alone is not shutdown permission. Await a snapshot with
        worker_complete=True / WORKER_COMPLETED after actual resource cleanup.
        """
        ...

    def cancel(self) -> None: ...

    def retry(self, session_dir: Path | None = None) -> None: ...
