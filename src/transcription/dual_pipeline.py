"""Authoritative chunk transcription with an optional disposable realtime feed."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from threading import Lock, Thread

import numpy as np
from here.application.contracts import LivePipeline
from here.output.metadata import ChunkMetadata
from here.transcription.client import TranscriptionResult


class DualRealtimePipeline:
    def __init__(
        self,
        *,
        archive: LivePipeline,
        live_feed: LivePipeline | None = None,
        on_live_failure: Callable[[Exception], None] | None = None,
    ) -> None:
        self._archive = archive
        self._feed = live_feed
        self._on_failure = on_live_failure
        self._lock = Lock()
        self._disabled = False
        self._requested = False
        self._teardown: Thread | None = None
        # Only teardown operations serialize here. Capture never takes this lock.
        self._close_lock = Lock()
        self._aborted = False
        self._cleaned = False

    def submit_block(
        self, label: str, data: np.ndarray, sample_rate: int, channels: int, /
    ) -> None:
        self._archive.submit_block(label, data, sample_rate, channels)
        feed = self._feed
        with self._lock:
            if feed is None or self._disabled:
                return
        try:
            feed.submit_block(label, data, sample_rate, channels)
        except Exception as exc:
            with self._lock:
                if self._disabled:
                    return
                self._disabled = True
            self._request_feed_abort()
            if self._on_failure is not None:
                with suppress(Exception):
                    self._on_failure(exc)

    def _request_feed_abort(self) -> None:
        with self._lock:
            self._disabled = True
            if self._requested or self._feed is None:
                return
            self._requested = True
        with suppress(Exception):
            self._feed.request_abort()

    def _close_feed(self, *, cleanup: bool = True) -> None:
        if self._feed is None:
            return
        with self._close_lock:
            if not self._aborted:
                self._aborted = True
                with suppress(Exception):
                    self._feed.abort()
            if cleanup and not self._cleaned:
                self._cleaned = True
                with suppress(Exception):
                    self._feed.cleanup()

    def complete(self) -> TranscriptionResult:
        self._request_feed_abort()
        # Realtime.abort may need a socket shutdown and a worker join.
        with self._lock:
            if self._feed is not None and self._teardown is None:
                worker = Thread(target=self._close_feed, name="here-feed-close", daemon=True)
                with suppress(RuntimeError):
                    worker.start()
                    self._teardown = worker
        return self._archive.complete()

    def chunk_metadata(self) -> list[ChunkMetadata]:
        chunks: list[ChunkMetadata] = self._archive.chunk_metadata()
        return chunks

    def invalidate(self, error: Exception, /) -> None:
        with self._lock:
            self._disabled = True
        try:
            self._archive.invalidate(error)
        finally:
            if self._feed is not None:
                with suppress(Exception):
                    self._feed.invalidate(error)

    def request_abort(self) -> None:
        self._request_feed_abort()
        self._archive.request_abort()

    def abort(self) -> None:
        self._request_feed_abort()
        try:
            self._archive.abort()
        finally:
            self._close_feed(cleanup=False)

    def cleanup(self) -> None:
        self._request_feed_abort()
        try:
            self._archive.cleanup()
        finally:
            self._close_feed()

    def wait_closed(self) -> None:
        try:
            self._archive.wait_closed()
        finally:
            with self._lock:
                worker = self._teardown
            if worker is not None:
                worker.join()
            if self._feed is not None:
                with suppress(Exception):
                    self._feed.wait_closed()
