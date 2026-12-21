from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, call

import numpy as np
import pytest
from here.application.contracts import LivePipeline
from here.output.metadata import ChunkMetadata
from here.transcription.client import TranscriptionResult
from here.transcription.dual_pipeline import DualRealtimePipeline
from here.transcription.segments import TranscriptSegment

BLOCK = ("mic", np.ones(2400, dtype=np.int16), 24000, 1)


def test_archive_receives_each_block_first() -> None:
    calls = Mock()
    pipeline: LivePipeline = DualRealtimePipeline(archive=calls.archive, live_feed=calls.feed)
    pipeline.submit_block(*BLOCK)
    assert calls.mock_calls == [call.archive.submit_block(*BLOCK), call.feed.submit_block(*BLOCK)]


@pytest.mark.parametrize("slow", ["abort", "cleanup"])
def test_complete_preserves_archive_without_waiting_for_feed(slow: str) -> None:
    archive, feed = Mock(spec=LivePipeline), Mock(spec=LivePipeline)
    entered, release = Event(), Event()

    def stall() -> None:
        entered.set()
        release.wait(5)

    getattr(feed, slow).side_effect = stall
    result = TranscriptionResult(
        "hola",
        "Hola",
        chunks=[Mock(spec=ChunkMetadata)],
        segments=[TranscriptSegment("Hola", 1.0, 1.5, "A", 0)],
    )
    archive.complete.return_value = result
    archive.chunk_metadata.return_value = result.chunks
    pipeline = DualRealtimePipeline(archive=archive, live_feed=feed)
    with ThreadPoolExecutor() as executor:
        try:
            future = executor.submit(pipeline.complete)
            assert entered.wait(2)
            assert future.result(timeout=1) is result
            assert pipeline.chunk_metadata() is result.chunks
            pipeline.submit_block(*BLOCK)
            feed.submit_block.assert_not_called()
        finally:
            release.set()
    pipeline.abort()
    pipeline.cleanup()
    pipeline.wait_closed()
    assert feed.mock_calls == [
        call.request_abort(),
        call.abort(),
        call.cleanup(),
        call.wait_closed(),
    ]
    archive.wait_closed.assert_called_once_with()


def test_concurrent_feed_errors_disable_only_feed_and_notify_once() -> None:
    archive, feed = Mock(), Mock()
    notify = Mock(side_effect=RuntimeError("observer"))
    error = RuntimeError("feed")
    barrier = Barrier(2)

    def fail(*args: object) -> None:
        barrier.wait(timeout=2)
        raise error

    feed.submit_block.side_effect = fail
    feed.request_abort.side_effect = RuntimeError("closing")
    pipeline = DualRealtimePipeline(archive=archive, live_feed=feed, on_live_failure=notify)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(lambda: pipeline.submit_block(*BLOCK)) for _ in range(2)]
        for job in jobs:
            job.result(timeout=4)
    pipeline.submit_block(*BLOCK)
    assert archive.submit_block.call_count == 3
    assert feed.submit_block.call_count == 2
    notify.assert_called_once_with(error)
    feed.request_abort.assert_called_once_with()
    assert pipeline.complete() is archive.complete.return_value
    pipeline.wait_closed()
    feed.cleanup.assert_called_once_with()


@pytest.mark.parametrize(
    "action", ["invalidate", "request_abort", "abort", "cleanup", "wait_closed"]
)
def test_teardown_survives_feed_errors(action: str) -> None:
    archive, feed = Mock(), Mock()
    pipeline = DualRealtimePipeline(archive=archive, live_feed=feed)
    getattr(feed, action).side_effect = RuntimeError("feed")
    error = RuntimeError("capture")
    pipeline.invalidate(error)
    pipeline.request_abort()
    pipeline.abort()
    pipeline.cleanup()
    pipeline.wait_closed()
    for target in (archive, feed):
        target.invalidate.assert_called_once_with(error)
        target.request_abort.assert_called_once_with()
        target.abort.assert_called_once_with()
        target.cleanup.assert_called_once_with()
        target.wait_closed.assert_called_once_with()


def test_complete_isolated_even_if_all_feed_teardown_fails() -> None:
    archive, feed = Mock(), Mock()
    for method in (feed.request_abort, feed.abort, feed.cleanup):
        method.side_effect = RuntimeError("feed")
    pipeline = DualRealtimePipeline(archive=archive, live_feed=feed)
    assert pipeline.complete() is archive.complete.return_value
    pipeline.wait_closed()
    feed.cleanup.assert_called_once_with()


def test_archive_only_preserves_errors() -> None:
    archive = Mock()
    pipeline = DualRealtimePipeline(archive=archive)
    pipeline.submit_block(*BLOCK)
    archive.submit_block.assert_called_once_with(*BLOCK)
    archive.complete.side_effect = RuntimeError("archive")
    with pytest.raises(RuntimeError, match="archive"):
        pipeline.complete()
    pipeline.request_abort()
    pipeline.abort()
    pipeline.cleanup()
    pipeline.wait_closed()
