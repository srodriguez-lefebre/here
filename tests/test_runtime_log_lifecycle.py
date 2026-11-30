"""Regression coverage for ownership and retention of product log files."""

from __future__ import annotations

import json
import multiprocessing
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType

import pytest
from loguru import logger


@pytest.fixture
def isolated_logger(monkeypatch):
    # Match the product log tests without closing any other suite handlers.
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        yield logger
    finally:
        logger.remove()


def _hold_product_log_lease(path: Path, ready, release) -> None:
    # A spawned interpreter has no pytest conftest. Use this checkout's flat layout.
    package = ModuleType("here")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "src")]
    sys.modules["here"] = package

    from here.output.ownership import FileLease

    with closing(FileLease(path)):
        ready.set()
        if not release.wait(timeout=15):
            raise TimeoutError("Product log lease holder was not released")


def test_product_log_skips_rotation_and_append_while_shared_lease_is_held(
    tmp_path: Path, isolated_logger, monkeypatch
):
    from here import logging_setup

    limit = 128
    monkeypatch.setattr(logging_setup, "MAX_LOG_BYTES", limit)
    logging_setup.configure_logging(tmp_path)
    logs = tmp_path / "logs"
    active = logs / "here.log"
    previous = logs / "here.1.log"
    original = (
        b'{"bytes_count":11,"level":"INFO","stage":"capture","time_utc":"2026-11-30T00:00:00Z"}\n'
    )
    active.write_bytes(original)
    lock_path = tmp_path / ".locks" / "product-log.lock"
    lock_path.parent.mkdir(exist_ok=True)

    spawn = multiprocessing.get_context("spawn")
    ready = spawn.Event()
    release = spawn.Event()
    holder = spawn.Process(target=_hold_product_log_lease, args=(lock_path, ready, release))
    holder.start()
    try:
        assert ready.wait(timeout=10), "Child did not acquire the product log lease"
        isolated_logger.bind(stage="capture", bytes_count=17).info("Synthetic blocked append")
        isolated_logger.complete()
        assert active.read_bytes() == original
        assert not previous.exists()
    finally:
        release.set()
        holder.join(timeout=5)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)
        exitcode = holder.exitcode
        holder.close()

    assert exitcode == 0

    isolated_logger.bind(stage="capture", bytes_count=23).info("Synthetic released append")
    isolated_logger.complete()
    assert previous.read_bytes() == original
    current = active.read_bytes()
    assert 0 < len(current) <= limit
    record = json.loads(current)
    assert isinstance(record.pop("time_utc"), str)
    assert record == {"bytes_count": 23, "level": "INFO", "stage": "capture"}
    assert {path.name for path in logs.iterdir()} == {"here.log", "here.1.log"}


def test_unavailable_log_directory_detaches_previous_root(tmp_path: Path, isolated_logger):
    from here.logging_setup import configure_logging

    old_root = tmp_path / "old"
    configure_logging(old_root)
    isolated_logger.bind(stage="startup").info("Synthetic old-root event")
    isolated_logger.complete()
    old_log = old_root / "logs" / "here.log"
    original = old_log.read_bytes()
    assert json.loads(original)["stage"] == "startup"

    new_root = tmp_path / "new"
    new_root.mkdir()
    obstruction = new_root / "logs"
    obstruction.write_bytes(b"ordinary synthetic file")

    configure_logging(new_root)
    isolated_logger.bind(stage="search").info("Synthetic post-switch event")
    isolated_logger.complete()

    assert old_log.read_bytes() == original
    assert obstruction.read_bytes() == b"ordinary synthetic file"


def test_log_setup_prunes_oversized_managed_files_only(
    tmp_path: Path, isolated_logger, monkeypatch
):
    from here import logging_setup

    limit = 128
    monkeypatch.setattr(logging_setup, "MAX_LOG_BYTES", limit)
    logs = tmp_path / "logs"
    logs.mkdir()
    managed = [logs / name for name in ("here.log", "here.1.log", "here.2.log")]
    unrelated = logs / "here.3.log"
    oversized = b"x" * (limit + 1)
    for path in (*managed, unrelated):
        path.write_bytes(oversized)

    logging_setup.configure_logging(tmp_path)

    for path in managed:
        assert not path.exists() or path.stat().st_size <= limit, path.name
    assert unrelated.read_bytes() == oversized

    isolated_logger.bind(stage="startup").info("Synthetic event after pruning")
    isolated_logger.complete()
    active = logs / "here.log"
    assert json.loads(active.read_bytes())["stage"] == "startup"
    assert active.stat().st_size <= limit
    assert unrelated.read_bytes() == oversized


def test_product_logging_resumes_after_startup_lease_contention(
    tmp_path: Path, isolated_logger, monkeypatch
):
    from here import logging_setup

    limit = 128
    monkeypatch.setattr(logging_setup, "MAX_LOG_BYTES", limit)
    logs = tmp_path / "logs"
    logs.mkdir()
    lock_path = tmp_path / ".locks" / "product-log.lock"
    lock_path.parent.mkdir()

    spawn = multiprocessing.get_context("spawn")
    ready = spawn.Event()
    release = spawn.Event()
    holder = spawn.Process(target=_hold_product_log_lease, args=(lock_path, ready, release))
    holder.start()
    try:
        assert ready.wait(timeout=10), "Child did not acquire the product log lease"
        logging_setup.configure_logging(tmp_path)
    finally:
        release.set()
        holder.join(timeout=5)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)
        exitcode = holder.exitcode
        holder.close()

    assert exitcode == 0

    isolated_logger.bind(stage="startup", bytes_count=23).info("Synthetic post-contention event")
    isolated_logger.complete()
    active = logs / "here.log"
    assert active.is_file(), "Startup contention disabled logging after the lease was released"
    current = active.read_bytes()
    assert 0 < len(current) <= limit
    record = json.loads(current)
    assert isinstance(record.pop("time_utc"), str)
    assert record == {"bytes_count": 23, "level": "INFO", "stage": "startup"}
