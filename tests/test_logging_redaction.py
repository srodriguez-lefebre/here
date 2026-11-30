"""RED coverage for the M5 product log boundary using only synthetic inputs."""

import json
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import REDACTION_CANARIES, SAFE_AGGREGATE_METRICS
from loguru import logger

MIB = 1024 * 1024
PRIVATE_PATH = "synthetic/private/session.wav"
RAW_MESSAGE = "synthetic unstructured log text for the private transcript"


def _operation_id(index: int) -> str:
    return f"82c0264a-7c26-4458-a31d-{index:012x}"


def _sensitive_error() -> RuntimeError:
    try:
        try:
            raise OSError(REDACTION_CANARIES["credential"], PRIVATE_PATH)
        except OSError:
            raise ValueError(REDACTION_CANARIES["transcript"])
    except ValueError as cause:
        try:
            raise RuntimeError(REDACTION_CANARIES["question"]) from cause
        except RuntimeError as error:
            return error


def test_redact_excludes_nested_exception_messages_and_paths():
    from here.logging_setup import redact

    redacted = redact(_sensitive_error())

    assert isinstance(redacted, str)
    assert "RuntimeError" in redacted
    for secret in (*REDACTION_CANARIES.values(), PRIVATE_PATH):
        assert secret not in redacted


@pytest.fixture
def isolated_logger(monkeypatch):
    # The product configures Loguru globally. Give it a fresh core so this
    # test neither closes existing suite handlers nor retains its own sinks.
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        yield logger
    finally:
        logger.remove()


def test_log_configuration_filters_errors_and_reuses_sink_across_roots(
    tmp_path: Path, isolated_logger
):
    from here.logging_setup import configure_logging

    first = tmp_path / "first"
    second = tmp_path / "second"
    capture, failed, search, debug, suppressed_info = map(_operation_id, range(1, 6))
    configure_logging(first)
    configure_logging(first)
    isolated_logger.bind(stage="capture", operation_id=debug).debug(RAW_MESSAGE)
    isolated_logger.bind(
        stage="capture",
        operation_id=capture,
        **SAFE_AGGREGATE_METRICS,
        **REDACTION_CANARIES,
    ).info(REDACTION_CANARIES["title"])
    try:
        raise _sensitive_error()
    except RuntimeError:
        isolated_logger.bind(stage="capture", operation_id=failed).exception(RAW_MESSAGE)

    configure_logging(second, level="WARNING")
    configure_logging(second, level="WARNING")
    isolated_logger.bind(stage="search", operation_id=suppressed_info).info(RAW_MESSAGE)
    isolated_logger.bind(stage="search", operation_id=search).warning(
        REDACTION_CANARIES["credential"]
    )
    isolated_logger.complete()

    old_log = (first / "logs" / "here.log").read_text(encoding="utf-8")
    new_log = (second / "logs" / "here.log").read_text(encoding="utf-8")
    assert old_log.count(capture) == old_log.count(failed) == 1
    assert "capture" in old_log
    assert "RuntimeError" in old_log
    assert new_log.count(search) == 1
    assert "search" in new_log
    assert search not in old_log
    assert capture not in new_log and failed not in new_log
    assert debug not in old_log
    assert suppressed_info not in new_log
    for secret in (*REDACTION_CANARIES.values(), PRIVATE_PATH, RAW_MESSAGE):
        assert secret not in old_log
        assert secret not in new_log


def test_log_rotation_keeps_three_files_with_the_size_limit(
    tmp_path: Path, isolated_logger, monkeypatch
):
    from here import logging_setup

    assert logging_setup.MAX_LOG_BYTES == 10 * MIB
    limit = 512
    monkeypatch.setattr(logging_setup, "MAX_LOG_BYTES", limit)
    logging_setup.configure_logging(tmp_path)
    for index in range(80):
        isolated_logger.bind(
            stage="capture",
            operation_id=_operation_id(index),
            **SAFE_AGGREGATE_METRICS,
        ).info(RAW_MESSAGE)
    isolated_logger.complete()

    files = sorted(path for path in (tmp_path / "logs").iterdir() if path.is_file())
    assert len(files) == 3
    assert all(0 < path.stat().st_size <= limit for path in files)
    active_log = (tmp_path / "logs" / "here.log").read_text(encoding="utf-8")
    assert _operation_id(79) in active_log
    for path in files:
        content = path.read_text(encoding="utf-8")
        assert _operation_id(0) not in content
        assert RAW_MESSAGE not in content


def test_exception_flag_without_active_exception_keeps_safe_operation(
    tmp_path: Path, isolated_logger, capsys
):
    from here.logging_setup import configure_logging

    class PrivateMetric(int):
        pass

    configure_logging(tmp_path)
    operation_id = _operation_id(91)
    private = REDACTION_CANARIES["credential"]
    isolated_logger.bind(
        stage="capture",
        operation_id=operation_id,
        segment_count=True,
        elapsed_seconds=PrivateMetric(4),
        **SAFE_AGGREGATE_METRICS,
    ).opt(exception=True).error(RAW_MESSAGE + " " + private)
    isolated_logger.complete()

    log = (tmp_path / "logs" / "here.log").read_text(encoding="utf-8")
    (record,) = [json.loads(line) for line in log.splitlines()]
    assert record["operation_id"] == operation_id
    assert record["stage"] == "capture"
    assert record.get("error_type") in (None, "Exception")
    assert type(record["meeting_count"]) is int
    assert type(record["duration_seconds"]) is float
    for field, expected in SAFE_AGGREGATE_METRICS.items():
        assert record[field] == expected
    assert {"segment_count", "elapsed_seconds"}.isdisjoint(record)
    output = capsys.readouterr()
    for sensitive in (private, RAW_MESSAGE):
        assert sensitive not in log
        assert sensitive not in output.out
        assert sensitive not in output.err
