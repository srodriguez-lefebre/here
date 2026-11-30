"""RED coverage for the M5 product log boundary using only synthetic inputs."""

from pathlib import Path

import pytest
from fixtures.m5_settings_cases import REDACTION_CANARIES, SAFE_AGGREGATE_METRICS
from loguru import logger

MIB = 1024 * 1024


def _sensitive_error() -> RuntimeError:
    try:
        try:
            raise OSError(REDACTION_CANARIES["credential"], "synthetic/private/session.wav")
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
    assert redacted.strip()
    for secret in (*REDACTION_CANARIES.values(), "synthetic/private/session.wav"):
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
    configure_logging(first)
    configure_logging(first)
    isolated_logger.debug("suppressed-debug-marker")
    isolated_logger.bind(**REDACTION_CANARIES, **SAFE_AGGREGATE_METRICS).info(
        "first-root-info-marker"
    )
    try:
        raise _sensitive_error()
    except RuntimeError:
        isolated_logger.exception("nested-error-marker")

    configure_logging(second, level="WARNING")
    configure_logging(second, level="WARNING")
    isolated_logger.info("suppressed-info-marker")
    isolated_logger.warning("second-root-warning-marker")
    isolated_logger.complete()

    old_log = (first / "logs" / "here.log").read_text(encoding="utf-8")
    new_log = (second / "logs" / "here.log").read_text(encoding="utf-8")
    assert old_log.count("first-root-info-marker") == 1
    assert old_log.count("nested-error-marker") == 1
    assert new_log.count("second-root-warning-marker") == 1
    assert "second-root-warning-marker" not in old_log
    assert "first-root-info-marker" not in new_log
    assert "suppressed-debug-marker" not in old_log
    assert "suppressed-info-marker" not in new_log
    for secret in (*REDACTION_CANARIES.values(), "synthetic/private/session.wav"):
        assert secret not in old_log
        assert secret not in new_log


def test_log_rotation_keeps_three_files_of_at_most_ten_mib(tmp_path: Path, isolated_logger):
    from here.logging_setup import configure_logging

    configure_logging(tmp_path)
    # Ordinary synthetic messages cross more than three rotations without sleep.
    chunk = "a" * MIB
    for index in range(36):
        isolated_logger.info("rotation-marker-{:02d} {}", index, chunk)
    isolated_logger.complete()

    files = sorted(path for path in (tmp_path / "logs").iterdir() if path.is_file())
    assert len(files) == 3
    assert all(0 < path.stat().st_size <= 10 * MIB for path in files)
    active_log = (tmp_path / "logs" / "here.log").read_text(encoding="utf-8")
    assert "rotation-marker-35" in active_log
    assert all("rotation-marker-00" not in path.read_text(encoding="utf-8") for path in files)
