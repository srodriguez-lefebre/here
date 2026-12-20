"""The diagnostic export must keep useful Halo metadata, never content."""

import json

import pytest
from here import logging_setup as logs
from loguru import logger


@pytest.fixture
def product_log(monkeypatch, tmp_path):
    monkeypatch.setattr(logger, "_core", type(getattr(logger, "_core"))())
    logs.configure_logging(tmp_path)
    try:
        yield tmp_path
    finally:
        logger.remove()


def test_halo_events_keep_safe_fields_and_survive_export(product_log):
    op = "5c04a93c-d416-4193-8a14-1928245198ea"
    logs.halo_log(
        "lookup_failed",
        category="weather",
        reason="api_error",
        elapsed_seconds=1.25,
        http_status=429,
        operation_id=op,
        mode="web",
    )
    logs.halo_log("session_start", mode="audio_only", reason="not_live")
    raw = (product_log / "logs/here.log").read_bytes()
    assert logs.sanitized_log_members(product_log) == {"logs/here.log": raw}
    failure, session = map(json.loads, raw.splitlines())
    assert failure.pop("time_utc")
    assert failure == dict(
        stage="halo",
        event="lookup_failed",
        category="weather",
        reason="api_error",
        mode="web",
        level="WARNING",
        elapsed_seconds=1.25,
        http_status=429,
        operation_id=op,
    )
    assert session["event"] == "session_start" and session["reason"] == "not_live"
    assert session["mode"] == "audio_only"


def test_unknown_fields_categories_and_invalid_values_never_reach_export(product_log):
    secret = "synthetic-private-text"
    logs.halo_log(
        secret,
        category=secret,
        reason=secret,
        operation_id=secret,
        mode=secret,
        elapsed_seconds=float("inf"),
        http_status=999,
    )
    logger.bind(
        stage="halo",
        event="lookup_failed",
        reason=secret,
        category=secret,
        mode=secret,
        http_status=True,
        query=secret,
        url=secret,
    ).warning(secret)
    logger.bind(event="lookup_failed", reason="api_error", http_status=404).info(secret)
    raw = (product_log / "logs/here.log").read_bytes()
    assert secret.encode() not in raw
    assert logs.sanitized_log_members(product_log) == {"logs/here.log": raw}
    rows = [json.loads(line) for line in raw.splitlines()]
    assert all(
        not set(item).intersection({"http_status", "reason", "category", "mode", "elapsed_seconds"})
        for item in rows
    )
    assert sum(row.get("event") == "lookup_failed" for row in rows) == 1


def test_recent_halo_events_read_across_rotation_and_ignore_untrusted_lines(product_log):
    logs.halo_log("lookup_failed", reason="timeout")
    current = product_log / "logs/here.log"
    current.rename(current.with_name("here.1.log"))
    logs.halo_log("lookup_completed", http_status=200)
    line = current.read_bytes()
    with current.open("ab") as stream:
        stream.write(line.replace(b'"stage"', b'"private":"hidden","stage"'))
        stream.write(b"invalid json\n" + line.rstrip())
    events = logs.recent_halo_events(product_log)
    assert [event["event"] for event in events] == ["lookup_completed", "lookup_failed"]
    assert events[1]["reason"] == "timeout"
    current.write_bytes(b"!" * 65536 + b"\n" + line * 90)
    events = logs.recent_halo_events(product_log)
    assert len(events) == 80
    assert all(event["event"] == "lookup_completed" for event in events)
