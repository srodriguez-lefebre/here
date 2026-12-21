"""The diagnostic export must keep useful Halo metadata, never content."""

import json
from threading import Event
from typing import Any

import pytest
from here import logging_setup as logs
from here.application.processing import SessionProcessor
from here.config import paths
from here.recording.models import RecordingSession
from here.transcription.client import TranscriptionResult
from here.ui.dev_logs import _row
from loguru import logger
from test_here_realtime import _feed
from test_here_realtime import create as create
from test_here_realtime import wire as wire


@pytest.fixture
def product_log(monkeypatch, tmp_path):
    monkeypatch.setattr(logger, "_core", type(getattr(logger, "_core"))())
    logs.configure_logging(tmp_path)
    try:
        yield tmp_path
    finally:
        logger.remove()


@pytest.mark.parametrize(
    "event,reason",
    [("realtime_turn_failed", "api_error"), ("realtime_reconnecting", "connection_error")],
)
def test_live_dictation_events_are_safe_and_readable(product_log, event, reason):
    with logger.contextualize(transcript="private-text", audio="private-pcm", key="private-key"):
        logs.halo_log(event, mode="realtime", reason=reason)
        logs.halo_log("realtime_unknown", mode="realtime", reason=reason)
    [entry] = logs.recent_halo_events(product_log)
    assert (entry["event"], entry["mode"], entry["reason"]) == (event, "realtime", reason)
    assert all(_row(entry)[1:4])
    raw = (product_log / "logs/here.log").read_bytes()
    assert b"private-" not in raw and b"realtime_unknown" not in raw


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


def test_weather_citation_reasons_survive_sanitized_export_and_have_spanish_details(product_log):
    reasons = {
        "citation_missing": ("cita", "fuente", "enlace"),
        "citation_bounds": ("cita", "rango", "texto"),
        "citation_url": ("url", "enlace", "dirección"),
        "citation_type": ("cita", "tipo", "formato"),
        "weather_feed_only": ("clima", "meteorológ", "pronóstico", "tiempo"),
    }
    secret = "https://private.example.com/query"
    for reason in reasons:
        logger.bind(
            stage="halo",
            event="lookup_failed",
            category="weather",
            mode="web",
            http_status=200,
            reason=reason,
            query=secret,
            url=secret,
        ).warning(secret)
    raw = (product_log / "logs/here.log").read_bytes()
    assert secret.encode() not in raw
    assert logs.sanitized_log_members(product_log) == {"logs/here.log": raw}
    events = logs.recent_halo_events(product_log)
    assert {e.get("reason") for e in events} == set(reasons)
    details = set()
    for event in events:
        code = event["reason"]
        assert isinstance(code, str)
        detail = _row(event)[3].casefold()
        assert "http 200" in detail and code not in detail
        assert any(word in detail for word in reasons[code])
        details.add(detail)
    assert len(details) == len(reasons)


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


def test_dev_shows_when_mixed_audio_connects_without_saving_it(
    product_log, wire, create, monkeypatch
):
    monkeypatch.setattr(paths, "is_development", lambda: True)
    worker = create()
    _feed(worker)
    assert worker.complete().final_text == "Confirmado"
    ready, connecting = logs.recent_halo_events(product_log)
    assert connecting["event"] == "realtime_connecting"
    assert ready["event"] == "realtime_ready"
    duration = ready["elapsed_seconds"]
    assert isinstance(duration, (float, int)) and duration >= 0
    assert all(_row(e)[1] == "Tiempo real" for e in (connecting, ready))
    raw = (product_log / "logs/here.log").read_bytes()
    assert b"Confirmado" not in raw and b"synthetic-only" not in raw


def test_dev_distinguishes_live_audio_loss_from_user_cancellation(
    product_log, wire, create, monkeypatch
):
    monkeypatch.setattr(paths, "is_development", lambda: True)
    worker = create()
    worker.invalidate(RuntimeError("synthetic-private-detail"))
    worker.wait_closed()
    processor = SessionProcessor(transcribe=lambda *a, **kw: TranscriptionResult("ok", "ok"))
    result = processor._transcribe_outcome(
        RecordingSession(sources=[]),
        use_alt_transcription_model=False,
        live_controller=worker,
        cancel_event=Event(),
        mode="realtime",
        glossary="",
    )
    assert result.fallback_used and result.result is not None and result.result.final_text == "ok"
    fallback, failure = logs.recent_halo_events(product_log)
    assert fallback["event"] == "realtime_fallback"
    assert failure["event"] == "realtime_failed" and failure["reason"] == "audio_incomplete"
    assert _row(failure)[3] and _row(fallback)[2]
    logs.halo_log("realtime_failed", mode="realtime", reason="queue_overflow")
    assert "cola" in _row(logs.recent_halo_events(product_log)[0])[3].lower()
    assert b"synthetic-private-detail" not in (product_log / "logs/here.log").read_bytes()


def test_cancel_during_connection_log_does_not_open_socket(wire, create, monkeypatch):
    monkeypatch.setattr(paths, "is_development", lambda: True)
    worker = create()
    observed = []

    def cancel(event, **kwargs):
        observed.append(event)
        worker.request_abort()

    monkeypatch.setattr(logs, "halo_log", cancel)
    _feed(worker)
    with pytest.raises(RuntimeError, match="Live transcription failed"):
        worker.complete()
    worker.wait_closed()
    assert observed == ["realtime_connecting"]
    assert not wire.calls


def test_semantic_usage_only_exports_bounded_integer_counts(product_log):
    bad: Any  # Deliberately exercise invalid runtime types at the logging boundary.
    for bad in (True, -1, 2.0, "synthetic-secret", 10**12 + 1):
        logs.halo_log("semantic_evaluated", reason="helpful", input_tokens=bad, output_tokens=bad)
    logs.halo_log("semantic_evaluated", reason="helpful", input_tokens=100, output_tokens=0)
    valid, *invalid = logs.recent_halo_events(product_log)
    assert valid["input_tokens"] == 100 and valid["output_tokens"] == 0
    assert len(invalid) == 5
    assert all("input_tokens" not in row and "output_tokens" not in row for row in invalid)
    raw = (product_log / "logs/here.log").read_bytes()
    assert b"synthetic-secret" not in raw
    assert logs.sanitized_log_members(product_log) == {"logs/here.log": raw}
