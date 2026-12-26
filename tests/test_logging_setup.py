"""A pipeline record may contain controlled codes and bounded durations only."""

import json

import pytest
from here import logging_setup as logs
from here.config import paths
from loguru import logger
from test_assistant_flow import assistant as assistant
from test_halo_log_fields import product_log as product_log


@pytest.mark.parametrize("dev", [True, False])
def test_pipeline_from_live_input_to_disk(assistant, qtbot, product_log, monkeypatch, dev):
    monkeypatch.setattr(paths, "_development_root", product_log if dev else None)
    assistant.feed("Mi PIN es 743128.")
    assistant.feed("parcial-canario", final=False)
    assistant.feed("512 por 500.")
    qtbot.waitUntil(lambda: assistant.current is not None)
    raw = (product_log / "logs/here.log").read_bytes()
    assert all(value not in raw for value in (b"743128", b"parcial-canario", b"512 por 500"))
    records = [e for e in logs.recent_halo_events(product_log) if e["event"] == "pipeline_timing"]
    if dev:
        shown, private = records
        assert private["reason"] == "private_info" and "local_ms" not in private
        assert shown["category"] == "calculation"
        assert shown["stt_ms"] == assistant.telemetry_snapshot()["timings"][-1]["stt_ms"]
        assert "web_ms" not in shown and "semantic_ms" not in shown
    else:
        assert not records


def test_pipeline_timing_never_writes_to_installed_profile(product_log, monkeypatch):
    monkeypatch.setenv("HERE_DATA_DIR", str(product_log))
    monkeypatch.setattr(paths, "_development_root", None)
    assert not paths.is_development()
    logs.halo_log("session_start", mode="live")
    path = product_log / "logs/here.log"
    before = path.read_bytes()
    logs.halo_log("pipeline_timing", mode="local", total_ms=10, elapsed_seconds=0.01)
    assert path.read_bytes() == before


def test_pipeline_timing_retains_only_stage_times_and_controlled_codes(product_log, monkeypatch):
    monkeypatch.setattr(paths, "_development_root", product_log)
    secret = "https://example.invalid/private-transcript"
    with logger.contextualize(
        transcript=secret,
        excerpt=secret,
        query=secret,
        url=secret,
        reasoning=secret,
        unknown_ms=42,
        duration_seconds=1,
        error_type="ValueError",
    ):
        logs.halo_log(
            "pipeline_timing",
            category="weather",
            mode="web",
            reason="routed_web",
            stt_ms=420,
            wait_ms=0,
            local_ms=1,
            semantic_ms=1550,
            web_ms=2840,
            compact_ms=620,
            ui_ms=4,
            total_ms=5015,
            elapsed_seconds=5.015,
            input_tokens=33,
            output_tokens=12,
            http_status=200,
            operation_id="5c04a93c-d416-4193-8a14-1928245198ea",
        )
    raw = (product_log / "logs/here.log").read_bytes()
    assert secret.encode() not in raw
    [entry] = logs.recent_halo_events(product_log)
    assert json.loads(raw) == entry
    assert entry.pop("time_utc")
    assert entry == dict(
        stage="halo",
        event="pipeline_timing",
        level="INFO",
        category="weather",
        mode="web",
        reason="routed_web",
        stt_ms=420,
        wait_ms=0,
        local_ms=1,
        semantic_ms=1550,
        web_ms=2840,
        compact_ms=620,
        ui_ms=4,
        total_ms=5015,
        elapsed_seconds=5.015,
    )


@pytest.mark.parametrize("bad", [True, -1, 10**8 + 1, float("nan"), float("inf"), "private"])
def test_pipeline_timing_filters_untrusted_values_at_sink(product_log, monkeypatch, bad):
    monkeypatch.setattr(paths, "_development_root", product_log)
    logger.bind(
        stage="halo",
        event="pipeline_timing",
        mode="live",
        category="private",
        reason="private",
        stt_ms=bad,
        elapsed_seconds=bad,
        ui_ms=0.5,
        total_ms=10**8,
    ).info("private")
    logger.bind(stage="halo", event="session_start", total_ms=12).info("private")
    session, timing = logs.recent_halo_events(product_log)
    assert "total_ms" not in session
    assert set(timing) == {"stage", "event", "level", "time_utc", "ui_ms", "total_ms"}
    assert (timing["ui_ms"], timing["total_ms"]) == (0.5, 10**8)
    assert b"private" not in (product_log / "logs/here.log").read_bytes()
