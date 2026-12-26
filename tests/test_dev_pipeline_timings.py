"""Offline pipeline timings with a deterministic monotonic clock and real Qt delivery."""

from dataclasses import replace

import pytest
from here import logging_setup
from here.config import paths
from here.intelligence import assistant_semantic as semantic
from here.intelligence.assistant_remote import CredentialWindow, _private_summary_input
from here.intelligence.assistant_types import Card, Preferences, _TimingTrace
from here.ui import assistant_halo
from here.ui.dev_logs import HaloLogDialog
from PySide6.QtWidgets import QWidget
from test_halo_log_fields import product_log as product_log

QUESTION = "¿Cómo funciona el radar?"
CALC = "512 por 500."


@pytest.fixture
def session(qtbot, tmp_path, monkeypatch):
    host = QWidget()
    qtbot.addWidget(host)
    clock = [10000.0]
    monkeypatch.setattr(paths, "_development_root", tmp_path)
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: clock[0])
    halo = assistant_halo.HaloAssistant(host, host, tmp_path)
    halo.set_project("demo")
    halo.prefs = Preferences(enabled=True)
    process = halo.engine.process_update

    def detect(*args, **kwargs):
        clock[0] += 0.013
        return process(*args, **kwargs)

    monkeypatch.setattr(halo.engine, "process_update", detect)
    halo.begin()
    yield halo, clock
    halo.shutdown()


def drain(halo, qtbot):
    qtbot.waitUntil(lambda: not halo.work and not halo.pending, timeout=3000)


def only_timing(halo):
    (row,) = halo.telemetry_snapshot()["timings"]
    return row


@pytest.fixture
def panel(session, qtbot, tmp_path, monkeypatch):
    halo, _ = session
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path))
    host = QWidget()
    qtbot.addWidget(host)
    dialog = HaloLogDialog(host, halo.telemetry_snapshot)
    dialog.reading = True
    dialog.show()
    yield dialog
    dialog.hide()


def assert_masked(halo, panel, *, wake_last=False):
    snapshot = halo.telemetry_snapshot()
    panel.refresh()
    assert panel.timings_table.rowCount() > 0
    for name, table in (("timings", panel.timings_table), ("trace", panel.trace_table)):
        assert len(snapshot[name]) == table.rowCount()
        if wake_last:
            assert snapshot[name] and "hora" in snapshot[name][-1]["excerpt"]
        for index, row in enumerate(snapshot[name]):
            if not wake_last or index < table.rowCount() - 1:
                assert row["excerpt"] == "[privado]"
            item = table.item(index, 1)
            assert item is not None and item.text() == row["excerpt"]
            assert item.toolTip() in ("", row["excerpt"])


@pytest.mark.parametrize(
    "phrase",
    [
        "Mi P.I.N. es 4832.",
        "Mi P. I. N. es 4832.",
        "Mi P I N es 4832.",
        "Mi D. N. I. es 4832.",
        "Mi D N I es 4832.",
        "Mi C. V. V. es 483.",
        "Mi C. V. C. es 483.",
        "Mi O. T. P. es 4832.",
        "Mi C. U. I. T. es 4832.",
        "Mi C. U. I. L. es 4832.",
        "Mi d.n.i. es 4832.",
        "Mi c.v.v. es 483.",
        "Mi o.t.p. es 4832.",
        "Mi c.u.i.t. es 4832.",
        "Mi c.u.i.l. es 4832.",
        "Mi D.N.I.4832.",
        "C.U.I.T.4832.",
        "Bearer aB12.",
        "Bearer: aB12.",
        "Bearer = aB12.",
        "Abrí intranet.equipo.example.org.",
        "Abrí a.b.example.org.",
        "Abrí 192.168.1.5.",
        "Abrí 172.16.0.4.",
        "Abrí 8.8.8.8:8888.",
        "Abrí 10.0.0.1/caja/ZXQ.",
        "10.0.0.1.",
        "Abrí localhost.",
        "Abrí localhost:8080/caja/ZXQ.",
        "Abrí [::1]:8000/caja/ZXQ.",
        "Abrí [fe80::1%25eth0]:8000/caja/ZXQ.",
        "4832.",
        "4832,",
        "4832;",
        "48321.",
    ],
)
def test_sensitive_excerpts_in_memory_and_open_panel(session, panel, qtbot, phrase):
    halo, _ = session
    halo.feed(phrase)
    if halo.buffer:
        halo._flush()
    drain(halo, qtbot)
    assert_masked(halo, panel)


def test_split_bearer_in_open_panel(session, panel, qtbot):
    halo, _ = session
    for phrase in ("Bearer.", "aB12."):
        halo.feed(phrase)
        drain(halo, qtbot)
        assert_masked(halo, panel)
    assert panel.timings_table.rowCount() == 2


@pytest.mark.parametrize("label", ["P. I. N.", "D N I", "C. V. C.", "O. T P", "C U. I. L."])
def test_spelled_credential_opens_window(label):
    window = CredentialWindow()
    assert window.blocks(f"Mi {label} es.", now=10.0)
    assert window.blocks("48.", now=11.0)
    assert window.blocks("32.", now=12.0)
    assert not window.blocks("Python 3.13.", now=26.0)


def test_bearer_masks_only_the_pending_token():
    window = CredentialWindow()
    for label in ("Bearer:", "Bearer =", "Authorization: Bearer."):
        assert _private_summary_input(label, window)
        assert _private_summary_input("aB12.", window)
        assert not _private_summary_input("Python 3.13", window)
    assert _private_summary_input("Bearer = aB12", window)
    assert not _private_summary_input("41.52", window)


@pytest.mark.parametrize(
    "announcement,continuation",
    [
        ("Mi PIN es.", ("1234.",)),
        ("Mi PIN es.", ("12.", "34.")),
        ("Mi P. I. N. es.", ("48.", "32.")),
    ],
)
def test_delayed_pin_continuation_in_open_panel(session, panel, qtbot, announcement, continuation):
    halo, clock = session
    halo.prefs = replace(halo.prefs, wake="Javier")
    halo.feed(announcement)
    drain(halo, qtbot)
    assert_masked(halo, panel)
    clock[0] += 16
    for phrase in continuation:
        halo.feed(phrase)
        drain(halo, qtbot)
    assert panel.isVisible()
    assert len(halo.telemetry_snapshot()["timings"]) == 1 + len(continuation)
    assert_masked(halo, panel)
    halo.feed("Javier, ¿qué hora es?")
    drain(halo, qtbot)
    assert_masked(halo, panel, wake_last=True)
    assert panel.timings_table.rowCount() == 2 + len(continuation)


@pytest.mark.parametrize("phrase", ["Python 3.13.", "41.52.", "21/12/2026.", "EE.UU.", "U.S.A."])
def test_non_secret_versions_decimals_and_dates_remain_visible(session, panel, qtbot, phrase):
    halo, _ = session
    halo.feed(phrase)
    drain(halo, qtbot)
    panel.refresh()
    assert phrase.rstrip(".") in only_timing(halo)["excerpt"]
    item = panel.timings_table.item(0, 1)
    assert item is not None and phrase.rstrip(".") in item.text()


@pytest.mark.parametrize("reset", [True, False])
def test_open_panel_clears_both_tables_synchronously(session, panel, qtbot, reset):
    halo, _ = session
    halo.feed(CALC)
    drain(halo, qtbot)
    panel.refresh()
    assert panel.trace_table.rowCount() == panel.timings_table.rowCount() == 1
    if reset:
        halo.reset_library()
    else:
        halo.set_project("another")
    # Never wait for the two-second poll to remove the previous project's fragments.
    assert panel.trace_table.rowCount() == panel.timings_table.rowCount() == 0
    assert not halo.telemetry_snapshot()["trace"] and not halo.telemetry_snapshot()["timings"]


def test_local_stable_and_first_nonempty_partial(session, qtbot):
    halo, clock = session
    halo.feed("  ", final=False)
    clock[0] += 1
    halo.feed("parcial", final=False)
    clock[0] += 0.32
    halo.feed("otro", final=False)
    clock[0] += 0.1
    halo.feed("512 por 500")
    assert halo.stable.isActive()
    clock[0] += 0.52
    halo._flush()
    drain(halo, qtbot)
    row = only_timing(halo)
    assert row["path"] == "Local"
    assert row["stt_ms"] == 420
    assert row["wait_ms"] == 520
    assert row["local_ms"] == 13
    assert row["ui_ms"] == 0
    assert row["total_ms"] == 533 and row["total"] == "533 ms"
    assert "STT 420 ms" in row["breakdown"] and "Espera 520 ms" in row["breakdown"]
    assert "Local 13 ms" in row["breakdown"] and "UI 0 ms" in row["breakdown"]
    assert row["semantic_ms"] is row["web_ms"] is row["compact_ms"] is None
    assert all(label not in row["breakdown"] for label in ("IA", "Web", "Compact"))
    assert "512" in row["excerpt"] and row["time"]
    row["excerpt"] = "modified"
    assert "512" in only_timing(halo)["excerpt"]
    halo.feed("¿qué hora es?")
    drain(halo, qtbot)
    snapshot = halo.telemetry_snapshot()
    first, second = snapshot["timings"]
    assert second["stt_ms"] is None and "STT" not in second["breakdown"]
    assert second["path"] == "Local" and second["total_ms"] == 13
    assert snapshot["avg_local_ms"] == (first["total_ms"] + second["total_ms"]) / 2
    assert snapshot["avg_stt_ms"] == 420.0
    assert snapshot["avg_direct_ai_ms"] is snapshot["avg_web_ms"] is None


@pytest.mark.parametrize(
    "boundary", ["pause", "end", "begin", "project", "reset", "expired", "60s"]
)
def test_partial_lifetime(session, qtbot, boundary):
    halo, clock = session
    halo.feed("parcial", final=False)
    clock[0] += 0.42
    if boundary == "pause":
        halo.pause(True)
        halo.pause(False)
    elif boundary == "end":
        halo.end()
        assert halo._turn_partial_at is None
        halo.begin()
    elif boundary == "begin":
        halo.begin()
    elif boundary in ("project", "reset"):
        if boundary == "project":
            halo.set_project("elsewhere")
        else:
            halo.reset_library()
        assert halo._turn_partial_at is None
        halo.prefs = Preferences(enabled=True)
        halo.begin()
    else:
        clock[0] = 10060.0 if boundary == "60s" else 10060.001
    halo.feed(CALC)
    drain(halo, qtbot)
    assert only_timing(halo)["stt_ms"] == (60000 if boundary == "60s" else None)


def test_pinned_queue_measures_until_presentation(session, qtbot):
    halo, clock = session
    halo.feed(CALC)
    drain(halo, qtbot)
    halo.bubble.pin.setChecked(True)
    halo.feed("¿qué hora es?")
    drain(halo, qtbot)
    assert len(halo.waiting) == 1 and only_timing(halo)["path"] == "Local"
    clock[0] += 2.4
    halo.bubble.pin.setChecked(False)
    halo._action("close")
    first, queued = halo.telemetry_snapshot()["timings"]
    assert first["ui_ms"] == 0 and queued["ui_ms"] == 2400
    assert queued["total_ms"] == 2413
    assert queued["total"].replace(",", ".") == "2.41 s"


@pytest.mark.parametrize("group", ["tasks", ""])
def test_pinned_queue_replacement_or_overflow_ends_displaced_trace(session, group):
    halo, clock = session
    halo._present(Card("dates", "Hora", "Las tres."))
    halo.bubble.pin.setChecked(True)
    capacity = 1 if group else halo.waiting.maxlen
    for index in range(capacity + 1):
        trace = _TimingTrace(clock[0], f"Turno {index}")
        card = Card("tasks", "Pendientes", f"Tarea {index}", group=group, _timing=trace)
        halo._deliver(card)
        clock[0] += 0.25
    assert len(halo.waiting) == capacity
    displaced = only_timing(halo)
    assert displaced["path"] == "Omitida" and displaced["excerpt"] == "Turno 0"
    assert displaced["ui_ms"] is None and displaced["total_ms"] == 250 * capacity
    halo.bubble.pin.setChecked(False)
    halo._action("close")
    _, shown = halo.telemetry_snapshot()["timings"]
    assert shown["excerpt"] == "Turno 1" and shown["ui_ms"] == 250 * capacity


@pytest.mark.parametrize("batch", [False, True])
def test_direct_answer_includes_batch_wait(session, qtbot, monkeypatch, batch):
    halo, clock = session
    halo.prefs = replace(halo.prefs, ai=True, intensity=2)

    def evaluate(*args):
        clock[0] += 1.55
        answer = Card("questions", "Dato", "Una respuesta.")
        return semantic.SemanticOutcome(
            "direct_answer", answer, reason="helpful", elapsed_seconds=1.55
        )

    monkeypatch.setattr(semantic, "evaluate", evaluate)
    halo.feed("El jardín tiene rosas." if batch else QUESTION)
    drain(halo, qtbot)
    if batch:
        assert halo._non_urgent_batch
        clock[0] += 7
        halo._flush_batch()
        drain(halo, qtbot)
    row = only_timing(halo)
    assert row["path"] == "Directo IA" and row["semantic_ms"] == 1550
    assert row["wait_ms"] == (7000 if batch else 0)
    assert row["local_ms"] == 13 and row["ui_ms"] == 0
    assert row["web_ms"] is row["compact_ms"] is None
    assert row["total_ms"] == (8563 if batch else 1563)
    assert halo.telemetry_snapshot()["avg_direct_ai_ms"] == row["total_ms"]


@pytest.mark.parametrize("compact,pinned", [(None, False), (620, False), (620, True)])
def test_routed_web_and_cached_answer(session, qtbot, monkeypatch, compact, pinned, product_log):
    halo, clock = session
    halo.prefs = replace(halo.prefs, ai=True, web=True)
    marker = Card("search", "Búsqueda", "", query="radar", intent="web")

    def evaluate(*args):
        clock[0] += 0.25
        return semantic.SemanticOutcome(
            "web_search", marker, reason="needs_web", elapsed_seconds=0.25
        )

    def lookup(card, *args):
        clock[0] += 2.84 + (compact or 0) / 1000
        return replace(
            card, body="Resultado.", url="https://example.org/", web_ms=2840, compact_ms=compact
        )

    monkeypatch.setattr(semantic, "evaluate", evaluate)
    monkeypatch.setattr(assistant_halo, "_lookup", lookup)
    halo.feed(QUESTION)
    drain(halo, qtbot)
    row = only_timing(halo)
    assert row["path"] == "Web" and row["semantic_ms"] == 250
    assert row["web_ms"] == 2840 and row["compact_ms"] == compact
    assert ("Compact" in row["breakdown"]) == (compact is not None)
    assert row["total_ms"] == 3103 + (compact or 0)
    clock[0] += 90
    halo.bubble.pin.setChecked(pinned)
    halo.feed(QUESTION)
    drain(halo, qtbot)
    if pinned:
        assert len(halo.waiting) == 1
        assert only_timing(halo)["path"] == "Web"
        clock[0] += 2.4
        halo.bubble.pin.setChecked(False)
        halo._action("close")
    snapshot = halo.telemetry_snapshot()
    assert snapshot["web_calls"] == 1 and snapshot["cache_hits"] == 1
    _, cached = snapshot["timings"]
    assert cached["path"] == "Caché"
    assert cached["web_ms"] is cached["compact_ms"] is None
    assert snapshot["avg_web_ms"] == row["total_ms"]
    assert cached["ui_ms"] == (2400 if pinned else 0)
    assert cached["total_ms"] == 263 + cached["ui_ms"]
    events = logging_setup.recent_halo_events(product_log)
    hit, original = [event for event in events if event["event"] == "pipeline_timing"]
    assert original["reason"] == "routed_web"
    assert hit["reason"] == "cache_hit" and hit["mode"] == "web"
    assert hit["ui_ms"] == cached["ui_ms"] and hit["total_ms"] == cached["total_ms"]
    assert "web_ms" not in hit and "compact_ms" not in hit


@pytest.mark.parametrize("reason,path", [("chatter", "Silencio IA"), ("api_error", "Error")])
def test_no_card_terminal(session, qtbot, monkeypatch, reason, path):
    halo, clock = session
    halo.prefs = replace(halo.prefs, ai=True)

    def evaluate(*args):
        clock[0] += 0.75
        return semantic.SemanticOutcome("silent", reason=reason, elapsed_seconds=0.75)

    monkeypatch.setattr(semantic, "evaluate", evaluate)
    halo.feed(QUESTION)
    drain(halo, qtbot)
    row = only_timing(halo)
    assert row["path"] == path and row["semantic_ms"] == 750
    assert row["total_ms"] == 763
    assert row["ui_ms"] is row["web_ms"] is row["compact_ms"] is None
    assert halo.telemetry_snapshot()["avg_direct_ai_ms"] is None


@pytest.mark.parametrize(
    "turns",
    [
        ("Mi PIN es 1234.",),
        ("Mi DNI es 12345678.",),
        ("Bearer secret_test_token.",),
        ("Abrí https://example.org/oculto.",),
        ("Mi PIN es", "12", "34"),
    ],
)
def test_private_turns_and_split_credentials(session, qtbot, turns):
    halo, _ = session
    for phrase in turns:
        halo.feed(phrase)
    drain(halo, qtbot)
    rows = halo.telemetry_snapshot()["timings"]
    assert [row["excerpt"] for row in rows] == ["[privado]"] * len(turns)
    assert all(turn not in str(rows) for turn in turns if len(turn) > 2)


def test_semantic_privacy_verdict_masks_both_tables(session, qtbot, monkeypatch):
    halo, _ = session
    halo.prefs = replace(halo.prefs, ai=True)
    verdict = semantic.SemanticOutcome("silent", reason="private_info")
    monkeypatch.setattr(semantic, "evaluate", lambda *args: verdict)
    halo.feed(QUESTION)
    drain(halo, qtbot)
    snapshot = halo.telemetry_snapshot()
    for table in ("timings", "trace"):
        (row,) = snapshot[table]
        assert row["excerpt"] == "[privado]"
    assert "radar" not in str(snapshot)


def test_sensitive_partial_masks_confirmed_turn_only(session, qtbot):
    halo, clock = session
    halo.feed("mi CI es", final=False)
    clock[0] += 0.3
    halo.feed(CALC)
    drain(halo, qtbot)
    row = only_timing(halo)
    assert row["stt_ms"] == 300 and row["excerpt"] == "[privado]"
    assert "512" not in str(halo.telemetry_snapshot()["trace"])
    halo.feed("¿qué hora es?")
    drain(halo, qtbot)
    _, next_row = halo.telemetry_snapshot()["timings"]
    assert "hora" in next_row["excerpt"]


@pytest.mark.parametrize("reset", [True, False])
def test_history_bounded_and_cleared(session, reset):
    halo, _ = session
    for _ in range(85):
        halo.feed("Mi PIN es 1234.")
    assert len(halo.telemetry_snapshot()["timings"]) == 80
    if reset:
        halo.reset_library()
    else:
        halo.set_project("elsewhere")
    assert halo.telemetry_snapshot()["timings"] == []


@pytest.mark.parametrize("dev", [False, True])
def test_pipeline_call_site_gate(session, qtbot, monkeypatch, tmp_path, dev):
    halo, _ = session
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "_development_root", tmp_path if dev else None)
    events = []

    def capture(event, **fields):
        if event == "pipeline_timing":
            events.append(fields)

    monkeypatch.setattr(assistant_halo.logging_setup, "halo_log", capture)
    assert paths.is_development() is dev
    halo.feed(CALC)
    drain(halo, qtbot)
    if not dev:
        assert not events and not halo.telemetry_snapshot().get("timings")
        return
    (fields,) = events
    assert fields["category"] == "calculation" and fields["mode"] == "local"
    assert fields["local_ms"] == fields["total_ms"] == 13
    assert fields["elapsed_seconds"] == 0.013
    assert fields.keys() <= {
        "category",
        "mode",
        "reason",
        "wait_ms",
        "local_ms",
        "ui_ms",
        "total_ms",
        "elapsed_seconds",
    }
