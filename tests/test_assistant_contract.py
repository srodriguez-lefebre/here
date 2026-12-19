"""Synthetic public contracts shared by detection, transport and Halo."""

from pathlib import Path
from socket import socket

import pytest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot


def test_local_and_invoked_calculation() -> None:
    from here.intelligence.assistant_local import Engine
    from here.intelligence.assistant_types import Preferences

    for prompt in ("¿Cuánto es 19 + 23?", "Che, Here, calculá 19 + 23"):
        cards = Engine().process(prompt, Preferences(enabled=True))
        assert any(c.category == "calculation" and "42" in c.body for c in cards)


def test_live_tasks() -> None:
    from here.intelligence.assistant_local import Engine
    from here.intelligence.assistant_types import Preferences

    engine = Engine()
    items = ["pedir presupuesto", "revisar planos", "llamar al taller", "cotizar", "avisar"]
    for item in items:
        cards = engine.process(f"Pendiente: {item}", Preferences(enabled=True))
    tasks = [c for c in cards if c.category == "tasks"]
    assert len(tasks) == 1
    assert all(item in tasks[0].body.lower() for item in items)


def test_price_evidence() -> None:
    from here.intelligence.assistant_local import Engine
    from here.intelligence.assistant_types import Preferences

    engine = Engine()
    original = "El monitor cuesta 100 USD."
    engine.set_context(
        [dict(meeting_id="m1", title="Virtual", text=original, started_at="2026-01-10T13:00:00Z")]
    )
    prefs = Preferences(enabled=True)
    for other in ("El monitor cuesta 150 EUR.", "El teclado cuesta 150 USD."):
        assert all(c.category != "prices" for c in engine.process(other, prefs))
    prices = [
        c for c in engine.process("El monitor cuesta 150 USD.", prefs) if c.category == "prices"
    ]
    assert prices and prices[0].meeting_id == "m1"
    assert prices[0].quote in original and "100" in prices[0].quote


def test_implicit_weather() -> None:
    from here.intelligence.assistant_local import Engine
    from here.intelligence.assistant_types import Preferences

    prefs = Preferences(enabled=True, city="Rosario", web=True)
    cards = Engine().process("Qué lindo día, voy a salir", prefs)
    assert any(c.category == "weather" and "Rosario" in c.query for c in cards)


def test_offline_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from here.intelligence.assistant_remote import lookup
    from here.intelligence.assistant_types import Card, Preferences

    monkeypatch.setattr(socket, "connect", lambda *_: pytest.fail("Unexpected network"))
    card = Card("search", "Web", "", query="astronomía")
    assert lookup(card, Preferences(enabled=True)) is None


def test_disabled_halo(qtbot: QtBot, tmp_path: Path) -> None:
    from here.ui.assistant_halo import HaloAssistant

    parent, overlay = QWidget(), QWidget()
    qtbot.addWidget(parent)
    qtbot.addWidget(overlay)
    halo = HaloAssistant(parent, overlay, tmp_path)
    try:
        halo.set_project("sample")
        assert not halo.enabled
        halo.set_context([])
        halo.begin()
        halo.feed("Here, cuánto es 6", final=False)
        halo.pause(True)
        halo.pause(False)
        halo.feed("Here, cuánto es 6 + 7")
        halo.end()
        assert not halo.history
    finally:
        halo.shutdown()
