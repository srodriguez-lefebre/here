"""Synthetic Halo interactions for consulted pages and direct citations."""

import pytest
from here.intelligence.assistant_types import Card
from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox
from test_assistant_capsule import halo as halo
from test_assistant_capsule import underlined, word_point

PAGES = ("https://weather.example.com/forecast", "https://second.example.com/day")


@pytest.fixture
def opened(monkeypatch):
    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: urls.append(url.toString()))
    # A regression to the generic source dialog must not block the test.
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    return urls


def test_consulted_pages_have_a_separate_footer_without_implying_a_citation(halo):
    card = Card("weather", "Clima", "Refresca a las 20 h.", consulted_urls=PAGES)
    halo._deliver(card)
    bubble = halo.bubble
    content = bubble.content
    assert content.text() == f"{card.body}\nFuentes"
    assert underlined(content, "Fuentes") and not underlined(content, "Refresca")
    assert bubble.source in bubble.menu.actions()
    assert bubble.source.isVisible() and bubble.source.isEnabled()
    hint = content.source_hint.casefold()
    assert "consultadas" in hint and "sin cita" in hint


def test_multiple_cited_pages_are_not_labeled_uncited(halo):
    halo._deliver(
        Card("weather", "Clima", "Soleado.", consulted_urls=PAGES, multiple_citations=True)
    )
    assert "Páginas citadas" in halo.bubble.content.source_hint
    halo.bubble.source.trigger()
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    try:
        assert menu.actions()[0].text() == "Páginas citadas"
    finally:
        menu.close()


@pytest.mark.parametrize("entry", ["footer", "menu"])
def test_consulted_pages_require_a_choice_before_opening_any_url(halo, qtbot, opened, entry):
    halo._deliver(Card("weather", "Clima", "Soleado.", consulted_urls=PAGES))
    bubble = halo.bubble
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    if entry == "footer":
        content = bubble.content
        qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "Fuentes"))
    else:
        bubble.source.trigger()
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu) and menu.isVisible()
    try:
        assert not opened
        choices = [action for action in menu.actions() if action.isEnabled()]
        assert [action.toolTip() for action in choices] == list(PAGES)
        assert "weather.example.com" in choices[0].text()
        assert "second.example.com" in choices[1].text()
        second = menu.actionGeometry(choices[1]).center()
        qtbot.mouseClick(menu, Qt.MouseButton.LeftButton, pos=second)
        assert opened == [PAGES[1]]
    finally:
        menu.close()


def test_direct_citation_still_opens_the_annotated_word(halo, qtbot, opened):
    card = Card("weather", "Clima", "Soleado.", url=PAGES[0], source_spans=((0, 7),))
    halo._deliver(card)
    content = halo.bubble.content
    assert content.text() == card.body and underlined(content, "Soleado")
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "Soleado"))
    assert opened == [card.url]


@pytest.mark.parametrize("change", ["urgent", "end", "close"])
def test_old_source_menu_cannot_survive_a_card_change(halo, opened, change):
    halo._deliver(Card("weather", "Clima", "Soleado.", consulted_urls=PAGES))
    halo.bubble.source.trigger()
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    try:
        if change == "urgent":
            halo._deliver(Card("calculation", "Cuenta", "15", urgent=True))
        elif change == "end":
            halo.end()
        else:
            halo._action("close")
        assert not menu.isVisible()
        assert not opened
    finally:
        menu.close()
