"""Local, synthetic interactions with the floating Halo response."""

import pytest
from here.intelligence.assistant_types import Card, Preferences
from here.ui.assistant_halo import HaloAssistant
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import QPushButton, QToolButton, QWidget


@pytest.fixture
def halo(qtbot, tmp_path):
    # Windows offscreen does not discover the system fonts on its own.
    font = QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    host = QWidget()
    overlay = QWidget()
    qtbot.addWidget(host)
    qtbot.addWidget(overlay)
    overlay.setWindowFlag(Qt.WindowType.FramelessWindowHint)
    overlay.setGeometry(20, 20, 72, 72)
    overlay.show()
    assistant = HaloAssistant(host, overlay, tmp_path)
    assistant.set_project("sample")
    assistant.prefs = Preferences(enabled=True)
    assistant.begin()
    yield assistant
    assistant.shutdown()
    if font >= 0:
        QFontDatabase.removeApplicationFont(font)


def test_compact_response_opens_to_the_right_and_avoids_halo_at_screen_edge(halo, qtbot):
    bubble = halo.bubble
    bounds = bubble.overlay.screen().availableGeometry()
    halo._deliver(Card("calculation", "Cálculo", "3 × 5 = 15"))
    qtbot.waitUntil(lambda: bubble.pos() == bubble.anchor())
    rect = bubble.frameGeometry()
    assert bounds.contains(rect)
    ring = bubble.overlay.frameGeometry()
    assert 0 < rect.left() - ring.right() <= 20
    assert abs(rect.center().y() - ring.center().y()) <= 2
    assert rect.height() < 50
    assert rect.width() < 240
    assert not any(b.isVisible() for b in bubble.findChildren(QPushButton))
    assert bubble.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert bubble.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert bubble.expiry.isActive() and bubble.expiry.interval() == 5000

    bubble.overlay.move(bounds.bottomRight() - QPoint(95, 95))
    qtbot.waitUntil(lambda: bubble.pos() == bubble.anchor())
    assert bounds.contains(bubble.frameGeometry())
    assert not bubble.frameGeometry().intersects(bubble.overlay.frameGeometry())


def test_tapping_message_advances_queue_and_clears_final_text(halo, qtbot):
    bubble = halo.bubble
    first = Card("calculation", "Cálculo", "3 × 5 = 15")
    second = Card("weather", "Pronóstico", "Refresca a las 20 h")
    halo._deliver(first)
    halo._deliver(second)
    assert halo.current == first
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: halo.current == second, timeout=1000)
    assert bubble.isVisible() and second.body in bubble.content.text()
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not bubble.isVisible())
    assert not bubble.content.text() and not bubble.expiry.isActive()
    assert halo.current is None


def test_right_click_exposes_actions_and_project_change_closes_menu(halo, qtbot):
    bubble = halo.bubble
    halo._deliver(Card("calculation", "Cálculo", "3 × 5 = 15"))
    qtbot.mouseClick(bubble.content, Qt.MouseButton.RightButton)
    qtbot.waitUntil(bubble.menu.isVisible)
    labels = {a.text().replace("&", "") for a in bubble.menu.actions() if a.isVisible()}
    assert {"Fijar", "Silenciar", "Útil", "No útil", "No repetir", "Cerrar"} <= labels
    assert "Fuente" not in labels
    bubble.menu.close()
    halo._action("close")
    card = Card("prices", "Precio", "Antes eran $1.000", quote="Precio base", meeting_id="m")
    halo._deliver(card)
    qtbot.mouseClick(bubble.content, Qt.MouseButton.RightButton)
    qtbot.waitUntil(bubble.menu.isVisible)
    assert bubble.source in bubble.menu.actions() and bubble.source.isVisible()
    with qtbot.waitSignal(halo.evidenceRequested) as signal:
        qtbot.mouseClick(
            bubble.menu,
            Qt.MouseButton.LeftButton,
            pos=bubble.menu.actionGeometry(bubble.source).center(),
        )
    assert signal.args == ["m", "Precio base"]
    qtbot.mouseClick(bubble.content, Qt.MouseButton.RightButton)
    qtbot.waitUntil(bubble.menu.isVisible)
    halo.set_project("elsewhere")
    assert not bubble.menu.isVisible() and not bubble.isVisible()
    assert not bubble.content.text() and not halo.history


def test_group_grows_to_five_visible_items_and_pin_survives(halo, qtbot):
    bubble = halo.bubble
    halo._deliver(Card("tasks", "Pendientes", "Precio", group="list"))
    initial_width = bubble.width()
    bubble.pin.trigger()
    tasks = "Precio\nFecha de entrega\nEnvío\nForma de pago\nFirma <b>final</b>"
    halo._deliver(Card("tasks", "Pendientes", tasks, group="list"))
    qtbot.waitUntil(lambda: bubble.area.verticalScrollBar().maximum() == 0)
    assert bubble.width() > initial_width
    assert bubble.content.textFormat() == Qt.TextFormat.PlainText
    assert tasks in bubble.content.text()
    assert bubble.content.height() >= 5 * bubble.content.fontMetrics().lineSpacing() - 4
    assert bubble.pin.isChecked() and not bubble.expiry.isActive()
    assert len(halo.history) == 1
    bubble.pin.trigger()
    assert bubble.expiry.isActive() and bubble.expiry.interval() > 5000


def test_assisted_capture_reserves_room_before_the_first_response(halo, qtbot):
    halo.end()
    bubble = halo.bubble
    bounds = bubble.overlay.screen().availableGeometry()
    bubble.overlay.move(bounds.bottomRight() - QPoint(95, 95))
    edge = bubble.overlay.frameGeometry()
    halo.begin()
    qtbot.waitUntil(lambda: bubble.overlay.frameGeometry().left() < edge.left(), timeout=1000)
    reserved = bubble.overlay.frameGeometry()
    assert bounds.contains(reserved)
    assert not bubble.isVisible()
    halo._deliver(Card("calculation", "Cálculo", "3 × 5 = 15"))
    qtbot.waitUntil(lambda: bubble.pos() == bubble.anchor())
    assert bubble.overlay.frameGeometry() == reserved
    assert 0 < bubble.frameGeometry().left() - reserved.right() <= 20
    assert bounds.contains(bubble.frameGeometry())


def visible_tools(bubble):
    return {b.defaultAction(): b for b in bubble.findChildren(QToolButton) if b.isVisible()}


def test_thumb_icons_switch_votes_in_place(halo, qtbot):
    bubble = halo.bubble
    halo._deliver(Card("calculation", "Cálculo", "3 × 5 = 15"))
    tools = visible_tools(bubble)
    assert bubble.yes in tools and bubble.no in tools
    up, down = tools[bubble.yes], tools[bubble.no]
    assert not up.icon().isNull() and not down.icon().isNull()
    assert not up.isChecked() and not down.isChecked()
    for choice, other, feedback in ((up, down, 1), (down, up, -1)):
        qtbot.mouseClick(choice, Qt.MouseButton.LeftButton)
        assert choice.isChecked() and not other.isChecked()
        assert bubble.isVisible() and halo.current == halo.history[-1]
        assert len(halo.history) == 1 and halo.history[-1].feedback == feedback


def test_only_explicit_source_opens_a_link(halo, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    body = 'https://example.com/uno <a href="https://example.com/dos">texto</a>'
    halo._deliver(Card("concepts", "Consulta", body))
    assert bubble.source not in visible_tools(bubble)
    assert bubble.content.textFormat() == Qt.TextFormat.PlainText
    assert body in bubble.content.text() and not bubble.content.openExternalLinks()
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
    assert not opened
    url = "https://example.com/fuente"
    halo._deliver(Card("concepts", "Consulta", body, url=url))
    tools = visible_tools(bubble)
    assert bubble.source in tools
    qtbot.mouseClick(tools[bubble.source], Qt.MouseButton.LeftButton)
    assert opened == [url]
