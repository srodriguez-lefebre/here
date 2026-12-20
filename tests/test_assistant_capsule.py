"""Local, synthetic interactions with the floating Halo response."""

import pytest
from here.application import ApplicationSnapshot, ApplicationState
from here.intelligence.assistant_types import Card, Preferences
from here.ui.assistant_halo import HaloAssistant
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.overlay import LiveLogoOverlay
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QAbstractAnimation, QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QDesktopServices, QFontDatabase, QMouseEvent
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton, QWidget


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


def test_second_tap_advances_queue_and_clears_final_text(halo, qtbot):
    bubble = halo.bubble
    first = Card("calculation", "Cálculo", "3 × 5 = 15")
    second = Card("weather", "Pronóstico", "Refresca a las 20 h")
    halo._deliver(first)
    halo._deliver(second)
    assert halo.current == first
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert halo.current == first and bubble.up.isVisible() and bubble.down.isVisible()
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: halo.current == second, timeout=1000)
    assert bubble.isVisible() and second.body in bubble.content.text()
    assert not bubble.up.isVisible() and not bubble.down.isVisible()
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert halo.current == second and bubble.up.isVisible() and bubble.down.isVisible()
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


def test_halo_stays_live_while_capsule_unfolds_and_retracts(qtbot, tmp_path):
    host = QWidget()
    qtbot.addWidget(host)
    preferences = VisualPreferences(QSettings(str(tmp_path / "synthetic.ini"), QSettings.IniFormat))
    adapter = ApplicationUiAdapter(FakeApplicationController(), tmp_path)
    overlay = LiveLogoOverlay(adapter, preferences)
    qtbot.addWidget(overlay)
    assistant = HaloAssistant(host, overlay, tmp_path)
    assistant.set_project("sample")
    assistant.prefs = Preferences(enabled=True)
    bubble = assistant.bubble
    try:
        overlay.set_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
        assistant.begin()
        stationary = overlay.geometry()
        assistant._deliver(Card("calculation", "Cálculo", "3 × 5 = 15", origin="3 por 5"))
        assert not bubble.link.isVisible()
        assert bubble.slide.state() == QAbstractAnimation.State.Running
        start = bubble.panel.width()
        edge = bubble.pos()
        bubble.slide.setCurrentTime(bubble.slide.duration() // 3)
        assert start < bubble.panel.width() < bubble.width()
        assert bubble.panel.x() == 0 and bubble.pos() == edge
        quiet = overlay.grab().toImage()
        overlay.set_audio_level(0.85)
        overlay.animation_timer.timeout.emit()
        assert overlay.grab().toImage() != quiet
        qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
        assert bubble.pos() == edge and overlay.geometry() == stationary
        bubble.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        bubble.expiry.start(10)
        qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1500)
        assert overlay.geometry() == stationary and overlay.isVisible()
        assert assistant.current is None and not bubble.content.text()
    finally:
        assistant.shutdown()
        overlay.set_snapshot(ApplicationSnapshot())


def test_long_answer_scrolls_and_next_short_one_shrinks(halo, qtbot):
    bubble = halo.bubble
    halo._deliver(Card("tasks", "Pendientes", "• " + "x" * 1800, group="tasks"))
    bar = bubble.area.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.maximum() > 0)
    assert bubble.area.horizontalScrollBar().maximum() == 0
    assert bubble.overlay.screen().availableGeometry().contains(bubble.frameGeometry())
    bar.setValue(bar.maximum())
    halo._deliver(Card("tasks", "Pendientes", "• Envío", group="tasks"))
    qtbot.waitUntil(lambda: bar.maximum() == 0)
    assert bar.value() == 0 and bubble.area.height() == bubble.content.height()
    assert bubble.width() < 240


def test_price_keeps_product_and_both_amounts_without_changing_history(halo):
    card = Card(
        "prices",
        "Monitor · ¿Cambió el precio?",
        "Antes 100 USD  →  Ahora 150 USD",
        quote="El monitor cuesta 100 USD.",
        meeting_id="meeting",
    )
    halo._deliver(card)
    assert halo.bubble.content.text() == "Monitor · 100 USD → 150 USD"
    assert halo.bubble.link.isVisible()
    assert halo.history == [card]


def visible_tools(bubble):
    return {b.defaultAction(): b for b in bubble.findChildren(QToolButton) if b.isVisible()}


def test_thumb_icons_expand_on_demand_and_fold_after_each_vote(halo, qtbot):
    bubble = halo.bubble
    card = Card("calculation", "Cálculo", "3 × 5 = 15")
    halo._deliver(card)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    compact = bubble.frameGeometry()
    ring = bubble.overlay.frameGeometry()
    assert not visible_tools(bubble)
    assert compact.width() - bubble.area.geometry().right() < bubble.up.width()
    for action, opposite, feedback in ((bubble.yes, bubble.no, 1), (bubble.no, bubble.yes, -1)):
        previous = halo.current
        qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
        assert halo.current == previous and halo.history == [previous]
        tools = visible_tools(bubble)
        assert bubble.yes in tools and bubble.no in tools
        choice, other = tools[action], tools[opposite]
        assert not choice.isChecked() and other.isChecked() == (previous.feedback != 0)
        assert not choice.icon().isNull() and not other.icon().isNull()
        assert bubble.width() >= compact.width() + choice.width() + other.width()
        assert bubble.frameGeometry().left() == compact.left()
        assert bubble.overlay.frameGeometry() == ring
        qtbot.mouseClick(choice, Qt.MouseButton.LeftButton)
        assert choice.isChecked() and not other.isChecked()
        assert bubble.isVisible() and halo.current == halo.history[-1]
        assert len(halo.history) == 1 and halo.history[-1].feedback == feedback
        assert not visible_tools(bubble) and bubble.frameGeometry() == compact


def test_expanding_and_voting_preserve_pinned_list_scroll(halo, qtbot):
    bubble = halo.bubble
    tasks = "\n".join(f"• Tarea {i}" for i in range(40))
    halo._deliver(Card("tasks", "Pendientes", tasks, group="tasks"))
    bubble.pin.trigger()
    bar = bubble.area.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.maximum() > 0 and bubble.panel.size() == bubble.size())
    position = bar.maximum() // 2
    bar.setValue(position)
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert bubble.up.isVisible() and bubble.down.isVisible()
    assert bar.value() == position
    assert bubble.pin.isChecked() and not bubble.expiry.isActive()
    qtbot.mouseClick(bubble.up, Qt.MouseButton.LeftButton)
    assert not bubble.up.isVisible() and not bubble.down.isVisible()
    assert bar.value() == position
    assert bubble.pin.isChecked() and not bubble.expiry.isActive()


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
    assert bubble.up.isVisible() and not opened
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
    assert not opened
    url = "https://example.com/fuente"
    halo._deliver(Card("concepts", "Consulta", body, url=url))
    tools = visible_tools(bubble)
    assert set(tools) == {bubble.source}
    assert not tools[bubble.source].icon().isNull()
    qtbot.mouseClick(tools[bubble.source], Qt.MouseButton.LeftButton)
    assert opened == [url]
    assert bubble.isVisible()
    assert set(visible_tools(bubble)) == {bubble.source}
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert set(visible_tools(bubble)) == {bubble.source, bubble.yes, bubble.no}
    assert opened == [url]
    halo._action("close")
    halo._deliver(Card("concepts", "Consulta", body, url="https://["))
    assert bubble.source not in visible_tools(bubble)
    assert not bubble.source.isVisible()
    assert opened == [url]


@pytest.mark.parametrize("target", ["link", "up", "content"])
@pytest.mark.parametrize("move", [False, True], ids=["still", "move"])
def test_press_on_replaced_card_cannot_act_on_new_response(halo, qtbot, monkeypatch, target, move):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    first = Card("concepts", "Consulta", "Precio 10", url="https://example.com/a")
    second = Card("concepts", "Consulta", "Precio 20", url="https://example.com/b", urgent=True)
    halo._deliver(first)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    if target == "up":
        qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    control = getattr(bubble, target)
    assert control.isVisible()
    qtbot.mousePress(control, Qt.MouseButton.LeftButton)
    halo._deliver(second)
    assert halo.current == second
    if move:
        point = control.rect().center() + QPoint(1, 0)
        event = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(point),
            QPointF(control.mapToGlobal(point)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(control, event)
    qtbot.mouseRelease(control, Qt.MouseButton.LeftButton)
    assert not opened
    assert halo.history == [first, second]
    assert bubble.isVisible() and halo.current == second
    assert not bubble.up.isChecked() and not bubble.down.isChecked()
    assert not bubble.up.isVisible() and not bubble.down.isVisible()

    if target == "up":
        qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
        assert control.isVisible()
    qtbot.mouseClick(control, Qt.MouseButton.LeftButton)
    if target == "link":
        assert opened == [second.url]
    elif target == "up":
        assert halo.history[-1].feedback == 1 and bubble.up.isChecked()
    else:
        assert bubble.up.isVisible() and bubble.down.isVisible()
        qtbot.mouseClick(control, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
        assert halo.current is None
