"""Local, synthetic interactions with the floating Halo response."""

from dataclasses import replace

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
    assert bubble.expiry.isActive() and bubble.expiry.interval() == 6000

    destination = bounds.bottomRight() - QPoint(95, 95)
    bubble.overlay.move(destination)
    qtbot.waitUntil(lambda: bubble.pos() == bubble.anchor())
    assert bubble.overlay.pos() == destination
    assert bounds.contains(bubble.frameGeometry())
    assert 0 < destination.x() - bubble.frameGeometry().right() <= 20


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


@pytest.mark.parametrize("on_right", [False, True], ids=["left-half", "right-half"])
def test_close_at_outer_edge_advances_pinned_queue_in_one_click(halo, qtbot, on_right):
    bubble = halo.bubble
    if on_right:
        bubble.overlay.move(
            bubble.overlay.screen().availableGeometry().bottomRight() - QPoint(95, 95)
        )
    first = Card("calculation", "Cálculo", "3 × 5 = 15")
    second = Card("tasks", "Pendientes", "Precio\nFecha de entrega\nFirma")
    halo._deliver(first)
    bubble.pin.trigger()
    halo._deliver(second)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    close = bubble.close_button
    assert isinstance(close, QToolButton)
    assert close.defaultAction() in bubble.menu.actions()
    assert close.defaultAction().text() == "Cerrar" and "Cerrar" in close.accessibleName()
    assert not close.icon().isNull() and 0 < close.iconSize().width() <= 18

    def check_edge(*controls):
        assert close.isVisible() and close.isEnabled()
        rect = close.geometry()
        assert bubble.panel.rect().contains(rect)
        for other in (bubble.area, *controls):
            if on_right:
                assert rect.right() < other.geometry().left()
            else:
                assert rect.left() > other.geometry().right()

    check_edge()
    assert bubble.pin.isChecked() and halo.current == first
    qtbot.mouseClick(close, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: halo.current == second and bubble.panel.size() == bubble.size())
    assert not bubble.pin.isChecked() and not bubble.up.isVisible()
    check_edge()
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert bubble.up.isVisible() and bubble.down.isVisible()
    check_edge(bubble.up, bubble.down)
    qtbot.mouseClick(close, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not bubble.isVisible())
    assert not halo.current and not bubble.content.text()
    assert halo.history == [first, second]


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
    assert bubble.expiry.isActive() and bubble.expiry.interval() == bubble.duration > 6000


@pytest.mark.parametrize(
    "body",
    [
        "Revisá la propuesta. Confirmá el precio. Acordá la entrega. Enviá el contrato.",
        "Precio\nEntrega\nFirma\nEnvío",
    ],
    ids=["sentences", "lines"],
)
def test_reading_preset_scales_automatically_with_content(halo, body):
    def duration(preset, message):
        halo.end()
        halo.prefs = replace(halo.prefs, reading_time=preset)
        halo.begin()
        halo._deliver(Card("questions", "Respuesta", message))
        assert halo.bubble.expiry.isActive()
        return halo.bubble.expiry.interval()

    factors = []
    for preset, normal in (("short", 4000), ("medium", 6000), ("long", 10000)):
        assert duration(preset, "Todo listo") == normal
        longer = duration(preset, body)
        assert normal < longer < 120000
        factors.append(longer / normal)
    assert factors[0] == pytest.approx(factors[1], abs=0.0002)
    assert factors[2] == pytest.approx(factors[1], abs=0.0002)


def test_reading_duration_caps_at_two_minutes_and_resets_on_next_reply(halo):
    halo._deliver(
        Card("tasks", "Pendientes", "\n".join(f"• Revisar propuesta {i}" for i in range(400)))
    )
    assert halo.bubble.expiry.interval() == 120000
    halo._deliver(Card("questions", "Respuesta", "Todo listo", urgent=True))
    assert halo.bubble.expiry.interval() == 6000


def test_rewrap_for_narrower_screen_increases_reading_time(halo, monkeypatch):
    bubble = halo.bubble
    halo._deliver(Card("tasks", "Pendientes", "• Revisar la propuesta de la próxima reunión"))
    initial = bubble.duration
    lines = bubble.content.lines.lineCount()
    monkeypatch.setattr(bubble, "_layout_limits", lambda: (168, 400))
    bubble.reposition()
    assert bubble.content.lines.lineCount() > lines
    assert bubble.expiry.interval() > initial


@pytest.mark.parametrize("on_right", [False, True], ids=["left-half", "right-half"])
def test_capsule_unfolds_toward_center_and_resizes_without_moving_ring(halo, qtbot, on_right):
    halo.end()
    bubble = halo.bubble
    overlay = bubble.overlay
    bounds = overlay.screen().availableGeometry()
    # Both sides fit a short reply. Screen half, not collision, decides the side.
    offset = bounds.width() // 10
    center = bounds.center() + QPoint(offset if on_right else -offset, 0)
    overlay.move(center - overlay.rect().center())
    ring = overlay.frameGeometry()
    halo.begin()
    assert overlay.frameGeometry() == ring and not bubble.isVisible()

    def gap():
        assert overlay.frameGeometry() == ring
        rect = bubble.frameGeometry()
        assert bounds.contains(rect)
        return ring.left() - rect.right() if on_right else rect.left() - ring.right()

    halo._deliver(Card("tasks", "Pendientes", "Precio", group="tasks"))
    spacing = gap()
    assert 0 < spacing <= 20
    bubble.slide.setCurrentTime(bubble.slide.duration() // 3)
    assert 0 < bubble.panel.width() < bubble.width()
    if on_right:
        assert bubble.panel.geometry().right() == bubble.rect().right()
    else:
        assert bubble.panel.x() == 0
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    assert gap() == spacing
    compact = bubble.width()
    text_origin = bubble.content.mapToGlobal(QPoint())
    qtbot.mouseClick(bubble.content, Qt.MouseButton.LeftButton)
    assert bubble.width() > compact and gap() == spacing
    assert bubble.content.mapToGlobal(QPoint()) == text_origin
    assert bubble.panel.rect().contains(bubble.up.geometry())
    assert bubble.panel.rect().contains(bubble.down.geometry())
    qtbot.mouseClick(bubble.up, Qt.MouseButton.LeftButton)
    assert bubble.width() == compact and gap() == spacing
    assert bubble.content.mapToGlobal(QPoint()) == text_origin
    halo._deliver(Card("tasks", "Pendientes", "Precio\nFecha de entrega del pedido", group="tasks"))
    assert bubble.width() > compact and gap() == spacing


def test_halo_stays_live_while_capsule_unfolds_and_retracts(qtbot, tmp_path):
    host = QWidget()
    qtbot.addWidget(host)
    preferences = VisualPreferences(
        QSettings(str(tmp_path / "synthetic.ini"), QSettings.Format.IniFormat)
    )
    adapter = ApplicationUiAdapter(FakeApplicationController(), tmp_path)
    overlay = LiveLogoOverlay(adapter, preferences)
    qtbot.addWidget(overlay)
    assistant = HaloAssistant(host, overlay, tmp_path)
    assistant.set_project("sample")
    assistant.prefs = Preferences(enabled=True)
    bubble = assistant.bubble
    try:
        overlay.set_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
        stationary = overlay.geometry()
        assistant.begin()
        assert overlay.geometry() == stationary
        assistant._deliver(Card("calculation", "Cálculo", "3 × 5 = 15", origin="3 por 5"))
        assert bubble.source not in visible_tools(bubble)
        assert bubble.slide.state() == QAbstractAnimation.State.Running
        start = bubble.panel.width()
        edge = bubble.pos()
        bubble.slide.setCurrentTime(bubble.slide.duration() // 3)
        assert start < bubble.panel.width() < bubble.width()
        assert bubble.frameGeometry().right() < stationary.left()
        assert bubble.panel.geometry().right() == bubble.rect().right() and bubble.pos() == edge
        quiet = overlay.grab().toImage()
        overlay.set_audio_level(0.85)
        overlay.animation_timer.timeout.emit()
        assert overlay.grab().toImage() != quiet
        qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
        assert bubble.pos() == edge and overlay.geometry() == stationary

        # Drag the real ring across the monitor. The attached reply changes side.
        grab = overlay.rect().center()
        target = overlay.screen().availableGeometry().left() + 24
        delta = QPoint(target - stationary.left(), 0)
        qtbot.mousePress(overlay, Qt.MouseButton.LeftButton, pos=grab)
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(grab + delta),
            QPointF(overlay.mapToGlobal(grab) + delta),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(overlay, move)
        qtbot.mouseRelease(overlay, Qt.MouseButton.LeftButton, pos=grab)
        dragged = stationary.translated(delta)
        qtbot.waitUntil(lambda: 0 < bubble.frameGeometry().left() - dragged.right() <= 20)
        assert overlay.geometry() == dragged
        assert bubble.isVisible() and bubble.panel.size() == bubble.size()
        bubble.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        bubble.expiry.start(10)
        qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1500)
        assert overlay.geometry() == dragged and overlay.isVisible()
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


def _utf16_index(content, word):
    text = content.text()
    return len(text[: text.index(word)].encode("utf-16-le")) // 2


def word_point(content, word):
    """Hit a real glyph on its wrapped line, using Qt's UTF-16 cursor positions."""
    start = _utf16_index(content, word)
    line = content.lines.lineForTextPosition(start)
    x, _ = line.cursorToX(start)
    right, _ = line.cursorToX(start + 1)
    return QPoint(round((x + right) / 2), round(line.y() + line.height() / 2))


def underlined(content, word):
    start = _utf16_index(content, word)
    return any(
        span.start <= start < span.start + span.length and span.format.fontUnderline()
        for span in content.lines.formats()
    )


@pytest.mark.parametrize("on_right", [False, True])
def test_price_keeps_product_and_links_prior_amount_without_changing_history(halo, qtbot, on_right):
    bubble = halo.bubble
    if on_right:
        bubble.overlay.move(
            bubble.overlay.screen().availableGeometry().bottomRight() - QPoint(95, 95)
        )
    card = Card(
        "prices",
        "Monitor · ¿Cambió el precio?",
        "Antes 100 USD  →  Ahora 150 USD",
        quote="El monitor cuesta 100 USD.",
        meeting_id="meeting",
    )
    halo._deliver(card)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    content = bubble.content
    assert content.text() == "Monitor · 100 USD → 150 USD"
    assert bubble.source not in visible_tools(bubble)
    assert underlined(content, "100") and not underlined(content, "150")
    with qtbot.waitSignal(halo.evidenceRequested, timeout=1000) as signal:
        qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "100"))
    assert signal.args == [card.meeting_id, card.quote]
    assert not visible_tools(bubble)
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "150"))
    assert bubble.up.isVisible() and bubble.down.isVisible()
    assert halo.history == [card]


def visible_tools(bubble):
    return {
        b.defaultAction(): b
        for b in bubble.findChildren(QToolButton)
        if b.isVisible() and b is not bubble.close_button
    }


def test_thumb_icons_expand_on_demand_and_fold_after_each_vote(halo, qtbot):
    bubble = halo.bubble
    card = Card("calculation", "Cálculo", "3 × 5 = 15")
    halo._deliver(card)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    compact = bubble.frameGeometry()
    ring = bubble.overlay.frameGeometry()
    assert not visible_tools(bubble)
    assert bubble.close_button.x() - bubble.area.geometry().right() < bubble.up.width()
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


def test_free_text_urls_and_html_are_inert(halo, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    body = 'https://example.com/uno <a href="https://example.com/dos">texto</a>'
    halo._deliver(Card("concepts", "Consulta", body))
    assert bubble.source not in visible_tools(bubble)
    assert bubble.content.textFormat() == Qt.TextFormat.PlainText
    assert body in bubble.content.text() and not bubble.content.openExternalLinks()
    content = bubble.content
    assert not underlined(content, "https") and not underlined(content, "texto")
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "https"))
    assert bubble.up.isVisible() and not opened
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "texto"))
    qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
    assert not opened


def test_only_underlined_words_in_a_wrapped_reply_open_the_web_source(halo, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    prefix = "🌦️ Consultá el pronóstico de la semana en el "
    label = "Servicio Meteorológico Nacional"
    body = prefix + label + " de tu zona."
    spans = ((len(prefix), len(prefix) + len(label)),)
    url = "https://example.com/fuente"
    halo._deliver(Card("weather", "Tiempo", body, url=url, source_spans=spans))
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    content = bubble.content
    assert content.textFormat() == Qt.TextFormat.PlainText and content.text() == body
    assert content.lines.lineCount() > 1
    assert not visible_tools(bubble)
    assert underlined(content, "Servicio") and underlined(content, "Nacional")
    assert not underlined(content, "Consultá") and not underlined(content, "zona")
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "Nacional"))
    assert opened == [url]
    assert bubble.isVisible() and not visible_tools(bubble)
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "Consultá"))
    assert set(visible_tools(bubble)) == {bubble.yes, bubble.no}
    assert opened == [url]
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "Servicio"))
    assert bubble.isVisible() and opened == [url, url]


def test_invalid_citation_url_never_activates_a_span(halo, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    card = Card("concepts", "Consulta", "Ver datos", url="https://[", source_spans=((4, 9),))
    halo._deliver(card)
    assert bubble.source not in visible_tools(bubble)
    assert not bubble.source.isVisible()
    assert not underlined(bubble.content, "datos")
    qtbot.mouseClick(
        bubble.content, Qt.MouseButton.LeftButton, pos=word_point(bubble.content, "datos")
    )
    assert not opened and bubble.up.isVisible()


def test_source_without_an_annotated_word_has_a_plain_inline_fallback(halo, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    url = "https://example.com/pronostico"
    card = Card("weather", "Clima", "Soleado.", url=url)
    halo._deliver(card)
    content = halo.bubble.content
    assert not visible_tools(halo.bubble)
    assert not underlined(content, "Soleado") and underlined(content, "Saber más")
    qtbot.mouseClick(content, Qt.MouseButton.LeftButton, pos=word_point(content, "más"))
    assert opened == [url] and halo.current == card and not visible_tools(halo.bubble)


@pytest.mark.parametrize("target", ["link", "up", "content", "close_button"])
@pytest.mark.parametrize("move", [False, True], ids=["still", "move"])
def test_press_on_replaced_card_cannot_act_on_new_response(halo, qtbot, monkeypatch, target, move):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    bubble = halo.bubble
    first = Card(
        "concepts", "Consulta", "Precio 10", url="https://example.com/a", source_spans=((0, 6),)
    )
    second = Card(
        "concepts",
        "Consulta",
        "Precio 20",
        url="https://example.com/b",
        source_spans=((0, 6),),
        urgent=True,
    )
    halo._deliver(first)
    qtbot.waitUntil(lambda: bubble.panel.size() == bubble.size())
    if target == "up":
        qtbot.mouseClick(
            bubble.content, Qt.MouseButton.LeftButton, pos=word_point(bubble.content, "10")
        )
    control = bubble.content if target in ("content", "link") else getattr(bubble, target)
    pos = (
        control.rect().center()
        if isinstance(control, QToolButton)
        else word_point(control, "Precio" if target == "link" else "10")
    )
    assert control.isVisible()
    qtbot.mousePress(control, Qt.MouseButton.LeftButton, pos=pos)
    halo._deliver(second)
    assert halo.current == second
    if move:
        point = pos + QPoint(1, 0)
        event = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(point),
            QPointF(control.mapToGlobal(point)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(control, event)
    qtbot.mouseRelease(control, Qt.MouseButton.LeftButton, pos=pos)
    assert not opened
    assert halo.history == [first, second]
    assert bubble.isVisible() and halo.current == second
    assert not bubble.up.isChecked() and not bubble.down.isChecked()
    assert not bubble.up.isVisible() and not bubble.down.isVisible()

    if target == "up":
        qtbot.mouseClick(
            bubble.content, Qt.MouseButton.LeftButton, pos=word_point(bubble.content, "20")
        )
        assert control.isVisible()
    qtbot.mouseClick(control, Qt.MouseButton.LeftButton, pos=pos)
    if target == "link":
        assert opened == [second.url]
    elif target == "up":
        assert halo.history[-1].feedback == 1 and bubble.up.isChecked()
    elif target == "close_button":
        qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
        assert halo.current is None
    else:
        assert bubble.up.isVisible() and bubble.down.isVisible()
        qtbot.mouseClick(control, Qt.MouseButton.LeftButton, pos=pos)
        qtbot.waitUntil(lambda: not bubble.isVisible(), timeout=1000)
        assert halo.current is None
