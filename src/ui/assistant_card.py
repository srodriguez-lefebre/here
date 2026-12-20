"""The non-activating response that opens to the right of the live Halo."""

from __future__ import annotations

from math import ceil
from urllib.parse import urlsplit

from here.intelligence.assistant_types import Card
from here.ui.identity import icon
from here.ui.theme import desktop_theme, stylesheet
from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QHelpEvent,
    QMouseEvent,
    QPainter,
    QTextLayout,
    QTextLine,
    QTextOption,
)
from PySide6.QtWidgets import QFrame, QLabel, QMenu, QScrollArea, QToolButton, QToolTip, QWidget

_MARGIN = 16
_GAP = 5
_MAX_WIDTH = 312
_TEXT_LEFT = 34
_BUTTON = 24
_PADDING = 7


def label(text: str, role: str = "") -> QLabel:
    widget = QLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setText(text)
    widget.setWordWrap(True)
    widget.setProperty("role", role)
    return widget


def _link_format(text: str, start: int, end: int) -> QTextLayout.FormatRange:
    # QTextLayout counts UTF-16 code units, even for a non-BMP character before a link.
    span = QTextLayout.FormatRange()
    span.start = len(text[:start].encode("utf-16-le")) // 2
    span.length = len(text[start:end].encode("utf-16-le")) // 2
    span.format.setForeground(QColor("#c5b5ff"))
    span.format.setFontUnderline(True)
    return span


class _Message(QLabel):
    """Use the same wrapped lines for measurement and paint, even for unbroken text."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        font = QFont("Segoe UI")
        font.setPixelSize(14)
        self.setFont(font)
        self.lines = QTextLayout()
        self.source_hint = ""

    def clear(self) -> None:
        self.lines = QTextLayout()
        self.source_hint = ""
        super().clear()

    def display(self, card: Card, width: int, source_hint: str) -> None:
        text = card.body
        self.source_hint = source_hint
        spans: tuple[tuple[int, int], ...] = ()
        emphasis = QTextLayout.FormatRange()
        emphasis.format.setFontWeight(QFont.Weight.DemiBold)
        if source_hint and card.url:
            spans = tuple((a, b) for a, b in card.source_spans if 0 <= a < b <= len(text))
            if not spans:
                # A standalone citation supplies no words to underline in the answer.
                start = len(text) + 1
                text += " Saber más"
                spans = ((start, len(text)),)
        elif card.category in ("tasks", "decisions"):
            text = f"{card.title}\n{text}"
            emphasis.length = len(card.title)
        elif card.category == "calculation":
            emphasis.start = max(text.rfind("≈"), text.rfind("=")) + 1
            emphasis.length = len(text) - emphasis.start
        elif card.category == "prices":
            product, _, _ = card.title.rpartition(" · ")
            before, arrow, after = text.partition("  →  Ahora ")
            if product and arrow and before.startswith("Antes "):
                previous = before.removeprefix("Antes ")
                text = f"{product} · {previous} → {after}"
                if source_hint and card.meeting_id:
                    start = len(product) + 3
                    spans = ((start, start + len(previous)),)
        if source_hint and not card.url and not spans and card.quote:
            start = text.rfind(card.quote)
            if start >= 0:
                spans = ((start, start + len(card.quote)),)
        self.setText(text)
        self.lines = QTextLayout(text.replace("\n", "\u2028"), self.font())
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.lines.setTextOption(option)
        links = [_link_format(text, a, b) for a, b in spans]
        self.lines.setFormats([emphasis, *links])
        self.lines.beginLayout()
        height = 0
        longest = 0.0
        while (line := self.lines.createLine()).isValid():
            line.setLineWidth(width)
            line.setPosition(QPointF(0, height))
            height += ceil(line.height())
            longest = max(longest, line.naturalTextWidth())
        self.lines.endLayout()
        self.setFixedSize(min(width, ceil(longest) + 1), max(20, height))
        self.update()

    def link_at(self, point: QPointF) -> int | None:
        if not self.source_hint or not self.rect().contains(point.toPoint()):
            return None
        for i in range(self.lines.lineCount()):
            line = self.lines.lineAt(i)
            if line.naturalTextRect().contains(point):
                pos = line.xToCursor(point.x(), QTextLine.CursorPosition.CursorOnCharacter)
                for span in self.lines.formats():
                    if span.format.fontUnderline() and span.start <= pos < span.start + span.length:
                        return span.start
                break
        return None

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QHelpEvent) and event.type() == QEvent.Type.ToolTip:
            if self.link_at(QPointF(event.pos())) is not None:
                QToolTip.showText(event.globalPos(), self.source_hint, self)
                return True
        return super().event(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        with QPainter(self) as painter:
            painter.setPen(Qt.GlobalColor.white)
            self.lines.draw(painter, QPointF(0, 0))


class Bubble(QWidget):
    action = Signal(str)

    def __init__(self, overlay: QWidget):
        super().__init__(
            overlay,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.overlay = overlay
        self._pressed = Qt.MouseButton.NoButton
        self._pressed_link: int | None = None
        self._pressed_tool: QObject | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Respuesta de Halo")
        self.panel = QFrame(self)
        self.panel.setObjectName("capsule")
        self.panel.setStyleSheet("""
            QFrame#capsule {
                background: #1c192f; border: 1px solid #48445e; border-radius: 17px;
            }
            QToolButton { background: transparent; border: none; border-radius: 8px; }
            QToolButton:hover { background: #3b3652; }
            QToolButton:checked { background: #6146bf; }
            QScrollArea, QScrollArea QWidget { background: transparent; border: none; }
            QScrollBar:vertical { width: 8px; background: transparent; }
            QScrollBar::handle:vertical {
                background: #89849e; min-height: 20px; border-radius: 4px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)
        self.mark = QLabel(self.panel)
        self.mark.setPixmap(icon("wave", "#bcaaff").pixmap(16))
        self.mark.setGeometry(11, 9, 16, 16)
        self.area = QScrollArea(self.panel)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = _Message()
        self.area.setWidget(self.content)

        self.menu = QMenu(self)
        self.pin = self._action("Fijar", "pin", checkable=True)
        self.pin.toggled.connect(self.toggle)
        self.source = self._action("Fuente", "source")
        self.menu.addSeparator()
        self.yes = self._action("Útil", "yes", checkable=True)
        self.no = self._action("No útil", "no", checkable=True)
        self.menu.addSeparator()
        self._action("No repetir", "skip")
        self._action("Silenciar", "mute").setToolTip("Hasta la próxima grabación")
        self._action("Cerrar", "close")
        self.up = self._tool(self.yes, "thumb-up", "#ccc8df")
        self.down = self._tool(self.no, "thumb-down", "#ccc8df")

        # Reveal a fixed text layout from the left, without moving or scaling Halo.
        self.slide = QPropertyAnimation(self.panel, b"size", self)
        self.slide.setDuration(230)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.slide.finished.connect(self._slide_finished)
        self.expiry = QTimer(self)
        self.expiry.setSingleShot(True)
        self.expiry.timeout.connect(self.expire)
        self.duration = 0
        self.follow = QTimer(self)
        self.follow.setSingleShot(True)
        self.follow.timeout.connect(self.reposition)

    def _action(self, title: str, key: str, *, checkable: bool = False) -> QAction:
        action = self.menu.addAction(title)
        action.setCheckable(checkable)
        action.triggered.connect(lambda: self.action.emit(key))
        return action

    def _tool(self, action: QAction, glyph: str, color: str) -> QToolButton:
        action.setIcon(icon(glyph, color))
        action.setIconVisibleInMenu(False)
        tool = QToolButton(self.panel)
        tool.setDefaultAction(action)
        tool.setIconSize(QSize(16, 16))
        tool.setFixedSize(_BUTTON, _BUTTON)
        tool.setAccessibleName(action.text())
        tool.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tool.installEventFilter(self)
        return tool

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        # Qt can press a cancelled tool again on a mouse move with the button held.
        if isinstance(event, QMouseEvent):
            if event.type() == QEvent.Type.MouseButtonPress:
                self._pressed_tool = obj
            elif event.type() == QEvent.Type.MouseMove and event.buttons():
                return self._pressed_tool is not obj
            elif event.type() == QEvent.Type.MouseButtonRelease:
                held, self._pressed_tool = self._pressed_tool, None
                return held is not obj
        return super().eventFilter(obj, event)

    def toggle(self, pinned: bool) -> None:
        self.pin.setText("Soltar" if pinned else "Fijar")
        if pinned:
            self.expiry.stop()
        else:
            self.expiry.start(self.duration)

    def expire(self) -> None:
        if self.pin.isChecked():
            return
        if self.underMouse() or self.menu.isVisible():
            self.expiry.start(1500)
            return
        self.slide.setDirection(QAbstractAnimation.Direction.Backward)
        self.slide.start()

    def _slide_finished(self) -> None:
        if self.slide.direction() == QAbstractAnimation.Direction.Backward:
            self.action.emit("close")

    def dismiss(self) -> None:
        self.slide.stop()
        self.follow.stop()
        self._cancel_press()
        self.menu.close()
        self.pin.setChecked(False)
        self.expiry.stop()
        self.hide()
        self.content.clear()
        self.source.setToolTip("Fuente")

    def _cancel_press(self) -> None:
        # A new urgent response can reuse these controls before the user releases.
        self._pressed = Qt.MouseButton.NoButton
        self._pressed_link = None
        self._pressed_tool = None
        for tool in (self.up, self.down):
            tool.setDown(False)

    def _link_at(self, event: QMouseEvent) -> int | None:
        viewport = self.area.viewport()
        if not viewport.rect().contains(viewport.mapFrom(self, event.position()).toPoint()):
            return None
        pos = self.content.mapFrom(self, event.position())
        return self.content.link_at(pos)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._pressed = event.button()
        self._pressed_link = self._link_at(event)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pressed, self._pressed = self._pressed, Qt.MouseButton.NoButton
        link, self._pressed_link = self._pressed_link, None
        if pressed != event.button() or not self.rect().contains(event.position().toPoint()):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if link != self._link_at(event):
                return
            if link is not None:
                self.source.trigger()
            elif self.up.isHidden():
                self._show_ratings(True)
            else:
                self.action.emit("close")
        elif event.button() == Qt.MouseButton.RightButton:
            self.slide.stop()
            self.panel.resize(self.size())
            self.expiry.stop()
            if not self.pin.isChecked():
                self.expiry.start(self.duration)
            self.menu.popup(event.globalPosition().toPoint())
        else:
            super().mouseReleaseEvent(event)

    def _max_width(self) -> int:
        available = self.overlay.screen().availableGeometry().width()
        return min(_MAX_WIDTH, available - self.overlay.width() - _GAP - 2 * _MARGIN)

    def reserve_space(self) -> None:
        """Leave a lane for messages on the work area of the indicator's screen."""
        bounds = self.overlay.screen().availableGeometry()
        rect = self.overlay.frameGeometry()
        limit = bounds.right() - _MARGIN - _GAP - self._max_width()
        if rect.right() > limit:
            self.overlay.move(self.overlay.pos() - QPoint(rect.right() - limit, 0))

    def anchor(self) -> QPoint:
        bounds = self.overlay.screen().availableGeometry()
        rect = self.overlay.frameGeometry()
        x = rect.right() + 1 + _GAP
        y = rect.center().y() - (self.height() - 1) // 2
        return QPoint(
            max(bounds.left(), min(x, bounds.right() - self.width() + 1)),
            max(bounds.top(), min(y, bounds.bottom() - self.height() + 1)),
        )

    def reposition(self) -> None:
        # Run after Qt finishes moving the parent, not inside its move event.
        self.reserve_space()
        if self.isVisible():
            self.move(self.anchor())

    def _layout_card(self, card: Card) -> None:
        tools = [self.up, self.down]
        # Local matches also have an origin (the utterance). Keep that in the menu.
        linked = self.source.isVisible() and bool(card.url or card.meeting_id)
        hint = self.source.toolTip() if linked else ""
        overhead = _TEXT_LEFT + 14 + len(tools) * _BUTTON
        width = max(1, self._max_width() - overhead)
        height_limit = self.overlay.screen().availableGeometry().height() // 2
        self.content.display(card, width, hint)
        bar = self.area.verticalScrollBar()
        scroll = self.content.height() > height_limit
        extra = bar.sizeHint().width() if scroll else 0
        if scroll:
            self.content.display(card, max(1, width - extra), hint)
        height = min(self.content.height(), height_limit)
        self.area.setGeometry(_TEXT_LEFT, _PADDING, self.content.width() + extra, height)
        bar.setValue(0)
        x = self.area.geometry().right() + 7
        for tool in tools:
            tool.move(x, 5)
            x += _BUTTON

    def _show_ratings(self, expanded: bool) -> None:
        # Keep the text, scrollbar and citation stationary. Only grow the right edge.
        self.slide.stop()
        self.up.setVisible(expanded)
        self.down.setVisible(expanded)
        hint = "cerrar" if expanded else "valorar"
        self.setToolTip(f"Clic para {hint} · Clic derecho para más acciones")
        right = self.down.x() + _BUTTON if expanded else self.up.x()
        self.setFixedSize(right + 8, self.area.height() + 2 * _PADDING)
        self.slide.setEndValue(self.size())
        self.panel.resize(self.size())
        if not self.pin.isChecked():
            self.expiry.start(self.duration)

    def set_vote(self, feedback: int) -> None:
        self._cancel_press()
        self.yes.setChecked(feedback == 1)
        self.no.setChecked(feedback == -1)
        self._show_ratings(False)

    def present(self, card: Card) -> None:
        self.menu.close()
        self.menu.setStyleSheet(stylesheet(desktop_theme()))
        if card.url:
            from here.intelligence.assistant_remote import valid_url

            self.source.setVisible(valid_url(card.url))
            if self.source.isVisible():
                self.source.setToolTip(f"Abrir {urlsplit(card.url).hostname}")
        else:
            self.source.setVisible(bool(card.quote or card.origin))
            self.source.setToolTip("Ver fuente")
        self._layout_card(card)
        words = len(card.body.split())
        self.duration = min(
            120000, max(5000, 2000 + 400 * words, 1000 * self.content.lines.lineCount())
        )
        self.set_vote(card.feedback)
        self.reserve_space()
        self.move(self.anchor())
        self.slide.setDirection(QAbstractAnimation.Direction.Forward)
        self.slide.setStartValue(QSize(34, self.height()))
        if not self.isVisible():
            self.panel.resize(34, self.height())
            self.show()
            self.slide.start()
