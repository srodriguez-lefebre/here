"""Read-only Qt delegates for the meeting list and original transcript."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from here.ui.identity import icon
from here.ui.theme import desktop_theme
from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QTextLayout, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
)

ROW_ROLE = Qt.ItemDataRole.UserRole + 1
_COMPACT_WIDTH = 450
_Index = QModelIndex | QPersistentModelIndex


class MeetingList(QTableWidget):
    """Keep native selection outside the arrow area, including multi-selection."""

    def __init__(self) -> None:
        super().__init__(0, 1)
        self.reading = False
        self._activate = False
        self.cellClicked.connect(self._clicked)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and not self.selectionModel().isSelected(index):
                self.setCurrentCell(index.row(), 0)
                self.selectRow(index.row())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        pos = event.position().toPoint()
        row = self.visualRect(self.indexAt(pos))
        arrow = row.width() >= _COMPACT_WIDTH and pos.x() >= row.right() - 40
        self._activate = bool(
            (self.reading or arrow)
            and event.button() == Qt.MouseButton.LeftButton
            and not event.modifiers()
        )
        try:
            super().mouseReleaseEvent(event)
        finally:
            self._activate = False

    def _clicked(self, row: int, column: int) -> None:
        if self._activate:
            self.cellActivated.emit(row, column)


class PassageList(QListWidget):
    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        # A single click already requested the audio. Don't load it again on activation.
        event.accept()


@dataclass(frozen=True)
class MeetingRow:
    title: str
    when: str
    status: str
    media: str
    glyph: str
    snippet: str = ""


@dataclass(frozen=True)
class Passage:
    text: str
    speaker: str
    time: str


def _font(size: int, bold: bool = False) -> QFont:
    font = QFont("Segoe UI")
    font.setPixelSize(size)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


def _line(p: QPainter, rect: QRect, text: str, color: str, font: QFont) -> None:
    p.setFont(font)
    p.setPen(QColor(color))
    line = " ".join(text.splitlines())
    p.drawText(
        rect,
        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
        p.fontMetrics().elidedText(line, Qt.TextElideMode.ElideRight, rect.width()),
    )


class _RowDelegate(QStyledItemDelegate):
    def __init__(self, view: QAbstractItemView):
        super().__init__(view)
        self.theme = desktop_theme()

    def _background(self, p: QPainter, option: QStyleOptionViewItem) -> bool:
        p.setClipRect(option.rect)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            p.fillRect(option.rect, QColor(self.theme.soft if selected else self.theme.canvas))
        if selected:
            bar = option.rect.adjusted(0, 7, 0, -7)
            bar.setWidth(3)
            p.fillRect(bar, QColor(self.theme.accent))
        return selected


class MeetingDelegate(_RowDelegate):
    """Keep the native table's keyboard and multi-selection behavior."""

    def __init__(self, view: QTableWidget):
        super().__init__(view)
        self._icons = {key: icon(key, self.theme.accent) for key in ("wave", "document", "search")}

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: _Index) -> None:
        row = index.data(ROW_ROLE)
        if not isinstance(row, MeetingRow):
            return
        p, t = painter, self.theme
        p.save()
        selected = self._background(p, option)
        rect = option.rect
        x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
        compact = w < _COMPACT_WIDTH
        left = x + 16
        right = x + w - 14
        center = y + h // 2
        if not compact:
            tile = QRect(left, center - 19, 38, 38)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.surface if selected else t.soft))
            p.drawRoundedRect(tile, 11, 11)
            self._icons[row.glyph].paint(p, tile.adjusted(8, 8, -8, -8))
            left += 52
            p.setPen(QPen(QColor(t.secondary), 1.6))
            p.drawLine(right - 10, center - 5, right - 5, center)
            p.drawLine(right - 5, center, right - 10, center + 5)
            right -= 26
        when = row.when
        if row.status and not compact:
            right -= 124
            dot = {
                "Completada": "#19af86",
                "Fallida": "#ee5672",
                "Interrumpida": "#df9220",
                "Cancelada": t.secondary,
            }.get(row.status, t.accent)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(dot))
            p.drawEllipse(QPointF(right + 7, center), 4, 4)
            _line(p, QRect(right + 20, center - 12, 112, 24), row.status, t.ink, _font(13, True))
            right -= 10
        if row.media and w > 700:
            right -= 180
            _line(p, QRect(right, center - 12, 158, 24), row.media, t.secondary, _font(13))
        elif row.media and not compact:
            when += "   ·   " + row.media
        if compact and row.status and row.status != "Completada":
            when = row.status + "  ·  " + when
        width = max(0, right - left)
        top = center - (34 if row.snippet else 24)
        _line(
            p,
            QRect(left, top, width, 25),
            row.title,
            t.accent if selected else t.ink,
            _font(14 if compact else 16, True),
        )
        if row.snippet:
            _line(p, QRect(left, top + 25, width, 22), row.snippet, t.ink, _font(14))
            top += 22
        _line(p, QRect(left, top + 26, width, 20), when, t.secondary, _font(13))
        p.setPen(QColor(t.edge))
        p.drawLine(x + 16, y + h - 1, x + w - 16, y + h - 1)
        p.restore()


class PassageDelegate(_RowDelegate):
    """Measure and draw literal text with the same line breaks, even on resize."""

    def __init__(self, view: QListWidget):
        super().__init__(view)
        self._view = view
        self._body = _font(16)
        self._name = _font(14, True)
        self._clock = _font(13, True)

    def _layout(self, row: Passage, width: int) -> tuple[QTextLayout, int]:
        body = QTextLayout(row.text.replace("\r\n", "\n").replace("\n", "\u2028"), self._body)
        wrap = QTextOption()
        wrap.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        body.setTextOption(wrap)
        height = 37 if row.speaker or row.time else 9
        body.beginLayout()
        while True:
            line = body.createLine()
            if not line.isValid():
                break
            line.setLineWidth(max(1, width - 40))
            line.setPosition(QPointF(20, height))
            height += ceil(line.height() * 1.2)
        body.endLayout()
        return body, height + 9

    def sizeHint(self, option: QStyleOptionViewItem, index: _Index) -> QSize:  # noqa: N802
        width = self._view.viewport().width()
        row = index.data(ROW_ROLE)
        if not isinstance(row, Passage):
            return super().sizeHint(option, index)
        return QSize(width, self._layout(row, width)[1])

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: _Index) -> None:
        row = index.data(ROW_ROLE)
        if not isinstance(row, Passage):
            return
        p, t = painter, self.theme
        p.save()
        self._background(p, option)
        p.translate(option.rect.topLeft())
        width = option.rect.width()
        left = 20
        if row.time:
            p.setFont(self._clock)
            clock_width = p.fontMetrics().horizontalAdvance(row.time) + 16
            clock = QRect(left, 9, clock_width, 23)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.soft))
            p.drawRoundedRect(clock, 7, 7)
            _line(p, clock.adjusted(8, 0, 0, 0), row.time, t.accent, self._clock)
            left += clock_width + 10
        if row.speaker:
            _line(p, QRect(left, 9, width - left - 14, 23), row.speaker, t.ink, self._name)
        p.setPen(QColor(t.ink))
        body, _ = self._layout(row, width)
        body.draw(p, QPointF())
        p.restore()
