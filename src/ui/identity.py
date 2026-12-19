"""Raster icons drawn in logical coordinates, including the small Windows tray sizes."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap


def draw_mark(painter: QPainter, color: QColor, level: float = 0) -> None:
    """Draw the five rounded strokes shared by the wordmark and the live badge."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    for i, height in enumerate((6, 14, 21, 12, 5)):
        h = height + (6 if i in (1, 3) else 3) * level
        painter.drawRoundedRect(QRectF(1.4 + i * 4.5, 12 - h / 2, 3.2, h), 1.6, 1.6)


def _draw(p: QPainter, name: str, color: QColor) -> None:
    def line(a: float, b: float, c: float, d: float) -> None:
        p.drawLine(QPointF(a, b), QPointF(c, d))

    def circle(x: float, y: float, r: float) -> None:
        p.drawEllipse(QPointF(x, y), r, r)

    p.setPen(
        QPen(color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    )
    if name == "here":
        gradient = QLinearGradient(0, 0, 20, 24)
        gradient.setColorAt(0, QColor("#8b70ff"))
        gradient.setColorAt(1, QColor("#5037ed"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(gradient)
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 6.6, 6.6)
        p.translate(3.25, 3.25)
        p.scale(0.73, 0.73)
        draw_mark(p, QColor("white"))
    elif name == "wave":
        draw_mark(p, color)
    elif name in ("monitor", "both"):
        p.drawRoundedRect(QRectF(2, 4, 20, 13), 2, 2)
        line(8, 21, 16, 21)
        line(12, 17, 12, 21)
        if name == "both":
            p.translate(5.4, 5)
            p.scale(0.55, 0.46)
            draw_mark(p, color)
    elif name == "mic":
        p.drawRoundedRect(QRectF(8.5, 2, 7, 12), 3.5, 3.5)
        p.drawArc(QRectF(5, 3.6, 14, 14), 180 * 16, 180 * 16)
        line(12, 18, 12, 22)
        line(9, 22, 15, 22)
    elif name == "library":
        for x in (4, 9):
            line(x, 4, x, 20)
        line(14, 5, 20, 19)
    elif name == "folder":
        p.drawPolygon(
            [QPointF(x, y) for x, y in ((2, 5), (9, 5), (11, 7.5), (22, 7.5), (22, 19), (2, 19))]
        )
    elif name == "controls":
        for y, x in ((6, 8), (12, 16), (18, 10)):
            line(3, y, x - 2, y)
            circle(x, y, 2)
            line(x + 2, y, 21, y)
    elif name == "exit":
        line(10, 4, 4, 4)
        line(4, 4, 4, 20)
        line(4, 20, 10, 20)
        line(10, 12, 21, 12)
        line(17, 8, 21, 12)
        line(17, 16, 21, 12)
    elif name == "record":
        circle(12, 12, 9.5)
        p.setBrush(color)
        circle(12, 12, 4.5)
    elif name in ("stop", "pause", "play", "swatch"):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        if name == "stop":
            p.drawRoundedRect(QRectF(4, 4, 16, 16), 3, 3)
        elif name == "pause":
            for x in (5, 14):
                p.drawRoundedRect(QRectF(x, 4, 5, 16), 1.5, 1.5)
        elif name == "play":
            p.drawPolygon([QPointF(6, 3), QPointF(20, 12), QPointF(6, 21)])
        else:
            circle(12, 12, 9)
    elif name == "search":
        circle(10.5, 10.5, 7.3)
        line(16, 16, 21, 21)
    else:
        raise ValueError(name)


def icon(name: str, color: str = "#6354ed") -> QIcon:
    result = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64, 96, 128, 256) if name == "here" else (20, 32, 48, 64):
        image = QPixmap(size, size)
        image.fill(Qt.GlobalColor.transparent)
        with QPainter(image) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(size / 24, size / 24)
            _draw(painter, name, QColor(color))
        result.addPixmap(image)
    return result
