"""Raster icons drawn in logical coordinates, including the small Windows tray sizes."""

from __future__ import annotations

from math import cos, pi, sin

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap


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
    if name in {"here", "here-dev"}:
        gradient = QLinearGradient(0, 0, 20, 24)
        gradient.setColorAt(0, QColor("#0eb9a5" if name == "here-dev" else "#8b70ff"))
        gradient.setColorAt(1, QColor("#035477" if name == "here-dev" else "#5037ed"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(gradient)
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 6.6, 6.6)
        p.translate(3.25, 3.25)
        p.scale(0.73, 0.73)
        draw_mark(p, QColor("white"))
    elif name == "wave":
        draw_mark(p, color)
    elif name in ("thumb-up", "thumb-down"):
        if name == "thumb-down":
            p.translate(24, 24)
            p.rotate(180)
        p.drawRoundedRect(QRectF(2, 10, 5, 11), 1.3, 1.3)
        hand = QPainterPath(QPointF(7, 11))
        hand.cubicTo(10, 9, 11, 6, 11.5, 3)
        hand.cubicTo(12, 1, 16, 2, 15, 7)
        hand.lineTo(14.5, 9)
        hand.lineTo(19.5, 9)
        hand.quadTo(22.5, 9, 21.6, 12.5)
        hand.lineTo(20, 19)
        hand.quadTo(19.6, 21, 17.5, 21)
        hand.lineTo(7, 20)
        p.drawPath(hand)
    elif name == "open-source":
        p.drawPolyline([QPointF(14, 3), QPointF(21, 3), QPointF(21, 10)])
        line(10, 14, 21, 3)
        box = QPainterPath(QPointF(10, 5))
        box.lineTo(5, 5)
        box.quadTo(3, 5, 3, 7)
        box.lineTo(3, 19)
        box.quadTo(3, 21, 5, 21)
        box.lineTo(17, 21)
        box.quadTo(19, 21, 19, 19)
        box.lineTo(19, 14)
        p.drawPath(box)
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
    elif name == "gear":
        points = []
        for tooth in range(8):
            for offset, radius in ((-0.30, 8), (-0.16, 10.4), (0.16, 10.4), (0.30, 8)):
                angle = (tooth + offset) * pi / 4
                points.append(QPointF(12 + radius * cos(angle), 12 + radius * sin(angle)))
        p.drawPolygon(points)
        circle(12, 12, 3.2)
    elif name in ("unchecked", "checked"):
        if name == "checked":
            p.setBrush(color)
        p.drawRoundedRect(QRectF(2.6, 2.6, 18.8, 18.8), 5, 5)
        if name == "checked":
            p.setPen(
                QPen(Qt.GlobalColor.white, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            p.drawPolyline([QPointF(7, 12), QPointF(10.5, 15.5), QPointF(17, 8.5)])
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
    elif name in ("import", "export"):
        line(4, 16, 4, 20)
        line(4, 20, 20, 20)
        line(20, 20, 20, 16)
        tip, base = (15, 10) if name == "import" else (3, 8)
        line(12, 3, 12, 15)
        line(7, base, 12, tip)
        line(17, base, 12, tip)
    elif name == "document":
        p.drawRoundedRect(QRectF(5, 2, 14, 20), 2, 2)
        for y, end in ((8, 16), (12, 16), (16, 13)):
            line(8, y, end, y)
    elif name == "chat":
        p.drawRoundedRect(QRectF(2, 3, 20, 15), 5, 5)
        line(7, 18, 5, 22)
        line(5, 22, 12, 18)
        for x in (7, 12, 17):
            p.drawPoint(QPointF(x, 10.5))
    elif name == "copy":
        p.drawRoundedRect(QRectF(8, 8, 13, 13), 2, 2)
        line(4, 15, 3, 15)
        line(3, 15, 3, 3)
        line(3, 3, 15, 3)
        line(15, 3, 15, 5)
    elif name == "back":
        line(4, 12, 21, 12)
        line(11, 5, 4, 12)
        line(4, 12, 11, 19)
    elif name == "split":
        p.drawRoundedRect(QRectF(2, 4, 20, 16), 2, 2)
        line(9, 4, 9, 20)
    elif name == "pencil":
        line(4, 15, 16, 3)
        line(16, 3, 21, 8)
        line(21, 8, 9, 20)
        line(9, 20, 3, 21)
        line(3, 21, 4, 15)
        line(13, 6, 18, 11)
    elif name == "info":
        circle(12, 12, 9.5)
        line(12, 11, 12, 16.5)
        line(10, 11, 12, 11)
        line(10, 16.5, 14, 16.5)
        p.drawPoint(QPointF(12, 7))
    elif name == "trash":
        line(3, 6, 21, 6)
        p.drawRoundedRect(QRectF(9, 2, 6, 4), 1, 1)
        line(5, 6, 6, 21)
        line(6, 21, 18, 21)
        line(19, 6, 18, 21)
        for x in (10, 14):
            line(x, 10, x, 17)
    elif name == "history":
        p.drawArc(QRectF(3, 3, 18, 18), 155 * 16, -310 * 16)
        line(3, 3, 3, 9)
        line(3, 9, 9, 9)
        line(12, 7, 12, 12)
        line(12, 12, 15, 14)
    elif name == "extract":
        for y in (5, 12, 19):
            line(3, y, 5, y + 2)
            line(5, y + 2, 9, y - 2)
            line(13, y, 21, y)
    else:
        raise ValueError(name)


def icon(name: str, color: str = "#6354ed") -> QIcon:
    result = QIcon()
    for size in (
        (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
        if name in {"here", "here-dev"}
        else (20, 32, 48, 64)
    ):
        image = QPixmap(size, size)
        image.fill(Qt.GlobalColor.transparent)
        with QPainter(image) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(size / 24, size / 24)
            _draw(painter, name, QColor(color))
        result.addPixmap(image)
    return result
