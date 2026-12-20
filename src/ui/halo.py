"""Small, transparent audio visualizer shared by the overlay and its preview."""

from __future__ import annotations

from math import cos, sin, tanh, tau
from random import Random

from here.ui.capture import BUSY_STATES
from here.ui.contract import ApplicationState
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QRadialGradient

HALO_SIZE = 72
_ORIGIN = QPointF()
_SAMPLES = 160
_CIRCLE = tuple((a, cos(a), sin(a)) for a in (i * tau / _SAMPLES for i in range(_SAMPLES)))


def _specks() -> tuple[tuple[int, float, float], ...]:
    # Stable offsets keep the same fine particles attached to each ripple.
    rng = Random(1518)
    return tuple(
        (rng.randrange(_SAMPLES), rng.uniform(-0.2, 0.85), rng.uniform(0.5, 1.4))
        for _ in range(160)
    )


_SPECKS = _specks()


def _tint(color: QColor, white: float = 0.0, opacity: float = 1.0) -> QColor:
    return QColor.fromRgbF(
        color.redF() * (1 - white) + white,
        color.greenF() * (1 - white) + white,
        color.blueF() * (1 - white) + white,
        opacity,
    )


def _pen(color: QColor, width: float) -> QPen:
    return QPen(
        color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    )


def _outline(color: QColor) -> QColor:
    """Keep the silhouette visible even over a desktop of the chosen color."""
    brightness = 0.21 * color.redF() + 0.72 * color.greenF() + 0.07 * color.blueF()
    if brightness < 0.26:
        return QColor(235, 241, 255, 168)
    return QColor(16, 15, 54, 156 if brightness > 0.7 else 76)


def _glow(p: QPainter, color: QColor, radius: float) -> None:
    outer = radius + 29
    bloom = QRadialGradient(_ORIGIN, outer)
    for offset, alpha in ((-27, 0), (-11, 0.10), (0, 0.54), (11, 0.15), (29, 0)):
        bloom.setColorAt((radius + offset) / outer, _tint(color, opacity=alpha))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bloom)
    p.drawEllipse(_ORIGIN, outer, outer)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _bounded(radius: float) -> float:
    return radius if radius <= 114 else 114 + 18 * tanh((radius - 114) / 18)


def _wave(p: QPainter, color: QColor, phase: float, energy: float) -> None:
    """Wrap one combined level around the rim. The folds carry no frequency data."""
    radius = 87 + 4.2 * energy
    _glow(p, color, radius)
    rim = QPainterPath()
    if energy > 0:
        # A shared polar profile drives the translucent folds and their dust.
        profile = []
        t = phase * 1.1
        for a, x, y in _CIRCLE:
            crest = (0.5 + 0.5 * cos(3 * a - 1.8 * t + 0.94 * sin(2 * a + t))) ** 3
            comb = (0.5 + 0.5 * cos(6 * a + 1.6 * t + 0.68 * sin(5 * a - t))) ** 4
            texture = sin(14 * a - 3.7 * t) + 0.48 * sin(29 * a + 3 * t)
            width = energy * 40 * (0.21 + 0.91 * crest + 0.65 * comb) * (0.83 + 0.16 * texture)
            core = radius + energy * (3.0 * sin(5 * a - 2 * t) + 1.5 * cos(11 * a + 0.6 * t))
            twist = 9 * a + 1.2 * sin(4 * a - t) - 2.45 * t
            profile.append((x, y, core, width, twist, 7 * a + 1.6 * t))
            if a == 0:
                rim.moveTo(core * x, core * y)
            else:
                rim.lineTo(core * x, core * y)
        rim.closeSubpath()
        for layer in range(10, 0, -1):
            u = layer / 10
            path = QPainterPath()
            for i, (x, y, core, width, twist, drift) in enumerate(profile):
                fold = width * (0.04 + u * (0.48 + 0.71 * cos(twist - u * 3.1)))
                r = _bounded(core + fold + energy * 3.8 * sin(drift - u * 7))
                if i == 0:
                    path.moveTo(r * x, r * y)
                else:
                    path.lineTo(r * x, r * y)
            path.closeSubpath()
            shade = _tint(color, 0.34 if layer % 4 == 0 else 0, 0.64 - 0.26 * u)
            p.strokePath(path, _pen(shade, 1.45))
        p.setBrush(_tint(color, 0.38, 0.82 * energy))
        for index, offset, size in _SPECKS:
            x, y, core, width, _, _ = profile[index]
            r = _bounded(core + offset * (26 * energy + width))
            p.drawEllipse(QPointF(x * r, y * r), size, size)
        p.setBrush(Qt.BrushStyle.NoBrush)
    else:
        rim.addEllipse(_ORIGIN, radius, radius)

    p.strokePath(rim, _pen(_outline(color), 12.3))
    p.strokePath(rim, _pen(color, 8.3))
    p.strokePath(rim, _pen(_tint(color, 0.62), 2.3))


def _spiral(p: QPainter, color: QColor, phase: float) -> None:
    """Activity without a completion percentage."""
    _glow(p, color, 83)
    p.rotate(phase * 165)
    for ink, extra in ((_outline(color), 4), (color, 0)):
        previous = QPointF(47, 0)
        for i in range(1, 73):
            u = i / 72
            angle, r = u * tau * 1.28, 47 + 39 * u
            point = QPointF(cos(angle) * r, sin(angle) * r)
            alpha = ink.alphaF() * (0.08 + 0.92 * u)
            p.setPen(_pen(_tint(ink, opacity=alpha), 3 + 6 * u + extra))
            p.drawLine(previous, point)
            previous = point
    p.setPen(_pen(_tint(color, 0.68), 9))
    p.drawPoint(previous)


def halo_frame(state: ApplicationState, color: QColor, phase: float, level: float) -> QImage:
    """Composite once at 2× so the opacity control also fades overlapping strokes."""
    image = QImage(2 * HALO_SIZE, 2 * HALO_SIZE, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as p:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(HALO_SIZE, HALO_SIZE)
        p.scale(HALO_SIZE / 140, HALO_SIZE / 140)
        if state is ApplicationState.RECORDING:
            _wave(p, color, phase, level)
        elif state is ApplicationState.PAUSED:
            _glow(p, color, 84)
            for ink, extra in ((_outline(color), 4), (color, 0)):
                p.setPen(_pen(ink, 7 + extra))
                p.drawEllipse(_ORIGIN, 84, 84)
                p.setPen(_pen(ink, 14 + extra))
                for x in (-16, 16):
                    p.drawLine(x, -25, x, 25)
        elif state in BUSY_STATES:
            _spiral(p, color, phase)
    return image


def draw_halo(p: QPainter, rect: QRectF, frame: QImage, transparency: int) -> None:
    p.save()
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    p.setOpacity(1 - transparency / 100)
    p.drawImage(rect, frame)
    p.restore()
