"""Preview Halo locally before saving both appearance settings together."""

from __future__ import annotations

from math import sin

from here.config.preferences import MAX_INDICATOR_TRANSPARENCY
from here.ui.contract import ApplicationState
from here.ui.halo import HALO_SIZE, draw_halo, halo_frame
from here.ui.identity import icon
from here.ui.preferences import DEFAULT_ACCENT, VisualPreferences
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Slot
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

_SWATCHES = (
    ("Violeta", DEFAULT_ACCENT),
    ("Celeste", "#21caff"),
    ("Menta", "#19dda7"),
    ("Dorado", "#ffb523"),
    ("Coral", "#ff526b"),
)


class _HaloPreview(QWidget):
    """One synthetic frame, enlarged on dark and at desktop size on light."""

    def __init__(self, color: QColor, transparency: int) -> None:
        super().__init__()
        self.color = color
        self.transparency = transparency
        self._phase = 0.0
        self.setAccessibleName("Vista previa simulada de Halo sobre fondo oscuro y claro")
        self.setFixedHeight(162)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self._timer.start(40)

    def _advance(self) -> None:
        self._phase += 0.04
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        t = self._phase
        energy = 0.3 + 0.65 * abs(sin(t * 3.2) * sin(t * 5.4))
        frame = halo_frame(ApplicationState.RECORDING, self.color, t, energy)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()), 15, 15)
            p.setClipPath(clip)
            split = self.width() * 0.6
            for left, width, start, end, size in (
                (0.0, split, "#0b0e1a", "#1e1d3a", 156),
                (split, self.width() - split, "#f0f5ff", "#cfdaee", HALO_SIZE),
            ):
                bg = QLinearGradient(left, 0, left + width, self.height())
                bg.setColorAt(0, QColor(start))
                bg.setColorAt(1, QColor(end))
                p.fillRect(QRectF(left, 0, width, self.height()), bg)
                center = QPointF(left + width / 2, self.height() / 2)
                rect = QRectF(0, 0, size, size)
                rect.moveCenter(center)
                draw_halo(p, rect, frame, self.transparency)


class IndicatorDialog(QDialog):
    def __init__(self, preferences: VisualPreferences, parent: QWidget) -> None:
        super().__init__(parent)
        self._preferences = preferences
        self.setObjectName("indicatorDialog")
        self.setWindowTitle("Indicador flotante")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(446, 420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(12)
        header = QHBoxLayout()
        title = QLabel("Halo")
        title.setProperty("role", "title")
        header.addWidget(title)
        header.addStretch()
        demo = QLabel("Vista previa simulada")
        demo.setProperty("role", "note")
        header.addWidget(demo)
        layout.addLayout(header)
        self._preview = _HaloPreview(preferences.accent, preferences.transparency)
        layout.addWidget(self._preview)

        layout.addWidget(QLabel("Color"))
        row = QHBoxLayout()
        row.setSpacing(8)
        self._swatches: dict[str, QPushButton] = {}
        for name, value in _SWATCHES:
            button = QPushButton()
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setAccessibleName(name)
            button.setToolTip(name)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedSize(34, 34)
            button.setStyleSheet(
                f"QPushButton {{ background: {value}; color: #131629; padding: 0;"
                " border: 3px solid transparent; border-radius: 17px; font-size: 17px; }"
                "QPushButton:focus { border-color: palette(text); }"
            )
            button.clicked.connect(lambda checked=False, code=value: self._choose(QColor(code)))
            self._swatches[value] = button
            row.addWidget(button)
        row.addStretch()
        self._custom = QPushButton()
        self._custom.setAccessibleName("Elegir otro color")
        self._custom.setToolTip("Elegir otro color")
        self._custom.setAutoDefault(False)
        self._custom.clicked.connect(self._pick_color)
        row.addWidget(self._custom)
        layout.addLayout(row)
        self._choose(preferences.accent)

        value_row = QHBoxLayout()
        label = QLabel("Transparencia")
        self._percent = QLabel()
        value_row.addWidget(label)
        value_row.addStretch()
        value_row.addWidget(self._percent)
        layout.addLayout(value_row)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setObjectName("indicatorTransparency")
        slider.setStyleSheet(
            "QSlider::handle:horizontal:focus { border: 2px solid palette(window-text); }"
        )
        slider.setAccessibleName("Transparencia del indicador en porcentaje")
        slider.setRange(0, MAX_INDICATOR_TRANSPARENCY)
        slider.setValue(preferences.transparency)
        slider.valueChanged.connect(self._set_transparency)
        label.setBuddy(slider)
        self._set_transparency(slider.value())
        layout.addWidget(slider)

        self._error = QLabel()
        self._error.setObjectName("detailLabel")
        self._error.setWordWrap(True)
        self._error.hide()
        preferences.saveFailed.connect(self._show_error)
        layout.addWidget(self._error)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("Cancelar")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        apply = QPushButton("Aplicar")
        apply.setProperty("role", "primary")
        apply.setObjectName("applyIndicator")
        apply.setDefault(True)
        apply.clicked.connect(self._apply)
        actions.addWidget(apply)
        layout.addLayout(actions)

    @Slot(QColor)
    def _choose(self, color: QColor) -> None:
        self._preview.color = color
        for value, button in self._swatches.items():
            selected = value == color.name()
            button.setChecked(selected)
            button.setText("✓" if selected else "")
        self._custom.setText(color.name().upper() + "…")
        self._custom.setIcon(icon("swatch", color.name()))
        self._preview.update()

    @Slot()
    def _pick_color(self) -> None:
        picker = QColorDialog(self._preview.color, self)
        picker.setWindowTitle("Color de Halo")
        picker.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        picker.colorSelected.connect(self._choose)
        picker.open()

    @Slot(int)
    def _set_transparency(self, percent: int) -> None:
        self._preview.transparency = percent
        self._percent.setText(f"{percent} %")
        self._preview.update()

    @Slot()
    def _apply(self) -> None:
        if self._preferences.set_indicator(self._preview.color, self._preview.transparency):
            self.accept()

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.show()
