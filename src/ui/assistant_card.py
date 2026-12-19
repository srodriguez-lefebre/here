"""Non-activating companion window anchored to Halo."""

from here.intelligence.assistant_types import Card
from here.ui.theme import desktop_theme, stylesheet
from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def label(text: str, role: str = "") -> QLabel:
    widget = QLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setText(text)
    widget.setWordWrap(True)
    widget.setProperty("role", role)
    return widget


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
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        frame = QFrame()
        frame.setProperty("role", "panel")
        layout.addWidget(frame)
        stack = QVBoxLayout(frame)
        stack.setContentsMargins(16, 12, 16, 12)
        stack.setSpacing(6)
        header = QHBoxLayout()
        self.brand = label("here   /   En vivo")
        header.addWidget(self.brand, 1)
        stack.addLayout(header)
        self.pin = self.button(header, "Fijar", "pin")
        self.pin.setCheckable(True)
        self.button(header, "Silenciar", "mute").setToolTip("Hasta la próxima grabación")
        self.button(header, "×", "close").setAccessibleName("Cerrar tarjeta")
        self.title = label("", "heading")
        stack.addWidget(self.title)
        self.area = QScrollArea()
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = label("")
        self.content.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.area.setWidget(self.content)
        stack.addWidget(self.area)
        footer = QHBoxLayout()
        self.source = self.button(footer, "Fuente", "source")
        footer.addStretch()
        self.yes = self.button(footer, "Útil", "yes")
        self.no = self.button(footer, "No útil", "no")
        self.button(footer, "No repetir", "skip").setToolTip(
            "Ocultá esta respuesta o consulta hasta cambiar de proyecto o cerrar Here. "
            "Las listas pueden volver cuando cambien."
        )
        stack.addLayout(footer)
        self.slide = QPropertyAnimation(self, b"pos", self)
        self.slide.setDuration(220)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.expiry = QTimer(self)
        self.expiry.setSingleShot(True)
        self.expiry.timeout.connect(self.expire)
        self.pin.toggled.connect(self.toggle)
        self.duration = 0

    def button(self, row: QHBoxLayout, text: str, key: str) -> QPushButton:
        button = QPushButton(text)
        button.setProperty("role", "quiet")
        button.clicked.connect(lambda: self.action.emit(key))
        row.addWidget(button)
        return button

    def toggle(self, pinned: bool) -> None:
        self.pin.setText("Soltar" if pinned else "Fijar")
        if pinned:
            self.expiry.stop()
        else:
            self.expiry.start(self.duration)

    def expire(self) -> None:
        if self.underMouse():
            self.expiry.start(1500)
        elif not self.pin.isChecked():
            self.action.emit("close")

    def dismiss(self) -> None:
        self.slide.stop()
        self.pin.setChecked(False)
        self.expiry.stop()
        self.hide()
        self.content.clear()
        self.title.clear()

    def anchor(self) -> QPoint:
        bounds = self.overlay.screen().availableGeometry()
        rect = self.overlay.frameGeometry()
        x = rect.center().x() - self.width() // 2
        y = rect.top() - self.height() - 10
        if y < bounds.top():
            y = rect.bottom() + 10
        return QPoint(
            max(bounds.left(), min(x, bounds.right() - self.width() + 1)),
            max(bounds.top(), min(y, bounds.bottom() - self.height() + 1)),
        )

    def present(self, card: Card) -> None:
        t = desktop_theme()
        self.setStyleSheet(
            stylesheet(t)
            + f"""
            QScrollArea,QScrollArea QWidget {{background:{t.surface};}}
            QPushButton[role="quiet"] {{padding:2px 5px;}}
            QPushButton:checked {{background:{t.soft}; color:{t.accent};}}
        """
        )
        self.brand.setStyleSheet(f"color:{t.accent}; font-weight:700; font-size:13px;")
        bounds = self.overlay.screen().availableGeometry()
        width = min(402, bounds.width() - 12)
        self.setFixedWidth(width)
        self.title.setText(card.title)
        self.content.setText(card.body)
        self.source.setVisible(bool(card.quote or card.url or card.origin))
        self.yes.setEnabled(card.feedback != 1)
        self.no.setEnabled(card.feedback != -1)
        self.yes.setStyleSheet(
            f"color:{t.accent}; background:{t.soft}" if card.feedback == 1 else ""
        )
        self.no.setStyleSheet(
            f"color:{t.accent}; background:{t.soft}" if card.feedback == -1 else ""
        )
        self.ensurePolished()
        height = self.content.heightForWidth(width - 56) + 6
        self.area.setFixedHeight(min(max(32, height), max(60, bounds.height() // 2)))
        self.content.setMinimumHeight(max(24, height - 6))
        self.area.verticalScrollBar().setValue(0)
        if layout := self.layout():
            layout.invalidate()
        self.adjustSize()
        point = self.anchor()
        self.slide.stop()
        if not self.isVisible():
            start = point + QPoint(0, 14)
            self.move(start)
            self.show()
            self.slide.setStartValue(start)
            self.slide.setEndValue(point)
            self.slide.start()
        else:
            self.move(point)
        self.duration = min(120000, 6000 + 360 * len(card.body.split()))
        if not self.pin.isChecked():
            self.expiry.start(self.duration)
