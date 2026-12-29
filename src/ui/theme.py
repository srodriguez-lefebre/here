"""Desktop colors and control states. Follow the system palette without changing it."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPalette, QPen, QWheelEvent
from PySide6.QtWidgets import QApplication, QComboBox, QWidget


@dataclass(frozen=True)
class Theme:
    canvas: str
    surface: str
    ink: str
    secondary: str
    edge: str
    soft: str
    accent: str
    danger: str


def desktop_theme() -> Theme:
    if QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128:
        return Theme(
            "#11121b", "#1c1e2a", "#f6f5ff", "#b6b9cf", "#383b50", "#2d2a50", "#b5aaff", "#ff909c"
        )
    return Theme(
        "#f6f7fc", "#ffffff", "#191b30", "#575e77", "#d9dcea", "#efedff", "#583ade", "#b32742"
    )


def draw_chevron(control: QWidget) -> None:
    """The native drop-down glyph isn't painted once a rounded border is styled."""
    with QPainter(control) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(control.palette().color(QPalette.ColorRole.Text), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.translate(control.width() - 15, control.height() / 2)
        painter.drawPolyline([QPointF(-4, -2), QPointF(0, 2), QPointF(4, -2)])


class ChoiceBox(QComboBox):
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        draw_chevron(self)


def stylesheet(t: Theme) -> str:
    return f"""
    QWidget {{
        font-family: "Segoe UI";
        font-size: 14px;
        color: {t.ink};
        selection-color: white;
        selection-background-color: #5940db;
    }}
    QMainWindow, QDialog, QWidget#capturePage, QScrollArea, QWidget#answers,
    QWidget#settingsPage, QWidget#libraryPage, QWidget#playback QLabel {{
        background: {t.canvas};
    }}
    QLabel[role="title"] {{ font-size: 23px; font-weight: 700; }}
    QLabel[role="heading"] {{ font-size: 17px; font-weight: 600; }}
    QLabel[role="note"], QLabel#destinationLabel {{ color: {t.secondary}; font-size: 13px; }}
    QLabel#wordmark {{ font-size: 28px; font-weight: 700; letter-spacing: -1px; }}
    QLabel#stateLabel {{ color: #f3f3ff; font-size: 15px; font-weight: 600; }}
    QLabel#sourceLabel {{ color: #d0d0ef; font-size: 14px; }}
    QLabel#elapsed {{ color: white; font-size: 54px; font-weight: 600; letter-spacing: 1px; }}
    QFrame[role="panel"] {{ background: {t.surface};
         border: 1px solid {t.edge}; border-radius: 14px; }}
    QFrame[role="rule"] {{ background: {t.edge}; }}
    QSlider::groove:horizontal {{ background: {t.edge}; height: 4px; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent}; }}
    QSlider::handle:horizontal {{ width: 14px;
         background: {t.accent}; margin: -5px 0; border-radius: 7px; }}
    QTabWidget::pane {{ border: 0; border-top: 1px solid {t.edge}; background: {t.canvas}; }}
    QTabWidget::tab-bar {{ alignment: left; }}
    QTabBar::tab {{
        background: transparent; border: 0; border-bottom: 3px solid transparent;
        padding: 0 14px; height: 61px; color: {t.secondary}; font-weight: 600;
    }}
    QTabBar::tab:hover {{ color: {t.ink}; }}
    QTabBar::tab:selected {{ color: {t.accent}; border-bottom-color: {t.accent}; }}
    QTabBar::tab:selected:focus {{ background: {t.soft}; }}
    QPushButton, QToolButton, QLineEdit, QComboBox, QDateEdit {{
        background: {t.surface}; border: 1px solid {t.edge}; border-radius: 8px;
        padding: 6px 11px; min-height: 20px;
    }}
    QLineEdit, QComboBox, QDateEdit {{ padding: 6px 8px; }}
    QPushButton, QToolButton {{ font-weight: 600; }}
    QPushButton[role="quiet"], QToolButton {{
        color: {t.secondary}; background: transparent; border-color: transparent;
        font-size: 13px; padding: 5px 8px;
    }}
    QPushButton[role="danger"], QLabel#detailLabel {{ color: {t.danger}; }}
    QPushButton:hover, QToolButton:hover, QPushButton[role="quiet"]:hover {{
        background: {t.soft}; border-color: {t.edge}; color: {t.accent};
    }}
    QPushButton:pressed, QToolButton:pressed {{ background: {t.edge}; }}
    QPushButton[role="gear"] {{ padding: 6px; }}
    QPushButton#assistanceToggle:checked {{
        background: {t.soft}; color: {t.accent}; border-color: {t.accent};
    }}
    QPushButton#assistanceToggle:checked:hover {{ background: {t.surface}; }}
    QPushButton[role="primary"] {{
        color: white; background: #5b42e8; border-color: transparent; padding: 7px 16px;
    }}
    QPushButton[role="primary"]:hover {{ background: #4930cf; }}
    QPushButton[role="primary"]:pressed {{ background: #3a24b0; }}
    QPushButton#startButton, QPushButton#stopButton {{
        font-size: 16px; min-height: 32px; padding: 8px 22px; border-radius: 12px;
    }}
    QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QLineEdit:disabled {{
        color: {t.secondary}; background: {t.canvas}; border-color: {t.edge};
    }}
    QPushButton[role="quiet"]:disabled {{ border-color: transparent; }}
    QPushButton[role="primary"]:disabled {{ background: {t.edge}; color: {t.secondary}; }}
    QComboBox QAbstractItemView, QTableWidget, QListWidget, QMenu, QToolTip {{
        background-color: {t.surface}; color: {t.ink}; border: 1px solid {t.edge};
    }}
    QComboBox::drop-down, QDateEdit::drop-down {{
        border: 0; padding-right: 6px; width: 17px;
    }}
    QComboBox::down-arrow, QDateEdit::down-arrow {{ image: none; }}
    QMenu::item {{ padding: 8px 20px 8px 30px; }}
    QMenu::item:selected {{ background: {t.soft}; color: {t.accent}; }}
    QTableWidget, QListWidget {{ border-radius: 10px; outline: 0; }}
    QHeaderView::section {{ background: {t.surface}; color: {t.secondary};
        padding: 8px 4px; border: none; border-bottom: 1px solid {t.edge}; font-weight: 600; }}
    QTableWidget::item, QListWidget::item {{ padding: 5px; }}
    QTableWidget::item:selected, QListWidget::item:selected {{
        background: {t.soft}; color: {t.accent};
    }}
    QScrollArea {{ border: none; }}
    QScrollBar:vertical {{
        width: 11px; border: none; background: {t.canvas}; margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: {t.edge}; min-height: 30px; margin: 2px; border-radius: 3px;
    }}
    QScrollBar::handle:vertical:hover {{ background: {t.secondary}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
    QCheckBox {{ spacing: 7px; padding: 2px; }}
    QProgressBar#combinedAudioLevel {{ background: #393858; border: none; border-radius: 2px; }}
    QProgressBar#combinedAudioLevel::chunk {{ background: #7beddf; border-radius: 2px; }}
    QPushButton:focus, QToolButton:focus, QComboBox:focus, QDateEdit:focus,
    QLineEdit:focus, QTableWidget:focus, QListWidget:focus, QCheckBox:focus,
    QPushButton[role="quiet"]:focus {{ border: 2px solid {t.accent}; }}
    QPushButton[role="primary"]:focus {{ border: 2px solid {t.ink}; }}
    QLabel#libraryCount {{ background: {t.soft}; color: {t.accent}; border-radius: 10px;
        padding: 2px 8px; font-size: 13px; font-weight: 600; }}
    QPushButton#libraryFilters:checked {{ color: {t.accent}; background: {t.soft};
        border-color: {t.accent}; }}
    QLineEdit#readerTitle {{
        background: {t.surface}; font-size: 21px; font-weight: 700;
        border: 1px solid transparent; padding: 2px 6px;
    }}
    QLineEdit#readerTitle:hover {{ border-color: {t.edge}; }}
    QLineEdit#readerTitle:focus {{ border-color: {t.accent}; }}
    QTableWidget#meetingList {{ border-radius: 14px; padding: 2px 0; }}
    QTableWidget#meetingList::item, QListWidget#passages::item {{ padding: 0; }}
    QWidget#libraryPage QPushButton[role="quiet"]:enabled {{ background: {t.canvas}; }}
    QFrame#readingPanel QLabel, QFrame#readingPanel QPushButton[role="quiet"]:enabled {{
        background: {t.surface};
    }}
    QWidget#libraryPage QPushButton[role="quiet"]:enabled:hover,
    QFrame#readingPanel QPushButton[role="quiet"]:enabled:hover {{ background: {t.soft}; }}
    QListWidget#passages {{ border: 1px solid transparent; border-top-color: {t.edge};
        border-radius: 0; padding: 0; }}
    QListWidget#passages:focus {{ border: 1px solid {t.accent}; }}
    """
