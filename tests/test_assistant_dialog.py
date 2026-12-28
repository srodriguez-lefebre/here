"""Project assistance settings with synthetic preferences and no running session."""

import pytest
from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.theme import ChoiceBox, desktop_theme
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPalette, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QToolButton,
    QToolTip,
    QWidget,
)


@pytest.fixture
def show(qtbot):
    host = QWidget()
    qtbot.addWidget(host)

    def open_dialog(**settings):
        prefs = Preferences(enabled=True, **settings)
        dialog = AssistantDialog(host, prefs, [], lambda card: None, lambda card, value: None)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitExposed(dialog)
        return dialog

    return open_dialog


def test_master_switch_preserves_selections_and_dependencies(show):
    dialog = show(city="Salto", ai=True, web=True, final_memory_ai=True, requests=200)
    dialog.advanced_toggle.click()
    before = dialog.preferences()
    controls = [
        dialog.wake,
        dialog.city,
        dialog.level,
        dialog.hourly,
        dialog.reading,
        dialog.request_preset,
        dialog.advanced_toggle,
        dialog.advanced_panel,
        *(box for box in dialog.findChildren(QCheckBox) if box is not dialog.active),
    ]
    dialog.active.click()
    assert dialog.active.isEnabled() and not dialog.preferences().enabled
    assert not any(control.isEnabled() for control in controls)
    dialog.active.click()
    assert all(control.isEnabled() for control in controls)
    assert dialog.preferences() == before
    dialog.ai.click()
    dialog.web.click()
    dialog.active.click()
    dialog.active.click()
    assert not dialog.request_preset.isEnabled() and not dialog.final_memory_ai.isEnabled()


@pytest.mark.parametrize("from_history", [False, True])
def test_save_requires_a_name_only_while_active(show, qtbot, from_history):
    dialog = show()
    save = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Guardar")
    tabs = dialog.findChild(QTabWidget)
    assert tabs is not None
    dialog.wake.setText("   ")
    tabs.setCurrentIndex(int(from_history))
    save.click()
    assert dialog.isVisible() and tabs.currentIndex() == 0
    qtbot.waitUntil(dialog.wake.hasFocus)
    error = next(
        label
        for label in dialog.findChildren(QLabel)
        if label.isVisible()
        and "nombre" in label.text().lower()
        and "ayuda" in label.text().lower()
    )
    dialog.wake.setText("Nova")
    assert not error.isVisible() or not error.text()
    dialog.wake.clear()
    save.click()
    assert error.isVisible() and error.text()
    dialog.active.click()
    assert not error.isVisible() or not error.text()
    save.click()
    assert dialog.result() == QDialog.DialogCode.Accepted and not dialog.preferences().wake


@pytest.mark.parametrize("background", ["white", "#171725"])
def test_identity_hints_help_and_keyboard_in_both_themes(show, qtbot, background):
    original = QApplication.palette()
    palette = QPalette(original)
    palette.setColor(QPalette.ColorRole.Window, QColor(background))
    QApplication.setPalette(palette)
    try:
        dialog = show(ai=True)
        assert desktop_theme().canvas in dialog.styleSheet()
        assert dialog.wake.placeholderText() == "Ej: Here, Nova, Leo, Maya"
        assert dialog.city.placeholderText() == "Opcional · ej: Montevideo, Uruguay"
        for index, hint in enumerate(
            (
                "Solo pedidos directos y dudas concretas · pausa de 2 min entre avisos.",
                "Dudas reales, definiciones y datos útiles · pausa de 45 s entre avisos.",
                "Acompaña con más frecuencia (agrupa cada 7 s) · sin pausa fija entre avisos.",
            )
        ):
            dialog.level.setCurrentIndex(index)
            assert dialog.level_hint.isVisible() and dialog.level_hint.text() == hint
        assert [dialog.reading.itemText(i) for i in range(3)] == [
            "Corto (base 4 s)",
            "Medio (base 6 s)",
            "Largo (base 10 s)",
        ]
        for field in (
            dialog.wake,
            dialog.city,
            dialog.level,
            dialog.reading,
            dialog.request_preset,
        ):
            assert field.accessibleName() and field.focusPolicy() != Qt.FocusPolicy.NoFocus
        toggle = dialog.advanced_toggle
        assert not toggle.autoDefault() and not dialog.advanced_panel.isVisible()
        assert toggle.text() == "▸ Opciones avanzadas"
        qtbot.keyClick(toggle, Qt.Key.Key_Space)
        assert dialog.advanced_panel.isVisible() and toggle.text() == "▾ Opciones avanzadas"
        badges = [
            w
            for w in dialog.findChildren(QWidget)
            if isinstance(w, (QLabel, QToolButton)) and w.text() == "?"
        ]
        assert len(badges) >= 12
        assert all(b.isVisible() and b.accessibleName() and b.toolTip().strip() for b in badges)
        assert not dialog.grab().isNull()
        toggle.click()
        assert not dialog.advanced_panel.isVisible()
    finally:
        QApplication.setPalette(original)


def test_compact_tooltips_match_on_controls_hover_and_click(show, monkeypatch):
    dialog = show(ai=True, web=True)
    dialog.advanced_toggle.click()
    controls = (
        dialog.wake,
        dialog.city,
        dialog.level,
        dialog.hourly,
        dialog.reading,
        dialog.local_help,
        dialog.ai,
        dialog.web,
        dialog.request_preset,
        dialog.conversation_context,
        dialog.project_context,
        dialog.final_memory_ai,
    )
    badges = [b for b in dialog.findChildren(QToolButton) if b.text() == "?"]
    assert len(badges) == len(controls) == 12
    shown = []
    monkeypatch.setattr(QToolTip, "showText", lambda pos, text, *args: shown.append(text))
    for badge in badges:
        badge.click()
    assert shown == [b.toolTip() for b in badges]
    for tip in shown:
        assert tip.strip()
        if len(tip) > 52:
            assert "\n" in tip
        assert max(map(len, tip.splitlines())) <= 52
    assert sorted(c.toolTip() for c in controls) == sorted(shown)


@pytest.mark.parametrize("custom", [4, 200])
def test_request_presets_preserve_existing_quota_and_explicit_zero(show, custom):
    dialog = show(requests=custom)
    selector = dialog.request_preset
    assert isinstance(selector, ChoiceBox) and not selector.isEnabled()
    assert selector.currentText() == f"Personalizado ({custom}/h)"
    assert dialog.preferences().requests == custom
    dialog.web.click()
    assert selector.isEnabled()
    for limit, title in (
        (30, "Mínimo"),
        (120, "Equilibrado"),
        (360, "Alto"),
        (600, "Libre"),
        (0, "Sin red"),
    ):
        selector.setCurrentText(f"{title} ({limit}/h)")
        assert dialog.preferences().requests == limit
    dialog.web.click()
    assert not selector.isEnabled()
    dialog.ai.click()
    assert selector.isEnabled() and dialog.preferences().requests == 0


def test_scrolling_over_quota_cannot_lift_the_network_block(show, qtbot):
    dialog = show(ai=True, requests=0)
    dialog.wake.setFocus()
    selector = dialog.request_preset
    pos = selector.rect().center()
    wheel = QWheelEvent(
        pos,
        selector.mapToGlobal(pos),
        QPoint(),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(selector, wheel)
    assert dialog.preferences().requests == 0
    assert not wheel.isAccepted()
    qtbot.keyClick(selector, Qt.Key.Key_Down)
    assert dialog.preferences().requests == 30


def test_expanding_advanced_reveals_the_controls_on_small_screens(show, qtbot):
    dialog = show(ai=True)
    dialog.resize(620, 540)
    scroll = dialog.findChild(QScrollArea)
    assert scroll is not None
    scroll.ensureWidgetVisible(dialog.advanced_toggle)
    dialog.advanced_toggle.click()
    panel = dialog.advanced_panel
    qtbot.waitUntil(lambda: panel.height() >= panel.minimumSizeHint().height())
    bottom = panel.rect().center()
    bottom.setY(panel.rect().bottom())
    qtbot.waitUntil(
        lambda: scroll.viewport().rect().contains(panel.mapTo(scroll.viewport(), bottom)),
        timeout=500,
    )


def test_legacy_categories_cannot_grant_permissions_or_keep_hidden_options(show):
    dialog = show(requests=0, meeting_context=True, live_memory=True)
    prefs = dialog.preferences()
    assert not prefs.ai and not prefs.web and not prefs.meeting_context and not prefs.live_memory
    assert not dialog.web.isChecked()
    dialog.web.click()
    assert dialog.request_preset.isEnabled() and dialog.preferences().requests == 0
    labels = [box.text() for box in dialog.findChildren(QCheckBox)]
    assert "Usar frases de esta reunión al consultar pendientes" not in labels
    assert "Actualizar la memoria en vivo con IA" not in labels
    assert dialog.local_help.text() == "Ayudas en tu equipo"
    assert dialog.ai.text() == "Asistente inteligente (OpenAI)"
    assert dialog.web.text() == "Búsqueda en internet"


@pytest.mark.parametrize("legacy", [(), ("questions",), ("suggestions",)])
def test_only_explicit_ai_activation_expands_legacy_permissions(show, legacy):
    dialog = show(ai=True, categories=("tasks", *legacy), requests=30)
    dialog.city.setText("Salto")
    assert dialog.preferences().ai
    assert dialog.preferences().categories == ("tasks", *legacy)
    dialog.ai.click()
    assert dialog.preferences().categories == ("tasks",)
    dialog.ai.click()
    assert dialog.preferences().categories == ("tasks", "questions", "suggestions")


def test_ai_defaults_only_on_explicit_activation(show):
    dialog = show(ai=True, conversation_context=True, project_context=False, final_memory_ai=False)
    dialog.advanced_toggle.click()
    controls = [dialog.conversation_context, dialog.project_context, dialog.final_memory_ai]
    assert all(box.isVisible() for box in controls)
    assert [box.isChecked() for box in controls] == [True, False, False]
    assert not dialog.preferences().project_context and not dialog.preferences().final_memory_ai
    dialog.ai.click()
    assert all(not box.isChecked() and not box.isEnabled() for box in controls)
    prefs = dialog.preferences()
    assert not prefs.ai and not prefs.conversation_context and not prefs.project_context
    assert not prefs.final_memory_ai and {"questions", "suggestions"}.isdisjoint(prefs.categories)
    dialog.ai.click()
    assert all(box.isChecked() and box.isEnabled() for box in controls)
    prefs = dialog.preferences()
    assert (
        prefs.ai and prefs.conversation_context and prefs.project_context and prefs.final_memory_ai
    )
    assert {"questions", "suggestions"}.issubset(prefs.categories)


@pytest.mark.parametrize(
    ("group", "mapping"),
    [
        (
            "local_help",
            {
                "Cálculos y conversiones": {"calculation", "conversion"},
                "Fechas y hora": {"dates"},
                "Pendientes y decisiones": {"tasks", "decisions"},
                "Precios": {"prices"},
            },
        ),
        (
            "web",
            {
                "Búsquedas y conceptos": {"search", "concepts"},
                "Clima": {"weather"},
                "Tipo de cambio": {"exchange"},
                "Lugares": {"places"},
            },
        ),
    ],
)
def test_group_and_individual_choices_sync_both_ways(show, group, mapping):
    dialog = show(categories=())
    dialog.advanced_toggle.click()
    boxes = {b.text(): b for b in dialog.advanced_panel.findChildren(QCheckBox)}
    master = getattr(dialog, group)
    assert not master.isChecked()
    master.click()
    assert set(dialog.preferences().categories) == set.union(*mapping.values())
    assert all(boxes[name].isChecked() for name in mapping)
    master.click()
    assert not any(boxes[name].isChecked() for name in mapping)
    for name, keys in mapping.items():
        boxes[name].click()
        assert master.isChecked() and set(dialog.preferences().categories) == keys
        assert dialog.preferences().web == (group == "web")
        boxes[name].click()
        assert not master.isChecked() and not dialog.preferences().categories
        assert not dialog.preferences().web
