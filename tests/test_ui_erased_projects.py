"""Whole-library erasure must revoke the live desktop state as well as files."""

import pytest
from here.intelligence.assistant_types import Preferences
from here.memory.projects import ProjectStore
from here.ui.assistant_preferences import project_file, save
from here.ui.gui import create_production_desktop
from PySide6.QtWidgets import QApplication
from test_application_migration import library as library
from test_ui_m5_whole_library_deletion import CONFIRM_ERASURE, _answer, _ask_to_erase
from test_ui_settings import _activate, _visible_labels


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize("general", [False, True], ids=["custom-project", "general"])
def test_whole_library_erasure_resets_desktop_projects_and_halo_consent(
    library, general, qtbot, monkeypatch, tmp_path
):
    memory, *_ = library
    root = memory.data_dir
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "desktop.ini"))
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: None))
    store = ProjectStore(root)
    store.configure("general", name="Synthetic personal", glossary="Old vocabulary")
    other = store.create("Synthetic work", glossary="Old vocabulary")
    selected = "general" if general else other
    prefs = Preferences(enabled=True, web=True, ai=True, city="Synthetic city")
    for project in ("general", other):
        assert save(project_file(root, project), prefs)

    desktop = create_production_desktop()
    desktop.show()
    home = desktop.main_window
    capture, library_box = home.project_bar.selector, home.library.project_selector
    capture.setCurrentIndex(capture.findData(selected))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert capture.currentData() == library_box.currentData() == selected
    assert home.capture_options()["glossary"] == "Old vocabulary"
    assert desktop.assistant is not None and desktop.assistant.project == selected
    assert desktop.assistant.prefs == prefs

    _activate(qtbot, r"^ajustes(?:…|\.\.\.)?$")
    settings = QApplication.activeModalWidget()
    assert settings is not None
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    confirmation = _ask_to_erase(qtbot, settings)
    _answer(qtbot, desktop, confirmation, CONFIRM_ERASURE)
    assert "Borrado de la biblioteca completado" in _visible_labels()
    assert not any(project_file(root, key).exists() for key in ("general", other))
    settings.close()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)

    def choices(box):
        return [(box.itemData(i), box.itemText(i)) for i in range(box.count())]

    assert {
        "capture": choices(capture),
        "library": choices(library_box),
        "selection": (capture.currentData(), library_box.currentData(), home.current_project_id),
        "glossary": home.capture_options()["glossary"],
        "assistant_project": desktop.assistant.project,
        "assistant_consent": desktop.assistant.prefs,
    } == {
        "capture": [("general", "General")],
        "library": [("general", "General")],
        "selection": ("general", "general", "general"),
        "glossary": "",
        "assistant_project": "general",
        "assistant_consent": Preferences(),
    }
