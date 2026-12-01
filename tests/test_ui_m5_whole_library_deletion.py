"""Exercise confirmed R93 deletion through the production Settings entry."""

from pathlib import Path

import pytest
from fixtures.m5_whole_library_delete_cases import (
    WholeLibraryDeleteCases,
    make_whole_library_delete_cases,
)
from here.config.paths import configuration_paths
from here.ui.gui import create_production_desktop
from PySide6.QtWidgets import QApplication
from test_ui_library_settings_actions import CANCEL, CONFIRM, _catalog_rows, _confirmation_text
from test_ui_settings import _activate, _visible_labels

pytestmark = pytest.mark.usefixtures("owned_desktops")

ERASE_LIBRARY = r"^borrar mis datos(?:…|\.\.\.)?$"
CONFIRM_ERASURE = rf"(?:{CONFIRM}|{ERASE_LIBRARY})"


@pytest.fixture
def library_cases(tmp_path_factory, monkeypatch) -> WholeLibraryDeleteCases:
    # Real portable receipts have long paths even under this short synthetic root.
    return make_whole_library_delete_cases(tmp_path_factory.mktemp("r93"), monkeypatch)


def _settings(qtbot):
    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^ajustes(?:…|\.\.\.)?$")
    settings = QApplication.activeModalWidget()
    assert settings is not None, "Opening Ajustes must show the production Settings dialog"
    return desktop, settings


def _ask_to_erase(qtbot, settings):
    # R93's entry is separate from the existing selected-meeting action.
    _activate(qtbot, ERASE_LIBRARY)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() not in (None, settings))
    confirmation = QApplication.activeModalWidget()
    assert confirmation is not None
    disclosure = _confirmation_text(confirmation).casefold()
    assert "biblioteca" in disclosure and "copia" in disclosure
    return confirmation


def _answer(qtbot, desktop, confirmation, action) -> None:
    _activate(qtbot, action)
    qtbot.waitUntil(
        lambda: QApplication.activeModalWidget() is not confirmation and not desktop.jobs.busy,
        timeout=30_000,
    )


def _assert_unchanged(cases: WholeLibraryDeleteCases, root: Path) -> None:
    assert set(_catalog_rows(root, "SELECT id FROM meetings")) == {
        (meeting_id,) for meeting_id in cases.meeting_ids
    }
    assert _catalog_rows(root, "SELECT id FROM participants WHERE id=?", (cases.participant_id,))
    assert all(path.is_file() for path in cases.publications[root])
    assert cases.generated_backups[root].is_file()


def _assert_erased(cases: WholeLibraryDeleteCases, root: Path) -> None:
    # An empty catalog and a removed catalog both satisfy the inventory boundary.
    if (root / "library.sqlite3").is_file():
        assert not _catalog_rows(root, "SELECT id FROM meetings")
        assert not _catalog_rows(
            root, "SELECT id FROM participants WHERE id=?", (cases.participant_id,)
        )
    assert all(not path.exists() for path in cases.publications[root])
    assert not cases.generated_backups[root].exists()


def _assert_preserved(cases: WholeLibraryDeleteCases) -> None:
    for path, before in cases.preserved.items():
        assert path.read_bytes() == before, path
    paths = configuration_paths()
    assert paths.data_dir == cases.roots[-1]
    assert paths.env_file == cases.retained_dotenv


def test_settings_cancel_whole_library_deletion_keeps_inventory(library_cases, qtbot) -> None:
    desktop, settings = _settings(qtbot)
    managed_bytes = {
        path: path.read_bytes()
        for root in library_cases.roots
        for path in (*library_cases.publications[root], library_cases.generated_backups[root])
    }
    confirmation = _ask_to_erase(qtbot, settings)
    _answer(qtbot, desktop, confirmation, CANCEL)

    for root in library_cases.roots:
        _assert_unchanged(library_cases, root)
    assert all(path.read_bytes() == before for path, before in managed_bytes.items())
    _assert_preserved(library_cases)


def test_settings_confirm_whole_library_deletion_cleans_verified_roots(library_cases, qtbot) -> None:
    desktop, settings = _settings(qtbot)
    confirmation = _ask_to_erase(qtbot, settings)
    _answer(qtbot, desktop, confirmation, CONFIRM_ERASURE)

    for root in library_cases.roots:
        _assert_erased(library_cases, root)
    _assert_preserved(library_cases)


def test_settings_whole_library_deletion_reports_pending_and_retries(library_cases, qtbot) -> None:
    desktop, settings = _settings(qtbot)
    oldest, intermediate, active = library_cases.roots

    with library_cases.substitute_oldest_catalog() as decoy:
        decoy_before = decoy.read_bytes()
        confirmation = _ask_to_erase(qtbot, settings)
        _answer(qtbot, desktop, confirmation, CONFIRM_ERASURE)

        qtbot.waitUntil(lambda: "pendiente" in _visible_labels().casefold())
        assert decoy.read_bytes() == decoy_before
        _assert_unchanged(library_cases, oldest)
        _assert_erased(library_cases, intermediate)
        _assert_erased(library_cases, active)
        _assert_preserved(library_cases)

    confirmation = _ask_to_erase(qtbot, settings)
    _answer(qtbot, desktop, confirmation, CONFIRM_ERASURE)

    for root in library_cases.roots:
        _assert_erased(library_cases, root)
    _assert_preserved(library_cases)
