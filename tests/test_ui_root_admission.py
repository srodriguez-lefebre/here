from pathlib import Path
from threading import Event

import pytest

from here.application.composition import RootAdmission
from here.application.recovery import RecoveryService
from here.config.preferences import PreferencesService
from here.memory import service as memory_module
from here.memory.database import LibraryError
from here.memory.models import MeetingQuery
from here.output.ownership import LeaseBusy
from here.ui import contract as ui_contract
from here.ui.gui import create_production_desktop

pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def desktop_roots(monkeypatch, tmp_path):
    # Normal production composition with no process override pinning the old catalog.
    source = tmp_path / "source"
    target = tmp_path / "destination"
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "visual.ini"))
    PreferencesService().update(data_dir=source)
    return source, target


def _relocation_is_blocked(source: Path, target: Path) -> bool:
    try:
        with RootAdmission().relocation(source, target):
            return False
    except LeaseBusy:
        return True


def test_production_startup_admits_before_initial_catalog_open(
    desktop_roots, monkeypatch, qtbot
):
    source, target = desktop_roots
    original = memory_module.open_library
    attempts = []

    def observe_open(data_dir, *args, **kwargs):
        if Path(data_dir) == source and not attempts:
            attempts.append(_relocation_is_blocked(source, target))
        return original(data_dir, *args, **kwargs)

    monkeypatch.setattr(memory_module, "open_library", observe_open)
    desktop = create_production_desktop()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert attempts, "Production startup did not reach the first real catalog open"
    assert attempts == [True], "Startup opened the catalog without excluding relocation"
    assert not _relocation_is_blocked(source, target)


def test_desktop_recovery_owns_root_until_worker_cleanup(desktop_roots, monkeypatch, qtbot):
    source, target = desktop_roots
    original = RecoveryService.discover
    entered = Event()
    allow_discovery = Event()
    cleaning_up = Event()
    allow_cleanup = Event()

    def observed_discovery(recovery):
        entered.set()
        try:
            if not allow_discovery.wait(10):
                raise RuntimeError("Recovery discovery test timed out")
            return original(recovery)
        finally:
            cleaning_up.set()
            if not allow_cleanup.wait(10):
                raise RuntimeError("Recovery cleanup test timed out")

    monkeypatch.setattr(RecoveryService, "discover", observed_discovery)
    try:
        desktop = create_production_desktop()
        qtbot.waitUntil(entered.is_set)
        blocked_during_discovery = _relocation_is_blocked(source, target)
        allow_discovery.set()
        qtbot.waitUntil(cleaning_up.is_set)
        blocked_during_cleanup = _relocation_is_blocked(source, target)
    finally:
        allow_discovery.set()
        allow_cleanup.set()

    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert not _relocation_is_blocked(source, target), "Finished recovery leaked its root lease"
    assert (blocked_during_discovery, blocked_during_cleanup) == (True, True)


def test_stale_production_desktop_refuses_catalog_query_after_activation(
    desktop_roots, monkeypatch, qtbot, tmp_path
):
    source, target = desktop_roots
    desktop = create_production_desktop()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    query = MeetingQuery()
    desktop.controller.list_meetings(query)

    # Represent cutover in another process. Use the real durable activation and
    # admission gate, without requiring the migration inventory in this fixture.
    preferences = PreferencesService()
    target.mkdir()
    with RootAdmission().relocation(source, target):
        preferences.activate_library(
            target, tmp_path / "absent.env", expected=preferences.load()
        )
    assert preferences.load().data_dir == target

    original = ui_contract.open_library
    opened = []

    def observe_open(data_dir, *args, **kwargs):
        opened.append(Path(data_dir))
        return original(data_dir, *args, **kwargs)

    monkeypatch.setattr(ui_contract, "open_library", observe_open)
    try:
        desktop.controller.list_meetings(query)
    except (LibraryError, LeaseBusy):
        assert not opened, "Stale desktop checked validity only after opening a catalog"
    else:
        pytest.fail("Stale desktop accepted a catalog query after root activation")
