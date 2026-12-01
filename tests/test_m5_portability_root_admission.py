"""Portable jobs fence relocation before root I/O and through their real cleanup."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import pytest
from fixtures.m5_portability_job_cleanup import JobCleanupBarrier
from fixtures.m5_portability_relocation_cases import make_portability_relocation_cases
from here import cli, distribution, entrypoints
from here.application.composition import RootAdmission, RootAdmissionError
from here.application.migration import MigrateDataRoot
from here.config.paths import get_data_dir, get_preferences_path
from here.config.preferences import PreferencesService
from here.memory import service as memory_module
from here.memory.portability import ExportCancelled, ImportCancelled, PortabilityService
from here.memory.service import MemoryService, NotFound
from here.output.export_binding import WindowsExportSibling
from here.output.ownership import LeaseBusy
from here.ui import contract as ui_contract
from here.ui.gui import create_production_desktop
from loguru import logger
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session


@dataclass(frozen=True)
class Library:
    memory: MemoryService
    source: Path
    target: Path
    archive: Path
    output: Path

    def mover(self) -> MigrateDataRoot:
        return MigrateDataRoot(self.memory, admission=RootAdmission().relocation)


@pytest.fixture
def library(tmp_path_factory, monkeypatch):
    # Leave room for the nested managed paths used by import and relocation on Windows.
    tmp_path = tmp_path_factory.mktemp("pa")
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "desktop.ini"))
    source, target = tmp_path / "active", tmp_path / "destination"
    target.mkdir()
    PreferencesService().update(data_dir=source)
    resident = make_session(source / "sessions" / "resident", meeting_id=OTHER_MEETING_ID)
    memory = MemoryService(source)
    assert memory.ingest_session(resident.directory).status == "inserted"
    cases = make_portability_relocation_cases(tmp_path / "inputs")
    output = tmp_path / "exports"
    output.mkdir()
    return Library(memory, source, target, cases.included_archive, output)


def _destination(library, job):
    return library.output / ("meeting.md" if job == "markdown" else "meeting.here.zip")


def _operation(desktop, library, job, cancellation, progress):
    controller = desktop.controller
    if job == "import":
        return controller.import_meetings(library.archive, progress, cancellation)
    destination = _destination(library, job)
    if job == "markdown":
        return controller.export_meeting_markdown(OTHER_MEETING_ID, destination, cancellation)
    return controller.export_meetings(
        (OTHER_MEETING_ID,), destination, False, progress, cancellation
    )


def _relocation_excluded(library):
    try:
        with RootAdmission().relocation(library.source, library.target):
            return False
    except LeaseBusy:
        return True


def _patch_finalizer(patch, library, job, close):
    """Observe only the live file for this export or the ZIP for this input."""
    streams = []

    if job == "import":
        original = ZipFile.__exit__

        def exit_archive(archive, *exc):
            stream = getattr(archive.fp, "_stream", None)
            if stream is None or Path(stream.name) != library.archive:
                return original(archive, *exc)
            streams.append(stream)
            return close(
                lambda: not stream.closed and archive.fp is not None,
                lambda: original(archive, *exc),
                lambda: archive.fp is None,
            )

        patch.setattr(ZipFile, "__exit__", exit_archive)
    else:
        original = WindowsExportSibling._close
        destination = _destination(library, job)

        def close_sibling(sibling):
            if sibling._destination != destination or sibling._file is None:
                return original(sibling)
            return close(
                lambda: sibling._file is not None,
                lambda: original(sibling),
                lambda: sibling._file is None,
            )

        patch.setattr(WindowsExportSibling, "_close", close_sibling)
    return streams


def _finish_move(library):
    result = library.mover().run(library.target)
    assert result.status == "completed", result
    assert PreferencesService().load().data_dir == library.target
    assert MemoryService(library.target).get_meeting(OTHER_MEETING_ID).segments


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize("job", ["zip", "markdown", "import"])
@pytest.mark.parametrize("cancel", [False, True], ids=["success", "cancel"])
def test_move_blocks_while_portability_job_closes_resources(
    library, qtbot, monkeypatch, job, cancel
):
    desktop = create_production_desktop()
    qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=10000)
    outcomes = {}
    desktop.jobs.finished.connect(
        lambda identity, _kind, value, error: outcomes.update({identity: (value, error)})
    )
    barrier = JobCleanupBarrier(timeout=30)
    cancelled = Event()
    finalizers = []

    def close(is_open, original, is_closed):
        # Record both sides of the real finalizer, including cleanup on failure.
        opened = is_open()
        stage = tuple((library.source / ".staging").glob("import-*"))
        result = barrier.close(original)
        finalizers.append((opened, is_closed(), stage))
        return result

    def progress(_bytes):
        if cancel:
            cancelled.set()

    def drain():
        qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=15000)

    with monkeypatch.context() as patch:
        streams = _patch_finalizer(patch, library, job, close)
        if cancel and job == "markdown":
            open_stream = WindowsExportSibling.open_stream

            @contextmanager
            def cancel_after_write(sibling):
                with open_stream(sibling) as stream:
                    yield stream
                if sibling._destination == _destination(library, job):
                    cancelled.set()

            patch.setattr(WindowsExportSibling, "open_stream", cancel_after_write)

        with barrier.release_and_drain(drain):
            request = desktop.jobs.submit(
                "synthetic-portability",
                lambda: _operation(desktop, library, job, cancelled.is_set, progress),
            )
            assert request is not None
            qtbot.waitUntil(barrier.entered.is_set, timeout=15000)
            assert desktop.jobs.busy
            settings_before = get_preferences_path().read_bytes()
            excluded = _relocation_excluded(library)
            phases = []
            blocked = library.mover().run(library.target, progress=phases.append)
            settings_after = get_preferences_path().read_bytes()
            destination_entries = list(library.target.iterdir())

    assert finalizers == [(True, True, ())]
    if job == "import":
        (stream,) = streams
        assert stream.closed
    result, error = outcomes[request]
    if cancel:
        assert cancelled.is_set()
        assert isinstance(error, ImportCancelled if job == "import" else ExportCancelled), error
        assert result is None
        assert not list(library.output.iterdir())
        with pytest.raises(NotFound):
            library.memory.get_meeting(MEETING_ID)
    elif job == "import":
        assert error is None, error
        assert [(item.meeting_id, item.status) for item in result.meetings] == [
            (MEETING_ID, "inserted")
        ]
    else:
        assert error is None, error
        assert result.path == _destination(library, job)
        assert list(library.output.iterdir()) == [result.path]

    assert not list((library.source / ".staging").glob("import-*"))
    assert not list((library.source / ".exports").glob("*.json"))
    assert (
        excluded,
        blocked.status,
        phases,
        settings_after,
        destination_entries,
    ) == (True, "blocked", [], settings_before, []), (
        "Relocation must be excluded while the portable worker still owns its live handle"
    )
    assert not _relocation_excluded(library)
    _finish_move(library)


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.parametrize("job", ["zip", "markdown", "import"])
def test_stale_desktop_rejects_portability_before_root_io(library, qtbot, monkeypatch, job):
    desktop = create_production_desktop()
    qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=10000)
    _finish_move(library)

    io_calls = []

    def observe(owner, name):
        original = getattr(owner, name)

        def observed(*args, **kwargs):
            io_calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, observed)

    observe(ui_contract, "open_library")
    observe(memory_module, "open_library")
    observe(MemoryService, "_portable_export_view")
    observe(MemoryService, "_portable_import_stage")
    observe(memory_module, "open_export_sibling")

    if job == "import":
        # A standalone inspection of the external archive needs no active library.
        summary = PortabilityService(library.memory).inspect(library.archive)
        assert summary.manifest.meeting_ids == (MEETING_ID,)
        assert not io_calls

    outcomes = {}
    desktop.jobs.finished.connect(
        lambda identity, _kind, value, error: outcomes.update({identity: (value, error)})
    )
    try:
        request = desktop.jobs.submit(
            "synthetic-stale-portability",
            lambda: _operation(desktop, library, job, lambda: False, lambda _: None),
        )
        assert request is not None
    finally:
        qtbot.waitUntil(lambda: not desktop.jobs.busy, timeout=15000)

    result, error = outcomes[request]
    assert (
        isinstance(error, RootAdmissionError),
        io_calls,
        list(library.output.iterdir()),
    ) == (True, [], []), f"Stale {job} reached root I/O or accepted work: {error!r}"
    assert result is None


@pytest.mark.parametrize("job", ["zip", "import"])
def test_cli_portability_keeps_pinned_root_until_teardown(library, monkeypatch, job):
    args = (
        ["export", OTHER_MEETING_ID, "--out", str(_destination(library, job)), "--no-audio"]
        if job == "zip"
        else ["import", str(library.archive), "--json"]
    )
    monkeypatch.setattr("sys.argv", ["here", "meetings", *args])
    monkeypatch.setattr(distribution, "ApplicationMutex", nullcontext)
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    observations = []

    def observe(phase):
        observations.append((phase, get_data_dir(), _relocation_excluded(library)))

    def before_root_io(owner, name):
        original = getattr(owner, name)

        def observed(*args, **kwargs):
            observe("before root I/O")
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, observed)

    if job == "zip":
        before_root_io(cli, "_resolve_meeting")
    else:
        before_root_io(MemoryService, "_portable_import_stage")

    def close(is_open: Callable[[], bool], original, is_closed: Callable[[], bool]):
        assert is_open()
        observe("live finalizer")
        result = original()
        assert is_closed()
        return result

    original_emit = cli.emit

    def emit(*args, **kwargs):
        if job == "import":
            (stream,) = streams
            assert stream.closed
        observe("report")
        return original_emit(*args, **kwargs)

    streams = _patch_finalizer(monkeypatch, library, job, close)
    monkeypatch.setattr(cli, "emit", emit)
    try:
        with pytest.raises(SystemExit) as done:
            entrypoints.cli_main()
        assert done.value.code == 0
    finally:
        logger.remove()

    assert observations == [
        (phase, library.source, True) for phase in ("before root I/O", "live finalizer", "report")
    ]
    assert not _relocation_excluded(library)
    _finish_move(library)
