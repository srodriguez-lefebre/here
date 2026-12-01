import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import UUID

import pytest
import soundfile as sf
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from here.application.recovery import RecoveryService
from here.config import paths, settings
from here.memory.artifacts import normalized_origin, read_pending_intent
from here.memory.service import MemoryService, OwnershipBusy
from here.output.ownership import FileLease
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session, write_json
from test_copilot_legacy_catalog_failure import OPAQUE_ID, _failed_session


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.delenv("HERE_DATA_DIR")
    monkeypatch.delenv("HERE_ENV_FILE")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user"))
    project = tmp_path / "development"
    project.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", project)

    source = tmp_path / DATA_ROOT_RELOCATION["old_root"]
    fixed_file = tmp_path / "user" / "here" / "settings.json"
    fixed_file.parent.mkdir(parents=True)
    fixed_file.write_text(
        json.dumps({"schema_version": 1, "data_dir": str(source), "accent": "#123456"}),
        encoding="utf-8",
    )
    memory = MemoryService(source)
    origin = make_session(
        source / "sessions" / DATA_ROOT_RELOCATION["session_origin"], meeting_id=MEETING_ID
    )
    assert memory.ingest_session(origin.directory).status == "inserted"
    return memory, fixed_file, project


def _migrate(memory, fixed_file, target, **options):
    from here.application.migration import MigrateDataRoot

    @contextmanager
    def admission(source, destination):
        # Isolated admission driver for the core operation. Product entrypoints
        # must supply their own cross-process admission and drain coordination.
        assert source == memory.data_dir.resolve(strict=True)
        assert destination == target.resolve()
        lease = FileLease(fixed_file.parent / "synthetic-migration-admission.lock")
        try:
            yield
        finally:
            lease.close()

    return MigrateDataRoot(memory, admission=admission).run(target, **options)


def _retained(memory, fixed_file, original):
    assert fixed_file.read_bytes() == original
    assert paths.get_data_dir() == memory.data_dir
    assert MemoryService(memory.data_dir).get_meeting(MEETING_ID).segments


def test_relocation_fixture_has_published_catalog_and_audio(library):
    memory, fixed_file, _ = library
    assert json.loads(fixed_file.read_bytes())["data_dir"] == str(memory.data_dir)
    published = MemoryService(memory.data_dir).get_meeting(MEETING_ID)
    assert published.revisions
    assert published.segments
    assert (memory.data_dir / published.audio_assets[0].relative_path).read_bytes()


@pytest.mark.parametrize("prior", ["library", "development"])
@pytest.mark.parametrize("decoy", [False, True])
def test_verified_snapshot_activates_same_preferences_and_keeps_original_evidence(
    library, tmp_path, monkeypatch, prior, decoy
):
    memory, fixed_file, project = library
    monkeypatch.setattr(sys, "frozen", prior == "library", raising=False)
    dotenv = (memory.data_dir if prior == "library" else project) / ".env"
    prior_contents = b"OPENAI_API_KEY=synthetic-prior\n"
    dotenv.write_bytes(prior_contents)
    new_root = tmp_path / DATA_ROOT_RELOCATION["new_root"]
    destination_dotenv = new_root / ".env"
    if decoy:
        new_root.mkdir()
        destination_dotenv.write_bytes(b"OPENAI_API_KEY=synthetic-decoy\n")

    original_detail = memory.get_meeting(MEETING_ID)
    audio = original_detail.audio_assets[0].relative_path
    original_audio = (memory.data_dir / audio).read_bytes()
    origin_path = Path("sessions") / DATA_ROOT_RELOCATION["session_origin"]
    original_artifacts = {
        path.name: path.read_bytes() for path in (memory.data_dir / origin_path).iterdir()
    }

    assert _migrate(memory, fixed_file, new_root).status == "completed"

    alternate_cwd = tmp_path / "different-cwd"
    alternate_cwd.mkdir()
    monkeypatch.chdir(alternate_cwd)
    assert paths.get_data_dir() == new_root
    assert paths.get_env_file() == dotenv
    assert settings.require_provider_key() == "synthetic-prior"
    assert settings.get_settings().TRANSCRIPTIONS_DIR == new_root / "sessions"
    saved = json.loads(fixed_file.read_bytes())
    assert saved["accent"] == "#123456"
    assert saved["data_dir"] == str(new_root)
    assert b"synthetic-prior" not in fixed_file.read_bytes()
    assert dotenv.read_bytes() == prior_contents
    assert not (new_root / "settings.json").exists()
    if decoy:
        assert destination_dotenv.read_bytes() == b"OPENAI_API_KEY=synthetic-decoy\n"
    else:
        assert not destination_dotenv.exists()

    migrated = MemoryService(new_root).get_meeting(MEETING_ID)
    assert migrated.meeting == original_detail.meeting
    assert migrated.revisions == original_detail.revisions
    assert migrated.segments == original_detail.segments
    assert migrated.audio_assets == original_detail.audio_assets
    for root in (memory.data_dir, new_root):
        assert (root / audio).read_bytes() == original_audio
        assert {
            path.name: path.read_bytes() for path in (root / origin_path).iterdir()
        } == original_artifacts

    explicit = tmp_path / "operator.env"
    explicit.write_text("OPENAI_API_KEY=synthetic-operator\n", encoding="utf-8")
    monkeypatch.setenv("HERE_ENV_FILE", str(explicit))
    assert paths.get_env_file() == explicit
    assert settings.require_provider_key() == "synthetic-operator"
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-process")
    assert settings.require_provider_key() == "synthetic-process"
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("HERE_ENV_FILE")
    assert settings.require_provider_key() == "synthetic-prior"


def test_missing_admission_blocks_before_destination_or_anchor_write(library, tmp_path):
    from here.application.migration import MigrateDataRoot

    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    original_mtime = fixed_file.stat().st_mtime_ns
    anchor_entries = set(fixed_file.parent.iterdir())
    destination = tmp_path / "destination"

    assert MigrateDataRoot(memory).run(destination).status == "blocked"
    assert not destination.exists()
    assert set(fixed_file.parent.iterdir()) == anchor_entries
    assert fixed_file.stat().st_mtime_ns == original_mtime
    _retained(memory, fixed_file, original)


def test_late_destination_sidecar_blocks_activation_and_preserves_old_settings(library, tmp_path):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    destination = tmp_path / "destination"
    database = destination / "library.sqlite3"
    sidecar = destination / "library.sqlite3-journal"
    injected = b"synthetic late destination write"

    def insert_sidecar(update):
        if update.phase == "activate":
            assert database.is_file(), "the target database must already be published"
            assert fixed_file.read_bytes() == original
            assert not sidecar.exists()
            sidecar.write_bytes(injected)

    result = _migrate(memory, fixed_file, destination, progress=insert_sidecar)

    assert sidecar.read_bytes() == injected
    assert result.status == "blocked"
    assert not database.exists()
    _retained(memory, fixed_file, original)


def test_legacy_origin_keeps_allocated_identity_and_exact_files_across_two_moves(library, tmp_path):
    memory, fixed_file, _ = library
    relative = Path("sessions") / "legacy-native"
    old_root = memory.data_dir
    source = make_session(old_root / relative, meeting_id=None)
    before = {path.name: path.read_bytes() for path in source.directory.iterdir()}
    assert "meeting_id" not in json.loads(before["session.json"])
    initial = memory.ingest_session(source.directory)
    assert initial.status == "inserted"
    allocated = initial.meeting_id
    assert allocated and allocated != MEETING_ID
    published = memory.get_meeting(allocated)
    assert published.revisions and published.audio_assets

    retained = [old_root]
    for destination in (tmp_path / "first-destination", tmp_path / "second-destination"):
        assert _migrate(memory, fixed_file, destination).status == "completed"
        assert paths.get_data_dir() == destination
        memory = MemoryService(destination)
        assert memory.get_meeting(allocated) == published
        relocated = destination / relative
        replay = memory.ingest_session(relocated)
        assert (replay.status, replay.meeting_id) == ("unchanged", allocated)
        database_url = (destination / "library.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database_url, uri=True)) as connection:
            identities = {row[0] for row in connection.execute("SELECT id FROM meetings")}
            assert identities == {MEETING_ID, allocated}
        retained.append(destination)
        for root in retained:
            assert {path.name: path.read_bytes() for path in (root / relative).iterdir()} == before


def test_relocation_preserves_opaque_legacy_retry_identity_and_native_bytes(library, tmp_path):
    memory, fixed_file, _ = library
    relative = Path("sessions") / "opaque-legacy"
    source = _failed_session(memory.data_dir / relative, OPAQUE_ID)
    before = {path.name: path.read_bytes() for path in source.directory.iterdir()}
    assert json.loads(before["session.json"])["meeting_id"] == OPAQUE_ID

    identity, revision = memory.prepare_retry(source.directory, OPAQUE_ID)
    assert str(UUID(identity)) == identity and identity != OPAQUE_ID
    assert memory.retry_parent(source.directory, OPAQUE_ID) == (identity, revision)
    published = memory.get_meeting(identity)
    assert published.meeting.active_revision_id == revision
    assert published.audio_assets
    assert {path.name: path.read_bytes() for path in source.directory.iterdir()} == before

    destination = tmp_path / "destination"
    assert _migrate(memory, fixed_file, destination).status == "completed"
    assert paths.get_data_dir() == destination
    migrated = MemoryService(destination, sessions_root=destination / "sessions")
    relocated = destination / relative
    assert migrated.retry_parent(relocated, OPAQUE_ID) == (identity, revision)
    assert migrated.prepare_retry(relocated, OPAQUE_ID) == (identity, revision)
    assert migrated.get_meeting(identity) == published
    url = (destination / "library.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(url, uri=True)) as connection:
        assert {row[0] for row in connection.execute("SELECT id FROM meetings")} == {
            MEETING_ID,
            identity,
        }
        assert connection.execute(
            "SELECT id FROM transcript_revisions WHERE meeting_id=?", (identity,)
        ).fetchall() == [(revision,)]
    for directory in (source.directory, relocated):
        assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_pending_native_publication_in_declared_external_root_blocks_activation(
    library, tmp_path, monkeypatch
):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    external_root = tmp_path / "external-sessions"
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(external_root))
    external = make_session(external_root / "unpublished-native", meeting_id=OTHER_MEETING_ID)
    marker = external.directory / "memory_pending.json"
    write_json(marker, {"schema_version": 1, "meeting_id": OTHER_MEETING_ID, "revision_of": None})
    assert read_pending_intent(external.directory, OTHER_MEETING_ID).intent == "ingest"
    before = {path.name: path.read_bytes() for path in external.directory.iterdir()}
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        assert (
            connection.execute("SELECT 1 FROM pending_operations WHERE phase='prepared'").fetchone()
            is None
        )
        assert (
            connection.execute("SELECT 1 FROM meetings WHERE id=?", (OTHER_MEETING_ID,)).fetchone()
            is None
        )
    MemoryService.check_owner(memory.data_dir, OTHER_MEETING_ID)
    assert not (external_root / ".capture_owners").exists()

    memory = MemoryService(memory.data_dir, sessions_root=external_root)
    destination = tmp_path / "destination"
    result = _migrate(memory, fixed_file, destination)

    assert {path.name: path.read_bytes() for path in external.directory.iterdir()} == before
    assert result.status == "blocked"
    assert not destination.exists()
    _retained(memory, fixed_file, original)


@pytest.fixture
def unregistered_retry(library):
    memory, _, _ = library
    sessions = memory.data_dir / "sessions"
    source = _failed_session(sessions / "unregistered-retry", OTHER_MEETING_ID)
    recovery = RecoveryService(sessions, memory_service=memory)
    (candidate,) = [found for found in recovery.discover() if found.session_dir == source.directory]
    assert candidate.capture_id == OTHER_MEETING_ID
    assert candidate.status == "failed"
    assert candidate.can_retry
    assert not (source.directory / "memory_pending.json").exists()
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        assert (
            connection.execute(
                "SELECT 1 FROM ingest_sources WHERE origin_path=? OR meeting_id=?",
                (normalized_origin(source.directory), OTHER_MEETING_ID),
            ).fetchone()
            is None
        )
        assert (
            connection.execute("SELECT 1 FROM meetings WHERE id=?", (OTHER_MEETING_ID,)).fetchone()
            is None
        )
    before = {path.name: path.read_bytes() for path in source.directory.iterdir()}
    assert before["session.json"] and before["audio.wav"]
    return source, recovery, candidate, before


def test_unregistered_retryable_native_session_blocks_activation(
    library, unregistered_retry, tmp_path
):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    source, recovery, candidate, before = unregistered_retry
    destination = tmp_path / "destination"
    result = _migrate(memory, fixed_file, destination)

    assert {path.name: path.read_bytes() for path in source.directory.iterdir()} == before
    assert result.status == "blocked"
    assert not destination.exists()
    _retained(memory, fixed_file, original)
    assert candidate in recovery.discover()


def test_temporary_native_recovery_audio_open_failure_blocks_activation(
    library, unregistered_retry, tmp_path, monkeypatch
):
    class AudioOpenError(RuntimeError):
        """Simulate an operational decoder error while opening valid local audio."""

    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    source, recovery, candidate, before = unregistered_retry
    destination = tmp_path / "destination"
    audio = source.directory / "audio.wav"
    info = sf.info
    attempts = []

    def fail_open(path, *args, **kwargs):
        if Path(path) == audio:
            attempts.append(path)
            raise AudioOpenError("Synthetic temporary audio sharing failure")
        return info(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(sf, "info", fail_open)
        result = _migrate(memory, fixed_file, destination)

    assert attempts
    assert result.status == "blocked"
    assert not destination.exists()
    _retained(memory, fixed_file, original)
    assert {path.name: path.read_bytes() for path in source.directory.iterdir()} == before
    assert candidate in recovery.discover()


def test_override_blocks_before_touching_destination(library, tmp_path, monkeypatch):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    destination = tmp_path / "destination"
    monkeypatch.setenv("HERE_DATA_DIR", str(memory.data_dir))
    assert _migrate(memory, fixed_file, destination).status == "blocked"
    assert not destination.exists()
    _retained(memory, fixed_file, original)


@pytest.mark.parametrize("location", ["installed", "installed-child", "alias", "nested-source"])
def test_unsafe_destination_is_rejected_before_staging(library, tmp_path, monkeypatch, location):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    installation = tmp_path / "installed"
    installation.mkdir()
    executable = installation / "here.exe"
    executable.write_bytes(b"synthetic executable marker")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    if location == "alias":
        alias = tmp_path / "alias"
        try:
            alias.symlink_to(installation, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("directory symlink creation unavailable")
        target = alias / "nested"
    elif location == "nested-source":
        target = memory.data_dir / "nested"
    elif location == "installed-child":
        target = installation / "nested"
    else:
        target = installation

    assert _migrate(memory, fixed_file, target).status == "blocked"
    assert list(installation.iterdir()) == [executable]
    if target != installation:
        assert not target.exists()
    _retained(memory, fixed_file, original)


def test_windows_redirect_metadata_blocks_move_before_admission(library, tmp_path, monkeypatch):
    from here.application.migration import MigrateDataRoot

    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    parent = tmp_path / "destination-parent"
    parent.mkdir()
    target = parent / "destination"
    lstat = Path.lstat
    parent_info = lstat(parent)

    def lstat_with_redirect(path):
        if path == parent:
            return SimpleNamespace(
                st_mode=parent_info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            )
        return lstat(path)

    def unexpected_admission(source, destination):
        pytest.fail("A rejected destination must not reach migration admission")

    # Exercise Windows metadata handling without requiring symlink privileges.
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", lstat_with_redirect)
        result = MigrateDataRoot(memory, admission=unexpected_admission).run(target)

    assert result.status == "blocked", result
    assert list(parent.iterdir()) == []
    _retained(memory, fixed_file, original)


def test_settings_activation_failure_keeps_old_preferences_and_operable_root(
    library, tmp_path, monkeypatch
):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    replace = os.replace
    reached_activation = []

    def fail_activation(src, dst, *args, **kwargs):
        if Path(dst) == fixed_file:
            reached_activation.append(True)
            raise PermissionError("synthetic fixed preferences replace failure")
        return replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_activation)
        assert _migrate(memory, fixed_file, tmp_path / "destination").status == "failed"

    assert reached_activation
    _retained(memory, fixed_file, original)


def test_post_activation_settings_lease_close_failure_keeps_verified_destination(
    library, tmp_path, monkeypatch
):
    memory, fixed_file, _ = library
    destination = tmp_path / "destination"
    published = memory.get_meeting(MEETING_ID)
    audio = published.audio_assets[0].relative_path
    audio_bytes = (memory.data_dir / audio).read_bytes()
    settings_lock = fixed_file.with_name("settings.lock")
    close = FileLease.close
    faults = []

    def fail_after_real_close(lease):
        close(lease)
        if lease.path != settings_lock:
            return
        saved = json.loads(fixed_file.read_bytes())
        if saved["data_dir"] == str(destination):
            assert (destination / "library.sqlite3").is_file()
            faults.append(lease.path)
            raise OSError("synthetic settings lease cleanup failure after activation")

    with monkeypatch.context() as patch:
        patch.setattr(FileLease, "close", fail_after_real_close)
        result = _migrate(memory, fixed_file, destination)

    assert faults == [settings_lock]
    assert paths.get_data_dir() == destination
    assert (destination / "library.sqlite3").is_file(), "activation rolled back committed data"
    assert (destination / audio).read_bytes() == audio_bytes
    assert MemoryService(destination).get_meeting(MEETING_ID) == published
    assert MemoryService(memory.data_dir).get_meeting(MEETING_ID) == published
    assert (memory.data_dir / audio).read_bytes() == audio_bytes
    assert result.status == "completed"
    assert result.message


def test_cancellation_before_activation_keeps_old_root(library, tmp_path):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    cancellation = Event()
    notifications = []

    def cancel_on_progress(update):
        notifications.append(update)
        assert fixed_file.read_bytes() == original
        cancellation.set()

    report = _migrate(
        memory,
        fixed_file,
        tmp_path / "destination",
        progress=cancel_on_progress,
        cancellation=cancellation,
    )
    assert report.status == "cancelled"
    assert notifications
    _retained(memory, fixed_file, original)


def test_drift_after_managed_audio_copy_blocks_activation(library, tmp_path, monkeypatch):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    asset = memory.get_meeting(MEETING_ID).audio_assets[0]
    source_audio = memory.data_dir / asset.relative_path
    original_audio = source_audio.read_bytes()
    copy2 = shutil.copy2
    drifted = Event()

    def copy_then_change_source(src, dst, *args, **kwargs):
        result = copy2(src, dst, *args, **kwargs)
        if Path(src) == source_audio and not drifted.is_set():
            source_audio.write_bytes(original_audio[:-1] + bytes([original_audio[-1] ^ 1]))
            drifted.set()
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copy2", copy_then_change_source)
            report = _migrate(memory, fixed_file, tmp_path / "destination")
        assert drifted.is_set(), "the copy fault must run after the managed audio was copied"
        assert report.status in {"blocked", "failed"}
        assert source_audio.read_bytes() != original_audio
    finally:
        source_audio.write_bytes(original_audio)
    _retained(memory, fixed_file, original)


_CAPTURE_OWNER = """
import sys
import time
from pathlib import Path
from types import ModuleType

source, root, identity, ready, release = sys.argv[1:]
here = ModuleType("here")
here.__path__ = [source]
sys.modules["here"] = here
from here.memory.service import MemoryService

memory = MemoryService(Path(root))
memory.begin_capture(identity)
Path(ready).touch()
try:
    deadline = time.monotonic() + 25
    while not Path(release).exists() and time.monotonic() < deadline:
        time.sleep(0.02)
finally:
    memory.finish_capture(identity, discard=True)
"""


def test_live_capture_blocks_then_cooperative_release_allows_migration(library, tmp_path):
    memory, fixed_file, _ = library
    original = fixed_file.read_bytes()
    ready = tmp_path / "owner-ready"
    release = tmp_path / "owner-release"
    destination = tmp_path / "destination"
    with subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            _CAPTURE_OWNER,
            str(Path(__file__).resolve().parents[1] / "src"),
            str(memory.data_dir),
            OTHER_MEETING_ID,
            str(ready),
            str(release),
        ],
        cwd=tmp_path,
    ) as owner:
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and owner.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists(), "synthetic capture owner did not acquire its lease"
            with pytest.raises(OwnershipBusy):
                MemoryService.check_owner(memory.data_dir, OTHER_MEETING_ID)

            assert _migrate(memory, fixed_file, destination).status == "blocked"
            assert not destination.exists()
            assert owner.poll() is None
            with pytest.raises(OwnershipBusy):
                MemoryService.check_owner(memory.data_dir, OTHER_MEETING_ID)
            _retained(memory, fixed_file, original)
        finally:
            release.touch()
        assert owner.wait(timeout=10) == 0

    MemoryService.check_owner(memory.data_dir, OTHER_MEETING_ID)
    assert _migrate(memory, fixed_file, destination).status == "completed"
    assert paths.get_data_dir() == destination
