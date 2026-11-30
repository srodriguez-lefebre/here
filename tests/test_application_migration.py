import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import pytest
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session

from here.config import paths, settings
from here.memory.service import MemoryService, OwnershipBusy
from here.output.ownership import FileLease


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
    def admission(source):
        # Isolated admission driver for the core operation. Product entrypoints
        # must supply their own cross-process admission and drain coordination.
        assert source == memory.data_dir.resolve(strict=True)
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
