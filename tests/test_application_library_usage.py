import sqlite3
from contextlib import closing

import pytest
from memory_fixtures import MEETING_ID, make_session

from here.memory.service import MemoryService


@pytest.fixture
def published_library(tmp_path, monkeypatch):
    root = tmp_path / "library"
    external = tmp_path / "external-sessions"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(external))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user"))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")

    origin = make_session(external / "cli-output", meeting_id=MEETING_ID)
    memory = MemoryService(root, sessions_root=external)
    assert memory.ingest_session(origin.directory).status == "inserted"
    (asset,) = memory.get_meeting(MEETING_ID).audio_assets
    audio = root / asset.relative_path
    assert origin.audio.read_bytes() == audio.read_bytes()
    return memory, asset, audio


def test_disk_usage_reports_only_catalog_published_audio_and_managed_backups(published_library):
    memory, _, audio = published_library
    root = memory.data_dir
    database = root / "library.sqlite3"
    backup = root / "backups" / "library-v1-0123456789abcdef0123456789abcdef.sqlite3"
    backup.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(backup)) as target:
        source.backup(target)

    for decoy in (
        root / ".env",
        root / "library.sqlite3.spare",
        root / "backups" / "manual.sqlite3",
        audio.with_name("unregistered.wav"),
        root / "unrelated" / "nested" / "audio.wav",
    ):
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_bytes(b"synthetic unowned payload")

    # Keep SQLite's real local WAL sidecars alive while sampling size.
    with closing(sqlite3.connect(database)) as reader:
        reader.execute("SELECT id FROM meetings").fetchall()
        sidecars = tuple(
            root / name
            for name in ("library.sqlite3-wal", "library.sqlite3-shm", "library.sqlite3-journal")
        )
        library_bytes = database.stat().st_size + sum(
            path.stat().st_size for path in sidecars if path.is_file()
        )
        from here.application.library_usage import describe_library_usage

        usage = describe_library_usage(memory)

    assert usage.library_bytes == library_bytes
    assert usage.managed_audio_bytes == audio.stat().st_size
    assert usage.backup_bytes == backup.stat().st_size


def test_missing_catalog_audio_without_a_payload_contributes_zero(published_library):
    memory, asset, audio = published_library
    audio.unlink()
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        connection.execute("UPDATE audio_assets SET status='missing' WHERE id=?", (asset.id,))
        connection.commit()

    from here.application.library_usage import describe_library_usage

    assert describe_library_usage(memory).managed_audio_bytes == 0


def test_measuring_usage_does_not_create_a_missing_catalog(published_library):
    from here.application.library_usage import describe_library_usage
    from here.memory.database import LibraryError

    memory, _, _ = published_library
    database = memory.data_dir / "library.sqlite3"
    database.unlink()

    try:
        usage = describe_library_usage(memory)
    except LibraryError:
        pass
    else:
        assert usage.library_bytes == 0

    assert not database.exists()


def test_measuring_usage_preserves_the_catalog_journal_mode(published_library):
    from here.application.library_usage import describe_library_usage

    memory, _, _ = published_library
    database = memory.data_dir / "library.sqlite3"
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)

    assert describe_library_usage(memory).library_bytes == database.stat().st_size

    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)


def test_pending_deletion_still_counts_verified_wav_bytes(published_library, monkeypatch):
    from here.application.library_usage import describe_library_usage

    memory, _, audio = published_library
    original = audio.read_bytes()

    def deny_file_phase(_operation, _record):
        raise OSError("synthetic hardware denial before file cleanup")

    monkeypatch.setattr(memory, "_purge_delete_files", deny_file_phase)
    result = memory.delete_meeting(MEETING_ID)
    assert (result.status, result.error_category) == ("pending", "io")
    assert memory.show(MEETING_ID) is None
    assert audio.read_bytes() == original

    assert describe_library_usage(memory).managed_audio_bytes == len(original)
    assert memory.show(MEETING_ID) is None
    assert audio.read_bytes() == original


def test_catalog_size_stays_coherent_across_wal_checkpoint(published_library, monkeypatch):
    from here.application import library_usage
    from here.memory.database import Busy

    memory, _, _ = published_library
    database = memory.data_dir / "library.sqlite3"
    wal = database.with_name(database.name + "-wal")
    shm = database.with_name(database.name + "-shm")
    read_view = library_usage.catalog_read_view
    after = None

    with closing(sqlite3.connect(database)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        writer.execute("UPDATE meetings SET notes=? WHERE id=?", ("x" * 524_288, MEETING_ID))
        writer.commit()
        database_before = database.stat().st_size
        wal_before = wal.stat().st_size
        shm_before = shm.stat().st_size
        before = database_before + wal_before + shm_before

        def checkpoint_then_read_view(library):
            nonlocal after
            if after is None:
                assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
                database_after = database.stat().st_size
                assert database_after > database_before and wal.stat().st_size == 0
                after = database_after + shm.stat().st_size
                hybrid = database_after + wal_before + shm_before
                assert hybrid not in (before, after)
            return read_view(library)

        monkeypatch.setattr(library_usage, "catalog_read_view", checkpoint_then_read_view)
        try:
            usage = library_usage.describe_library_usage(memory)
        except Busy:
            usage = None

        assert after is not None
        if usage is not None:
            assert usage.library_bytes in (before, after)


def test_measuring_usage_counts_registered_wav_without_opening_it(published_library, monkeypatch):
    from pathlib import Path

    from here.application.library_usage import describe_library_usage

    memory, _, audio = published_library
    expected_size = audio.stat().st_size
    original_open = Path.open

    def reject_wav_open(path, *args, **kwargs):
        if path == audio:
            pytest.fail("Disk usage opened the registered WAV instead of reading its metadata")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_wav_open)
    assert describe_library_usage(memory).managed_audio_bytes == expected_size


def test_measuring_usage_excludes_unregistered_wav_even_with_a_catalog_row(published_library):
    from here.application.library_usage import describe_library_usage

    memory, asset, audio = published_library
    forged = audio.with_name("unregistered-copy.wav")
    forged.write_bytes(audio.read_bytes())
    relative = forged.relative_to(memory.data_dir).as_posix()
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        connection.execute(
            "UPDATE audio_assets SET relative_path=? WHERE id=?",
            (relative, asset.id),
        )
        connection.commit()

    # The row now points to identical bytes in the same directory, outside the
    # published role manifest. Neither this row nor a directory walk proves ownership.
    assert describe_library_usage(memory).managed_audio_bytes == 0
