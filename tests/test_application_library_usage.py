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
