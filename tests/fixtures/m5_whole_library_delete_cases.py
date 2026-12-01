"""Synthetic observations for whole-library deletion across two real cutovers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from fixtures.m5_portability_cross_group import LEGACY_AUDIO_NAME
from fixtures.m5_portability_relocation_cases import make_portability_relocation_cases
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config.paths import configuration_paths
from here.config.preferences import PreferencesService
from here.memory.database import _backup, open_library
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID, make_session
from pytest import MonkeyPatch

_DOTENV = b"OPENAI_API_KEY=synthetic-r93-retained-source\n"
_PARTICIPANT = "Synthetic R93 unlinked participant"
_BACKUP_LOOKALIKE = "library-v1-00000000000000000000000000000000.sqlite3"


@dataclass(frozen=True)
class WholeLibraryDeleteCases:
    roots: tuple[Path, Path, Path]
    memory: MemoryService
    meeting_ids: tuple[str, str]
    participant_id: str
    publications: dict[Path, tuple[Path, ...]]
    generated_backups: dict[Path, Path]
    lookalike_backups: dict[Path, Path]
    imported_originals: tuple[Path, ...]
    retained_dotenv: Path
    preserved: dict[Path, bytes]

    @contextmanager
    def substitute_oldest_catalog(self) -> Iterator[Path]:
        """Present an identical catalog with a different filesystem identity."""
        oldest = self.roots[0]
        catalog = oldest / "library.sqlite3"
        with TemporaryDirectory(dir=oldest.parent, prefix="id-") as scratch:
            saved = Path(scratch) / "original"
            decoy = Path(scratch) / "decoy"
            copyfile(catalog, decoy)
            catalog.rename(saved)
            try:
                decoy.rename(catalog)
                assert not catalog.samefile(saved)
                yield catalog
            finally:
                saved.replace(catalog)


def _isolate_configuration(root: Path, monkeypatch: MonkeyPatch) -> None:
    assert root.is_dir() and not any(root.iterdir())
    monkeypatch.chdir(root)
    monkeypatch.setenv("LOCALAPPDATA", str(root / "profile"))
    monkeypatch.setenv("XDG_DATA_HOME", str(root / "xdg"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(root / "qt.ini"))
    for variable in (
        "HERE_DATA_DIR",
        "TRANSCRIPTIONS_DIR",
        "HERE_ENV_FILE",
        "OPENAI_API_KEY",
        "HERE_PROVIDER_SMOKE_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)


def make_empty_legacy_delete_case(
    root: Path, monkeypatch: MonkeyPatch
) -> tuple[MemoryService, Path, bytes]:
    """Leave an empty catalog with an ordinary tombstone and an unowned backup."""
    _isolate_configuration(root, monkeypatch)
    data_dir = root / "library"
    sessions_dir = data_dir / "sessions"
    PreferencesService().update(data_dir=data_dir)
    session = make_session(sessions_dir / "legacy", meeting_id=MEETING_ID)
    (data_dir / ".env").write_bytes(_DOTENV)
    memory = MemoryService(data_dir, sessions_root=sessions_dir)
    assert memory.ingest_session(session.directory).status == "inserted"
    assert memory.delete_meeting(MEETING_ID).status == "completed"

    (receipt,) = (data_dir / ".deletions").glob("*.json")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert (record["meeting_id"], record["phase"]) == (MEETING_ID, "complete")
    assert "cleanup_scope" not in record
    with closing(open_library(data_dir)) as library:
        assert library.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 0

    # An ordinary deletion sweeps this filename pattern. Seed the decoy after it completes.
    lookalike = data_dir / "backups" / _BACKUP_LOOKALIKE
    lookalike.parent.mkdir(exist_ok=True)
    content = b"Unowned synthetic backup beside an ordinary deletion tombstone"
    with lookalike.open("xb") as file:
        file.write(content)
    return memory, lookalike, content


def make_whole_library_delete_cases(
    root: Path, monkeypatch: MonkeyPatch
) -> WholeLibraryDeleteCases:
    """Build A, B and C under a fresh caller-owned temporary directory."""
    _isolate_configuration(root, monkeypatch)
    portable = make_portability_relocation_cases(root)
    oldest = portable.memory.data_dir
    roots = (oldest, root / "b", root / "c")
    PreferencesService().update(data_dir=oldest)
    retained_dotenv = oldest / ".env"
    retained_dotenv.write_bytes(_DOTENV)
    participant = portable.memory.add_participant(_PARTICIPANT)
    meeting_ids = (portable.included.meeting.id, portable.omitted.meeting.id)
    publication_members = tuple(
        member.relative_to(oldest)
        for identity in meeting_ids
        for member in sorted((oldest / "meetings" / identity).rglob("*"))
        if member.is_file()
    )
    assert publication_members

    with closing(open_library(oldest)) as library:
        version = library.execute("PRAGMA user_version").fetchone()[0]
        generated = _backup(library, version)
    backup_relative = generated.relative_to(oldest)
    backup_bytes = generated.read_bytes()

    admission = RootAdmission()
    for source, destination in zip(roots[:-1], roots[1:], strict=True):
        move = MigrateDataRoot(MemoryService(source), admission=admission.relocation)
        result = move.run(destination)
        assert result.status == "completed", result
    active = roots[-1]
    paths = configuration_paths()
    assert (paths.data_dir, paths.env_file) == (active, retained_dotenv)

    imported_originals = tuple(
        sorted((portable.producer_root / "sessions").rglob(LEGACY_AUDIO_NAME))
    )
    assert imported_originals
    preserved = {
        path: path.read_bytes()
        for path in (retained_dotenv, portable.included_archive, portable.omitted_archive)
        + imported_originals
    }
    publications = {}
    generated_backups = {}
    lookalike_backups = {}
    for label, library_root in zip("ABC", roots, strict=True):
        publications[library_root] = tuple(library_root / path for path in publication_members)
        assert all(path.is_file() for path in publications[library_root])
        generated_backups[library_root] = library_root / backup_relative
        assert generated_backups[library_root].read_bytes() == backup_bytes
        # Seed after cutover so the decoy never appears in the move snapshot.
        lookalike = library_root / "backups" / _BACKUP_LOOKALIKE
        unrelated = library_root / "unrelated.txt"
        for path, content in (
            (lookalike, f"Unowned R93 backup lookalike {label}".encode()),
            (unrelated, f"Unrelated R93 file {label}".encode()),
        ):
            with path.open("xb") as file:
                file.write(content)
            preserved[path] = content
        lookalike_backups[library_root] = lookalike

    return WholeLibraryDeleteCases(
        roots=roots,
        memory=MemoryService(active, sessions_root=active / "sessions"),
        meeting_ids=meeting_ids,
        participant_id=participant.id,
        publications=publications,
        generated_backups=generated_backups,
        lookalike_backups=lookalike_backups,
        imported_originals=imported_originals,
        retained_dotenv=retained_dotenv,
        preserved=preserved,
    )
