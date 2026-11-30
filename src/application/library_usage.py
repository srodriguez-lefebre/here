"""Report the on-disk sizes of the active catalog and its owned artifacts."""

from __future__ import annotations

import re
import stat
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path, PurePosixPath

from here.memory.artifacts import managed_path
from here.memory.database import LibraryError, open_library
from here.memory.repository import MemoryRepository
from here.memory.service import MemoryService, catalog_read_view
from here.output.paths import _is_redirect, session_artifact_path

_CATALOG_FILES = (
    "library.sqlite3",
    "library.sqlite3-wal",
    "library.sqlite3-shm",
    "library.sqlite3-journal",
)
_BACKUP_NAME = re.compile(r"library-v[0-9]+-[0-9a-f]{32}\.sqlite3")


@dataclass(frozen=True, slots=True)
class LibraryUsage:
    library_bytes: int
    managed_audio_bytes: int
    backup_bytes: int


def _size(path: Path) -> int:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 0
    if _is_redirect(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise LibraryError("Library artifact changed during size measurement")
    return info.st_size


def _managed_audio_size(
    memory: MemoryService, repo: MemoryRepository, hidden: frozenset[str]
) -> int:
    rows = repo.library.execute(
        "SELECT DISTINCT a.meeting_id, a.relative_path, a.sha256 "
        "FROM audio_assets a JOIN meetings m ON m.id = a.meeting_id "
        "WHERE m.status != 'deleting' ORDER BY a.meeting_id"
    )
    counted: set[Path] = set()
    total = 0
    for meeting_id, assets in groupby(rows, key=lambda row: row["meeting_id"]):
        if meeting_id in hidden:
            continue
        memory._identity(meeting_id)
        registered = memory._delete_inventory(repo, meeting_id)["files"]
        for _, relative, digest in assets:
            publication = PurePosixPath(relative)
            parts = publication.parts
            if (
                len(parts) != 5
                or parts[:3] != ("meetings", meeting_id, "revisions")
                or publication.suffix.lower() != ".wav"
                or registered.get(relative) != digest
            ):
                continue
            path = managed_path(memory.data_dir, relative)
            if path not in counted:
                total += _size(path)
                counted.add(path)
    return total


def describe_library_usage(memory: MemoryService) -> LibraryUsage:
    """Measure managed files within one guarded view of the active library."""
    root = memory.data_dir
    try:
        with closing(open_library(root)) as library, catalog_read_view(library) as suppression:
            audio = _managed_audio_size(
                memory, MemoryRepository(library), frozenset(suppression.suppressed_meeting_ids)
            )
            return LibraryUsage(
                library_bytes=sum(
                    _size(session_artifact_path(root, name)) for name in _CATALOG_FILES
                ),
                managed_audio_bytes=audio,
                backup_bytes=sum(
                    _size(path)
                    for path in library.managed_backup_paths()
                    if _BACKUP_NAME.fullmatch(path.name)
                ),
            )
    except (OSError, ValueError) as error:
        raise LibraryError("Library disk usage could not be verified") from error
