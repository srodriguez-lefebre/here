"""Custody and replay evidence for original files in an app-owned capture directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import UUID

from here.memory.artifacts import SESSION_ARTIFACT_NAMES, file_hash, managed_path
from here.output.ownership import FileLease
from here.output.paths import (
    _directory_identity,
    session_artifact_path,
    validate_artifact_filename,
)

_CAPTURE_TAG = b"here-native-capture-v1\n"


def note_native_capture(owner: FileLease) -> None:
    """The byte-range lock owns byte zero. The suffix only identifies a native capture."""
    stream = owner.stream
    stream.seek(1)
    if not stream.read(1):
        stream.write(_CAPTURE_TAG)
        stream.flush()
        os.fsync(stream.fileno())


def native_capture_noted(root: Path, meeting_id: str) -> bool:
    """A note can keep missing custody pending. It cannot establish ownership of files."""
    owner = managed_path(root, f".owners/{meeting_id}.lock")
    try:
        with owner.open("rb", buffering=0) as stream:
            stream.seek(1)
            return stream.read(len(_CAPTURE_TAG) + 1) == _CAPTURE_TAG
    except FileNotFoundError:
        return False


def _relative(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid recording location")
    parts = PurePosixPath(value).parts
    if (
        len(parts) != 2
        or parts[0] != "sessions"
        or parts[1].startswith(".")
        or "/".join(parts) != value
    ):
        raise ValueError("Invalid recording location")
    validate_artifact_filename(parts[1])
    return value


def _identity(value: object) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(item) is not int for item in value)
        or value[0] < 0
        or value[1] <= 0
    ):
        raise ValueError("Invalid recording filesystem identity")
    return value[0], value[1]


def _role(name: str) -> bool:
    return name in SESSION_ARTIFACT_NAMES or bool(
        re.fullmatch(r"(?:audio_[0-9a-f]{32}|source_[0-9]{2,})\.wav", name)
    )


def inventory_fingerprint(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(tuple(sorted(hashes.items()))).encode()).hexdigest()


@dataclass(frozen=True)
class NativeCustody:
    relative: str
    identity: tuple[int, int]

    def __post_init__(self) -> None:
        _relative(self.relative)
        _identity(self.identity)

    def directory(self, root: Path) -> Path:
        return managed_path(root, self.relative, directory=True)

    def document(self) -> dict[str, object]:
        return {"relative": self.relative, "identity": self.identity}

    @classmethod
    def read(cls, value: object) -> NativeCustody:
        if not isinstance(value, dict) or value.keys() != {"relative", "identity"}:
            raise ValueError("Invalid recording custody")
        return cls(_relative(value["relative"]), _identity(value["identity"]))


_RETRY_STATE_ROLES = {"session.json", "chunks.json", "events.json", "errors.json"}


@dataclass(frozen=True)
class NativeRetry:
    custody: NativeCustody
    hashes: dict[str, str]

    def has_unregistered_state(self, directory: Path) -> bool:
        roles = (_RETRY_STATE_ROLES | {"segments.json"}) - self.hashes.keys()
        return any(session_artifact_path(directory, name).exists() for name in roles)

    def preserved_roles(self, staged_hashes: dict[str, str]) -> tuple[str, ...]:
        """Keep only inventoried survivors; a failed writer removes its segment document."""
        return tuple(
            name
            for name in self.hashes
            if name not in staged_hashes and name not in _RETRY_STATE_ROLES | {"segments.json"}
        )

    def accepts(self, hashes: dict[str, str]) -> bool:
        if not all(map(_role, hashes)):
            return False
        old = {
            name: digest for name, digest in self.hashes.items() if name not in _RETRY_STATE_ROLES
        }
        latest = {name: digest for name, digest in hashes.items() if name not in _RETRY_STATE_ROLES}
        if "segments.json" not in latest:
            old.pop("segments.json", None)
        return old == latest


@dataclass(frozen=True)
class NativeRetrySeal:
    custody: NativeCustody
    revision: str
    origin: str
    status: str
    previous: str
    hashes: dict[str, str]

    def document(self) -> dict[str, object]:
        return {
            "custody": self.custody.document(),
            "revision": self.revision,
            "origin": self.origin,
            "status": self.status,
            "previous": self.previous,
            "hashes": self.hashes,
        }

    @classmethod
    def read(cls, document: object) -> NativeRetrySeal:
        if not isinstance(document, dict) or document.keys() != {
            "custody",
            "revision",
            "origin",
            "status",
            "previous",
            "hashes",
        }:
            raise ValueError("Invalid native retry seal")
        custody = NativeCustody.read(document["custody"])
        revision, origin, status = document["revision"], document["origin"], document["status"]
        previous, hashes = document["previous"], document["hashes"]
        if (
            not isinstance(revision, str)
            or str(UUID(revision)) != revision
            or not isinstance(origin, str)
            or not Path(origin).is_absolute()
            or os.path.normcase(os.path.normpath(origin)) != origin
            or status not in {"failed", "cancelled"}
            or not isinstance(previous, str)
            or re.fullmatch(r"[0-9a-f]{64}", previous) is None
            or not isinstance(hashes, dict)
            or "session.json" not in hashes
            or any(
                not _role(name)
                or not isinstance(value, str)
                or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for name, value in hashes.items()
            )
        ):
            raise ValueError("Invalid native retry seal fields")
        return cls(custody, revision, origin, status, previous, hashes)


@dataclass(frozen=True)
class NativeDeletion:
    custody: NativeCustody | None = None
    files: dict[str, tuple[str, tuple[int, int]]] | None = None
    purged: bool = False

    def document(self) -> dict[str, object]:
        return {
            "custody": self.custody.document() if self.custody is not None else None,
            "files": self.files,
            "purged": self.purged,
        }

    @classmethod
    def read(cls, value: object) -> NativeDeletion:
        if (
            not isinstance(value, dict)
            or value.keys() != {"custody", "files", "purged"}
            or type(value["purged"]) is not bool
        ):
            raise ValueError("Invalid pending original deletion")
        custody = NativeCustody.read(value["custody"]) if value["custody"] is not None else None
        files = value["files"]
        if custody is None or not isinstance(files, dict) or "session.json" not in files:
            raise ValueError("Pending original deletion has no verified inventory")
        proof = {}
        for name, file in files.items():
            if (
                not _role(name)
                or not isinstance(file, list)
                or len(file) != 2
                or not isinstance(file[0], str)
                or re.fullmatch(r"[0-9a-f]{64}", file[0]) is None
            ):
                raise ValueError("Invalid pending original artifact")
            proof[name] = (file[0], _identity(file[1]))
        return cls(custody, proof, value["purged"])

    def hashes(self) -> dict[str, str]:
        if self.files is None:
            raise ValueError("Missing original inventory")
        return {name: file[0] for name, file in self.files.items()}

    @classmethod
    def measure(cls, root: Path, custody: NativeCustody, hashes: dict[str, str]) -> NativeDeletion:
        directory = custody.directory(root)
        if _directory_identity(directory) != custody.identity:
            raise ValueError("Original recording directory has changed")
        if "session.json" not in hashes or not all(map(_role, hashes)):
            raise ValueError("Original recording has unrecognized artifact roles")
        marker = session_artifact_path(directory, "memory_pending.json")
        if marker.exists():
            raise ValueError("Original recording publication is pending")
        files = {}
        for name, digest in sorted(hashes.items()):
            path = session_artifact_path(directory, name)
            info = path.lstat()
            identity = _identity((info.st_dev, info.st_ino))
            if file_hash(path) != digest:
                raise ValueError("Original recording differs from its committed publication")
            files[name] = (digest, identity)
        if _directory_identity(directory) != custody.identity:
            raise ValueError("Original recording directory changed during verification")
        return cls(custody, files)

    def purge(self, root: Path, origins: tuple[tuple[str, str], ...]) -> None:
        if self.custody is None or self.files is None:
            raise ValueError("Original recording has no verified deletion inventory")
        directory = self.custody.directory(root)
        fingerprint = inventory_fingerprint(self.hashes())
        if (os.path.normcase(str(directory)), fingerprint) not in origins:
            raise ValueError("Original recording differs from the accepted deletion origin")
        if not directory.exists():
            return
        if _directory_identity(directory) != self.custody.identity:
            raise ValueError("Original recording directory has changed")
        if session_artifact_path(directory, "memory_pending.json").exists():
            raise ValueError("Original recording publication is pending")
        # Once this inventory is durable, absent files can be resumed after a partial unlink.
        for name, (digest, identity) in self.files.items():
            path = session_artifact_path(directory, name)
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if self.purged or (info.st_dev, info.st_ino) != identity or file_hash(path) != digest:
                raise ValueError("Original recording artifact changed after deletion acceptance")
        if self.purged:
            return
        for name in sorted(self.files, key=lambda item: (item == "session.json", item)):
            if _directory_identity(directory) != self.custody.identity:
                raise ValueError("Original recording directory changed during deletion")
            path = session_artifact_path(directory, name)
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if (info.st_dev, info.st_ino) != self.files[name][1]:
                raise ValueError("Original recording artifact changed during deletion")
            path.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()
