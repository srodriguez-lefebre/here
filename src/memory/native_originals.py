"""Custody and replay evidence for original files in an app-owned capture directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from here.memory.artifacts import SESSION_ARTIFACT_NAMES, file_hash, managed_path
from here.output.paths import (
    _directory_identity,
    session_artifact_path,
    validate_artifact_filename,
)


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
