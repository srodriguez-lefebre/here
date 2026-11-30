"""Prepare and explicitly publish a diagnostic snapshot."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from here.logging_setup import sanitized_log_members
from here.output.paths import staged_artifact_path


class DiagnosticsExport:
    def __init__(self, data_dir: Path, *, device_names: Iterable[str] = ()) -> None:
        self._data_dir = Path(data_dir).absolute()
        self._device_names = tuple(device_names)
        self._snapshot: dict[str, bytes] | None = None

    def _members(self) -> dict[str, bytes]:
        if self._snapshot is None:
            try:
                product_version = version("here")
            except PackageNotFoundError:
                product_version = None
            versions = {
                "here": product_version,
                "python": platform.python_version(),
                "platform": platform.system(),
            }
            metadata = {
                "versions": versions,
                "data_dir": str(self._data_dir),
                "device_names": self._device_names,
            }
            self._snapshot = {
                "diagnostics.json": json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
                **sanitized_log_members(self._data_dir),
            }
        return self._snapshot

    def describe(self) -> list[str]:
        """Return the members of the snapshot that write() will publish."""
        return list(self._members())

    def write(self, destination: Path) -> Path:
        """Write the snapshot in the destination directory and publish it atomically."""
        destination = Path(destination)
        if destination.suffix.lower() != ".zip":
            raise ValueError("Diagnostic destination must be a ZIP file")
        with staged_artifact_path(destination) as staged, staged.open("wb") as output:
            with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
                for name, content in self._members().items():
                    archive.writestr(name, content)
            output.flush()
            os.fsync(output.fileno())
        return destination
