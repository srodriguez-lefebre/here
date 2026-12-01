"""Windows volume coverage for portable ZIP publication."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID
from zipfile import ZipFile

import pytest
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID, make_session


def _destination_on_other_volume(stack: ExitStack, library_volume: int) -> Path:
    candidates = ["TEMP", "TMP", "RUNNER_TEMP"]
    if os.environ.get("GITHUB_ACTIONS") == "true":
        candidates.append("GITHUB_WORKSPACE")

    observations = []
    for variable in candidates:
        value = os.environ.get(variable)
        if not value:
            observations.append(f"{variable} unset")
            continue
        root = Path(value)
        if not root.is_absolute():
            observations.append(f"{variable} not absolute")
            continue
        try:
            root = root.resolve(strict=True)
            if not root.is_dir():
                observations.append(f"{variable} not a directory")
                continue
            volume = root.stat().st_dev
            observations.append(f"{variable} volume={volume}")
            if volume == 0 or volume == library_volume:
                continue
            directory = Path(
                stack.enter_context(TemporaryDirectory(prefix="here-export-volume-", dir=root))
            ).resolve(strict=True)
            actual_volume = directory.stat().st_dev
        except OSError:
            observations.append(f"{variable} unavailable for temporary export")
            continue
        if actual_volume != 0 and actual_volume != library_volume:
            return directory
        observations.append(f"{variable} temporary directory volume={actual_volume}")

    pytest.skip(
        f"No authorized temporary destination on a second Windows volume "
        f"(library volume={library_volume}; {', '.join(observations)})"
    )


@pytest.mark.skipif(os.name != "nt", reason="Verifies native Windows export publication")
@pytest.mark.parametrize("different_volume", [False, True], ids=["same-volume", "different-volume"])
def test_portable_zip_publication_on_destination_volume(
    tmp_path: Path, different_volume: bool
) -> None:
    tmp_path = tmp_path.resolve(strict=True)
    data_dir = tmp_path / "library"
    data_dir.mkdir()
    library_volume = data_dir.stat().st_dev
    assert library_volume != 0, "Windows did not report a volume identity for the library"

    with ExitStack() as stack:
        if different_volume:
            destination_dir = _destination_on_other_volume(stack, library_volume)
        else:
            destination_dir = tmp_path / "export"
            destination_dir.mkdir()
        assert not destination_dir.is_relative_to(data_dir)
        destination_volume = destination_dir.stat().st_dev
        assert destination_volume != 0
        assert (destination_volume != library_volume) is different_volume

        sources = tmp_path / "sources"
        sources.mkdir()
        session = make_session(sources / "meeting", meeting_id=MEETING_ID)
        memory = MemoryService(data_dir, sessions_root=sources)
        ingested = memory.ingest_session(session.directory)
        assert ingested.status == "inserted"
        assert ingested.meeting_id == MEETING_ID
        (asset,) = memory.get_meeting(MEETING_ID).audio_assets
        destination = destination_dir / "meeting.here.zip"
        registrations = data_dir / ".exports"
        observed_staging = False

        def progress(written: int) -> None:
            nonlocal observed_staging
            if observed_staging or written <= 0:
                return
            (sibling,) = destination_dir.iterdir()
            assert sibling != destination
            (registration,) = registrations.iterdir()
            record = json.loads(registration.read_text(encoding="utf-8"))
            operation_id = UUID(record["operation_id"])
            assert registration.name == f"{operation_id}.json"
            assert sibling.name == f".here-export-{operation_id.hex}.partial"
            assert record["meeting_ids"] == [MEETING_ID]
            assert Path(record["sibling"]) == sibling
            observed_staging = True

        result = PortabilityService(memory).export(
            (MEETING_ID,), destination, True, progress=progress, cancellation=lambda: False
        )

        assert observed_staging
        assert result.path == destination
        assert set(destination_dir.iterdir()) == {destination}
        assert not list(registrations.iterdir())
        with ZipFile(destination) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["meeting_ids"] == [MEETING_ID]
            assert manifest["audio_included"] is True
            files = manifest["files"]
            paths = {entry["path"] for entry in files}
            assert len(files) == len(paths)
            assert sorted(archive.namelist()) == sorted(paths | {"manifest.json"})
            for entry in files:
                payload = archive.read(entry["path"])
                assert len(payload) == entry["size"]
                assert hashlib.sha256(payload).hexdigest() == entry["sha256"]

            audio_path = f"meetings/{MEETING_ID}/audio/{asset.id}.wav"
            assert audio_path in paths
            assert archive.read(audio_path) == session.audio.read_bytes()
