"""Exercise relocation cancellation between Windows replacement attempts."""

import os
import sys
from pathlib import Path
from threading import Event

import pytest
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot
from here.config.paths import get_data_dir
from here.memory.service import MemoryService
from memory_fixtures import MEETING_ID
from test_application_migration import library as library


@pytest.mark.skipif(sys.platform != "win32", reason="Exercises Windows file sharing")
def test_cancel_after_denied_preferences_replace_rolls_back_library(library, tmp_path, monkeypatch):
    memory, fixed_file, _ = library
    target = tmp_path / "destination"
    original_settings = fixed_file.read_bytes()
    original_meeting = memory.get_meeting(MEETING_ID)
    (asset,) = original_meeting.audio_assets
    source_audio = memory.data_dir / asset.relative_path
    original_audio = source_audio.read_bytes()
    cancellation = Event()
    denials = []
    published = []
    replace = os.replace

    def run_real_replace(source, destination, *args, **kwargs):
        if Path(destination) != fixed_file:
            return replace(source, destination, *args, **kwargs)
        if not denials:
            with fixed_file.open("rb") as reader:
                assert reader.read() == original_settings
                try:
                    replace(source, destination, *args, **kwargs)
                except PermissionError as error:
                    denials.append(error.winerror)
                    cancellation.set()
                    raise
                else:
                    pytest.fail("Windows did not deny replacement while the reader was open")
        result = replace(source, destination, *args, **kwargs)
        published.append(True)
        return result

    monkeypatch.setattr(os, "replace", run_real_replace)
    report = MigrateDataRoot(memory, admission=RootAdmission().relocation).run(
        target, cancellation=cancellation
    )

    assert denials and denials[0] in (5, 32, 33)
    assert report.status == "cancelled", report
    assert not published
    assert fixed_file.read_bytes() == original_settings
    assert get_data_dir() == memory.data_dir
    assert not target.exists()
    assert source_audio.read_bytes() == original_audio
    assert MemoryService(memory.data_dir).get_meeting(MEETING_ID) == original_meeting
