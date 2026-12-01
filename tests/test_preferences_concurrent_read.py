"""Exercise Windows sharing between public preferences reads and writes."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, get_ident

import pytest
from here.config.preferences import Preferences, PreferencesService


@pytest.mark.skipif(sys.platform != "win32", reason="Exercises Windows file sharing")
def test_preferences_update_survives_a_concurrent_reader(tmp_path, monkeypatch):
    from here.config.paths import get_preferences_path

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    fixed_file = get_preferences_path()
    library = tmp_path / "library"
    writer = PreferencesService()
    previous = writer.update(data_dir=library, accent="#123456", log_level="WARNING")
    expected = Preferences(data_dir=library, accent="#654321", log_level="WARNING")

    writer_thread = get_ident()
    reader_validating = Event()
    release_reader = Event()
    reader_finished = Event()
    validate = Preferences.model_validate_json
    replace = os.replace

    def pause_reader_validation(_cls, *args, **kwargs):
        if get_ident() != writer_thread:
            # The current load() still owns the real file handle at this point.
            reader_validating.set()
            assert release_reader.wait(5), "Writer did not reach the real replacement"
        return validate(*args, **kwargs)

    def replace_and_release_reader(source, destination, *args, **kwargs):
        if Path(destination) != fixed_file or release_reader.is_set():
            return replace(source, destination, *args, **kwargs)
        try:
            return replace(source, destination, *args, **kwargs)
        finally:
            # Observe the actual OS outcome. Let any subsequent retry run
            # after the reader has released its handle.
            release_reader.set()
            assert reader_finished.wait(5), "Reader did not close its handle"

    def read_preferences():
        try:
            return PreferencesService().load()
        finally:
            reader_finished.set()

    monkeypatch.setattr(Preferences, "model_validate_json", classmethod(pause_reader_validation))
    monkeypatch.setattr(os, "replace", replace_and_release_reader)
    with ThreadPoolExecutor(max_workers=1) as workers:
        reader = workers.submit(read_preferences)
        try:
            assert reader_validating.wait(5), "Reader did not reach preferences validation"
            committed = writer.update(accent="#654321")
        finally:
            release_reader.set()
            observed = reader.result(timeout=5)

    assert observed in (previous, expected)
    assert committed == expected
    assert PreferencesService().load() == expected


@pytest.mark.skipif(sys.platform != "win32", reason="Exercises Windows file sharing")
def test_preferences_update_preserves_file_while_external_reader_stays_open(
    tmp_path, monkeypatch
):
    from here.config.paths import get_preferences_path

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    fixed_file = get_preferences_path()
    library = tmp_path / "library"
    writer = PreferencesService()
    previous = writer.update(data_dir=library, accent="#123456", log_level="WARNING")
    expected = Preferences(data_dir=library, accent="#654321", log_level="WARNING")
    previous_entries = set(fixed_file.parent.iterdir())

    with fixed_file.open("rb") as reader:
        previous_bytes = reader.read()
        with pytest.raises(PermissionError):
            writer.update(accent="#654321")
        assert fixed_file.read_bytes() == previous_bytes
        assert set(fixed_file.parent.iterdir()) == previous_entries
        assert PreferencesService().load() == previous

    assert writer.update(accent="#654321") == expected
    assert PreferencesService().load() == expected
    assert set(fixed_file.parent.iterdir()) == previous_entries
