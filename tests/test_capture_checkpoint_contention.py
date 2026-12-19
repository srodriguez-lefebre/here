"""Capture checkpoints under temporary and persistent Windows sharing conflicts."""

from __future__ import annotations

import errno
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.output.session_writer import _publish_metadata_and_segments
from here.recording.journal import CaptureJournal


def _windows_error(code: int) -> PermissionError:
    error = PermissionError(errno.EACCES, "synthetic sharing conflict")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_checkpoint_survives_transient_replace_conflict(tmp_path, monkeypatch, code):
    journal = CaptureJournal.create(tmp_path)
    writer = journal.open_writer(label="synthetic", sample_rate=8000, channels=1)
    target = journal.directory / "journal.json"
    previous = target.read_bytes()
    replace = Path.replace
    attempts = 0

    def obstruct(stage, destination):
        nonlocal attempts
        if destination == target:
            attempts += 1
            assert target.read_bytes() == previous
            if attempts <= 2:
                raise _windows_error(code)
        return replace(stage, destination)

    block = np.arange(256, dtype=np.int16)
    try:
        writer.write(block)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", obstruct)
            writer.checkpoint()
        assert attempts == 3
        saved = CaptureJournal.load(tmp_path, journal.document.capture_id)
        assert saved.document.sources[0].frames == len(block)
        writer.write(-block)
    finally:
        writer.close()
    journal.finish()
    session = journal.recording_session()
    assert session.journal is not None
    assert session.journal.document.state == "closed"
    data, rate = sf.read(writer.path, dtype="int16")
    assert rate == 8000
    np.testing.assert_array_equal(data, np.concatenate((block, -block)))


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file sharing semantics")
def test_journal_publication_survives_real_windows_reader(tmp_path, monkeypatch):
    journal = CaptureJournal.create(tmp_path)
    target = journal.directory / "journal.json"
    replace = Path.replace
    denials = []

    # Keep a real reader open exactly until Windows refuses the first rename.
    with target.open("rb") as reader:

        def attempt(stage, destination):
            try:
                return replace(stage, destination)
            except OSError as exc:
                if destination == target and not reader.closed:
                    denials.append(exc.winerror)
                    reader.close()
                raise

        monkeypatch.setattr(Path, "replace", attempt)
        journal.finish()

    assert len(denials) == 1 and denials[0] in {5, 32, 33}
    saved = CaptureJournal.load(tmp_path, journal.document.capture_id)
    assert saved.document.state == "closed"
    assert [event["kind"] for event in saved.document.events] == ["capture_stopped"]


@pytest.mark.parametrize(
    "error, retry",
    [
        (_windows_error(5), True),
        (PermissionError(errno.EACCES, "ordinary permissions error"), False),
        (OSError(errno.ENOSPC, "disk full"), False),
    ],
)
def test_failed_publication_is_bounded_and_leaves_prior_journal(
    tmp_path, monkeypatch, error, retry
):
    journal = CaptureJournal.create(tmp_path)
    target = journal.directory / "journal.json"
    previous = target.read_bytes()
    attempts = 0

    def deny(stage, destination):
        nonlocal attempts
        assert destination == target
        attempts += 1
        assert attempts <= 40, "persistent contention must not spin forever"
        raise error

    monkeypatch.setattr(Path, "replace", deny)
    with pytest.raises(OSError) as caught:
        journal.finish()
    assert caught.value is error
    assert (attempts > 1) if retry else (attempts == 1)
    assert target.read_bytes() == previous
    assert not list(journal.directory.glob("*.stage"))


@contextmanager
def _deny_live_publication(journal):
    attempts = []
    replace = Path.replace
    target = journal.directory / "journal.json"

    def deny(stage, destination):
        if destination == target:
            attempts.append(stage)
            raise _windows_error(5)
        return replace(stage, destination)

    def forbid_sleep(seconds):
        pytest.fail(f"live capture blocked for {seconds} s")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "replace", deny)
        patch.setattr(time, "sleep", forbid_sleep)
        yield attempts


def test_live_checkpoints_survive_sustained_lock_and_recover_header(tmp_path):
    journal = CaptureJournal.create(tmp_path)
    writer = journal.open_writer(label="synthetic", sample_rate=8000, channels=1)
    block = np.arange(256, dtype=np.int16)
    try:
        with _deny_live_publication(journal) as attempts:
            for _ in range(4):
                writer._checkpoint_at -= 1
                writer.write(block)
            assert len(attempts) == 4
            locked = CaptureJournal.load(tmp_path, journal.document.capture_id)
            assert locked.document.sources[0].frames == 0
            assert locked.recording_session().sources[0].frames == 4 * len(block)
        writer._checkpoint_at -= 1
        writer.write(-block)
        recovered = CaptureJournal.load(tmp_path, journal.document.capture_id)
        assert recovered.document.sources[0].frames == 5 * len(block)
    finally:
        writer.close()
    journal.finish()
    data, _ = sf.read(writer.path, dtype="int16")
    np.testing.assert_array_equal(data, np.concatenate([block] * 4 + [-block]))


def test_locked_pause_and_resume_survive_until_next_checkpoint(tmp_path):
    journal = CaptureJournal.create(tmp_path)
    writer = journal.open_writer(label="synthetic", sample_rate=8000, channels=1)
    try:
        with _deny_live_publication(journal) as attempts:
            for kind in ("paused", "resumed"):
                journal.event(kind, source="synthetic", frames=0)
            assert attempts
        writer._checkpoint_at -= 1
        writer.write(np.zeros(256, dtype=np.int16))
        saved = CaptureJournal.load(tmp_path, journal.document.capture_id)
        assert [event["kind"] for event in saved.document.events] == ["paused", "resumed"]
    finally:
        writer.close()


def test_transient_metadata_commit_conflict_does_not_repeat_seal(tmp_path, monkeypatch):
    target = tmp_path / "session.json"
    target.write_text("{}", encoding="utf-8")
    replace = Path.replace
    seals: list[Path] = []
    attempts = []

    def obstruct(stage, destination):
        if destination == target:
            attempts.append(stage)
            assert seals == [stage]
            if len(attempts) == 1:
                raise _windows_error(32)
        return replace(stage, destination)

    monkeypatch.setattr(Path, "replace", obstruct)
    _publish_metadata_and_segments(
        target,
        '{"status":"completed"}',
        "[]",
        raw_text="synthetic",
        before_metadata_commit=seals.append,
    )

    assert len(seals) == 1
    assert attempts == seals * 2
    assert target.read_text(encoding="utf-8") == '{"status":"completed"}'
    assert (tmp_path / "segments.json").read_text(encoding="utf-8") == "[]"
    assert (tmp_path / "raw_transcript.txt").read_text(encoding="utf-8-sig") == "synthetic"


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file sharing semantics")
def test_live_checkpoint_with_real_stage_reader_recovers_and_cleans_up(tmp_path, monkeypatch):
    journal = CaptureJournal.create(tmp_path)
    writer = journal.open_writer(label="synthetic", sample_rate=8000, channels=1)
    block = np.arange(256, dtype=np.int16)
    target = journal.directory / "journal.json"
    replace = Path.replace
    held: list[Path] = []

    def hold_stage(stage, destination):
        if destination == target and not held:
            readers.enter_context(stage.open("rb"))
            held.append(stage)
        return replace(stage, destination)

    try:
        with ExitStack() as readers, monkeypatch.context() as patch:
            patch.setattr(Path, "replace", hold_stage)
            writer._checkpoint_at -= 1
            writer.write(block)
            assert len(held) == 1 and held[0].is_file()
            saved = CaptureJournal.load(tmp_path, journal.document.capture_id)
            assert saved.document.sources[0].frames == 0
        writer._checkpoint_at -= 1
        writer.write(-block)
        recovered = CaptureJournal.load(tmp_path, journal.document.capture_id)
        assert recovered.document.sources[0].frames == 2 * len(block)
        assert not list(journal.directory.glob("*.stage"))
    finally:
        writer.close()
    data, _ = sf.read(writer.path, dtype="int16")
    np.testing.assert_array_equal(data, np.concatenate((block, -block)))
