"""Scheduling evidence must not turn a single device stall into lost PCM."""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.audio_helper import OwnedHelper
from here.output.metadata import SessionEventMetadata
from here.output.paths import LiveCheckpoint, UnsafeSessionPath
from here.recording import journal, windows
from here.recording.isolated import WindowsRecordingHandle
from here.recording.journal import CaptureJournal
from pydantic import ValidationError

RATE = 48_000
CHUNK = 1024
PERIOD = CHUNK / RATE
SOURCES = ("microphone", "system audio")


@pytest.mark.parametrize("nested", [False, True])
def test_base_dict_mutation_cannot_bypass_journal_validation(tmp_path, nested):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    event = capture.document.events[0]
    if nested:
        dict.update(event["details"], frames=[])
    else:
        dict.update(event, kind=[])
    with pytest.raises(ValidationError):
        capture.validate()
    with pytest.raises(ValidationError):
        capture._publish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.events[0]["kind"] == "paused"
    assert saved.document.events[0]["details"]["frames"] == 0


def test_journal_events_do_not_expose_private_records(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused")
    assert not hasattr(capture.document.events, "records")


@pytest.mark.parametrize("method", ["validate", "_publish"])
@pytest.mark.parametrize(
    "value",
    [0j, np.array([0]), False, float("nan"), float("inf"), float("-inf")],
    ids=["complex", "array", "bool", "nan", "inf", "negative-inf"],
)
def test_event_cache_rejects_invalid_frame_types(tmp_path, method, value):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    path = capture.directory / "journal.json"
    original = path.read_bytes()
    capture.document.events[0]["details"]["frames"] = value
    with pytest.raises(ValidationError):
        getattr(capture, method)()
    assert path.read_bytes() == original


def test_event_cache_preserves_boolean_details_but_rejects_nonfinite_numbers(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", frames=0, muted=False)
    capture.document.events[0]["details"]["muted"] = True
    capture._publish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.events[0]["details"]["muted"] is True
    capture.document.events[0]["recorded_duration_seconds"] = float("nan")
    with pytest.raises(ValidationError):
        capture.validate()


def _hold_stage_until_writer_closes(capture, monkeypatch):
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    replace = Path.replace
    held: list[Path] = []

    def lock_first(stage, destination):
        if destination == capture.directory / "journal.json" and not held:
            readers.enter_context(stage.open("rb"))
            held.append(stage)
        return replace(stage, destination)

    with ExitStack() as readers, monkeypatch.context() as patch:
        patch.setattr(Path, "replace", lock_first)
        try:
            writer.write(np.ones(CHUNK, np.int16))
            writer.checkpoint(live=True)
        finally:
            writer.close()
        assert len(held) == 1 and held[0].is_file()
    return held[0]


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file sharing semantics")
def test_discard_retries_stage_cleanup_after_windows_reader_releases_it(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    _hold_stage_until_writer_closes(capture, monkeypatch)
    capture.discard()
    assert not capture.directory.exists()
    assert not capture._live_checkpoint.protected


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file sharing semantics")
@pytest.mark.parametrize("copy_journal", [False, True])
def test_discard_preserves_replaced_pending_stage(tmp_path, monkeypatch, copy_journal):
    capture = CaptureJournal.create(tmp_path)
    stage = _hold_stage_until_writer_closes(capture, monkeypatch)
    original = stage.lstat()
    content = stage.read_bytes() if copy_journal else b"non-journal user data"
    replacement = tmp_path / "replacement"
    replacement.write_bytes(content)
    replacement.replace(stage)
    identity = stage.lstat()
    assert not os.path.samestat(identity, original)
    capture.discard()
    assert list(capture.directory.iterdir()) == [stage]
    assert os.path.samestat(identity, stage.lstat())
    assert stage.read_bytes() == content


@pytest.mark.parametrize("kind", ["foreign", "empty", "capture_id", "destination"])
def test_discard_preserves_unverified_orphan_stage(tmp_path, kind):
    capture = CaptureJournal.create(tmp_path)
    foreign = capture.directory / ".journal.json.keep_123.stage"
    if kind in ("capture_id", "destination"):
        other = CaptureJournal.create(tmp_path)
        doc = capture.document.model_copy(update={kind: getattr(other.document, kind)})
        content = doc.model_dump_json().encode()
    else:
        content = b"" if kind == "empty" else b"non-journal user data"
    foreign.write_bytes(content)
    capture.discard()
    assert list(capture.directory.iterdir()) == [foreign]
    assert foreign.read_bytes() == content


@pytest.mark.parametrize("state", ["capturing", "closed", "interrupted"])
def test_discard_after_abrupt_exit_removes_only_journal_stages(tmp_path, state):
    capture = CaptureJournal.create(tmp_path)
    foreign = capture.directory / ".journal.json.personal-notes.stage"
    foreign.write_bytes(b"keep")
    child = """
import json, os, sys
from pathlib import Path
from here.recording.journal import CaptureJournal
j = CaptureJournal.load(Path(sys.argv[1]), sys.argv[2])
state = sys.argv[3]
def exit_before_replace(stage, target):
    assert target == j.directory / 'journal.json'
    assert json.loads(target.read_bytes())['state'] == 'capturing'
    doc = json.loads(stage.read_bytes())
    assert doc['state'] == state
    expected = {'capturing': 'paused', 'closed': 'capture_stopped', 'interrupted': 'capture_error'}
    assert doc['events'][-1]['kind'] == expected[state]
    os._exit(17)
Path.replace = exit_before_replace
if state == 'capturing':
    j.event('paused', source='microphone', frames=0)
elif state == 'closed':
    j.finish()
else:
    j.finish(OSError('synthetic device failure'))
"""
    identity = capture.document.capture_id
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path), identity, state], timeout=15
    )
    assert result.returncode == 17
    assert len(list(capture.directory.glob(".journal.json.*.stage"))) == 2
    CaptureJournal.load(tmp_path, identity).discard()
    assert list(capture.directory.iterdir()) == [foreign]
    assert foreign.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "change", ["finished", "stale", "start", "missing", "wrong", "compact", "extra"]
)
def test_discard_preserves_unverified_terminal_stage(tmp_path, change):
    capture = CaptureJournal.create(tmp_path)
    path = capture.directory / "journal.json"
    unfinished = path.read_bytes()
    updated = capture.document.updated_at
    capture.finish()
    if change != "finished":
        path.write_bytes(unfinished)
    candidate = capture.document
    if change == "stale":
        candidate.updated_at = updated - timedelta(seconds=1)
    elif change == "start":
        # Stay within the same second so the destination still matches.
        start = candidate.started_at
        candidate.started_at = start.replace(microsecond=start.microsecond ^ 1)
    elif change == "missing":
        candidate.events.clear()
    elif change == "wrong":
        candidate.events[-1]["kind"] = "capture_error"
    elif change == "extra":
        candidate.events[-1]["notes"] = "unrelated user data"
    stage = capture.directory / ".journal.json.keep_123.stage"
    stage.write_text(
        candidate.model_dump_json(indent=None if change == "compact" else 2), encoding="utf-8"
    )
    original = stage.read_bytes()
    CaptureJournal.load(tmp_path, candidate.capture_id).discard()
    assert stage.read_bytes() == original


@pytest.mark.parametrize(
    ("state", "field", "value"),
    [
        ("closed", "private_notes", "keep"),
        ("closed", "details", None),
        ("closed", "error_type", "OSError"),
        ("closed", "error_message", "unexpected"),
        ("interrupted", "private_notes", "keep"),
        ("interrupted", "error_type", None),
        ("interrupted", "error_message", None),
        ("interrupted", "error_type", 123),
        ("interrupted", "error_message", False),
    ],
)
def test_discard_preserves_unrecognized_finish_details(tmp_path, state, field, value):
    capture = CaptureJournal.create(tmp_path)
    path = capture.directory / "journal.json"
    unfinished = path.read_bytes()
    capture.finish(OSError("synthetic failure") if state == "interrupted" else None)
    path.write_bytes(unfinished)
    event = capture.document.events[-1]
    if field == "details":
        del event["details"]
    elif value is None:
        del event["details"][field]
    else:
        event["details"][field] = value
    stage = capture.directory / ".journal.json.keep_123.stage"
    stage.write_text(capture.document.model_dump_json(indent=2), encoding="utf-8")
    original = stage.read_bytes()
    CaptureJournal.load(tmp_path, capture.document.capture_id).discard()
    assert stage.read_bytes() == original


def test_discard_preserves_compact_capturing_stage(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    stage = capture.directory / ".journal.json.keep_123.stage"
    original = capture.document.model_dump_json().encode()
    stage.write_bytes(original)
    CaptureJournal.load(tmp_path, capture.document.capture_id).discard()
    assert stage.read_bytes() == original


def _check_orphan(capture, previous, *, preserve):
    stage = capture.directory / ".journal.json.keep_123.stage"
    stage.write_text(capture.document.model_dump_json(indent=2), encoding="utf-8")
    original = stage.read_bytes()
    (capture.directory / "journal.json").write_bytes(previous)
    CaptureJournal.load(capture.root, capture.document.capture_id).discard()
    if preserve:
        assert list(capture.directory.iterdir()) == [stage]
        assert stage.read_bytes() == original
    else:
        assert not capture.directory.exists()


@pytest.mark.parametrize("change", ["none", "notes", "missing", "earlier", "persisted"])
def test_discard_verifies_every_event_before_double_error(tmp_path, change):
    capture = CaptureJournal.create(tmp_path)
    if change == "persisted":
        capture.event(
            "capture_error", error_type="OSError", error_message="old", private_notes="keep"
        )
    previous = (capture.directory / "journal.json").read_bytes()
    capture.event("paused", source="microphone", frames=0)
    capture._failure = OSError("publication failed")
    capture.finish(RuntimeError("device failed"))
    events = capture.document.events
    assert [event["kind"] for event in events[-2:]] == ["capture_error", "capture_error"]
    if change == "notes":
        events[-2]["details"]["private_notes"] = "keep"
    elif change == "missing":
        del events[-2]["details"]
    elif change == "earlier":
        events[-3]["details"]["private_notes"] = "keep"
    _check_orphan(capture, previous, preserve=change != "none")


@pytest.mark.parametrize(
    "change",
    ["none", "notes", "empty", "legacy_type", "unknown", "duration", "gap_count", "device"],
)
def test_discard_checks_new_capture_events_and_preserves_legacy_equality(tmp_path, change):
    capture = CaptureJournal.create(tmp_path)
    capture.event("legacy", enabled=True)
    previous = (capture.directory / "journal.json").read_bytes()
    capture.event("paused", source="microphone", frames=0)
    capture.event("resumed", source="microphone", frames=0)
    for _ in range(2):
        capture.event(
            "scheduling_gap",
            source="microphone",
            gap_seconds=PERIOD,
            inserted_silence_frames=CHUNK,
            omitted_seconds=0,
        )
    capture.event(
        "device_switched",
        source="microphone",
        previous_device="A",
        device_name="B",
        device_index=1,
        device_sample_rate=RATE,
        device_channels=1,
    )
    legacy, pause, resume, gap, device = capture.document.events
    assert gap["details"]["gap_count"] == 2
    if change == "notes":
        resume["details"]["private_notes"] = "keep"
    elif change == "empty":
        pause["details"] = {}
    elif change == "legacy_type":
        legacy["details"]["enabled"] = 1
    elif change == "unknown":
        resume["kind"] = "unknown"
    elif change == "duration":
        resume["recorded_duration_seconds"] = False
    elif change == "gap_count":
        gap["details"]["gap_count"] = True
    elif change == "device":
        device["details"]["device_index"] = True
    _check_orphan(capture, previous, preserve=change != "none")


@pytest.mark.parametrize("kind", ["notes", "source_notes", "event_notes", "closed", "interrupted"])
def test_discard_preserves_non_live_or_extended_orphans_after_reload(tmp_path, kind):
    capture = CaptureJournal.create(tmp_path)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    writer.close()
    capture.event("paused", frames=0)
    doc = capture.document.model_dump(mode="json")
    if kind in ("closed", "interrupted"):
        doc["state"] = kind
    else:
        target = {"notes": doc, "source_notes": doc["sources"][0], "event_notes": doc["events"][0]}
        target[kind]["notes"] = "unrelated user data"
    stage = capture.directory / ".journal.json.keep_123.stage"
    content = json.dumps(doc).encode()
    stage.write_bytes(content)
    CaptureJournal.load(tmp_path, capture.document.capture_id).discard()
    assert stage.read_bytes() == content
    assert list(capture.directory.iterdir()) == [stage]


# Real helper IPC, journal, writer and Windows sharing violations. Only the
# hardware is synthetic. Wait for stop before exercising the final checkpoint.
_STAGE_HELPER = """
import json, os, sys, threading
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from here.recording import windows
from here.recording.helper_worker import run

class Recording:
    opened_sources = ()
    def __init__(self, journal, **kwargs):
        self.journal = journal
        self._done_event = threading.Event()

    def stop(self):
        self._done_event.set()

    def wait(self):
        kind = sys.argv[1]
        j = self.journal
        writer = j.open_writer(label="microphone", sample_rate=48000, channels=1)
        if kind in ("kill_closed", "kill_interrupted"):
            writer.write(np.ones(1024, np.int16))
            writer.close()
            def kill_finish(stage, destination):
                assert destination == j.directory / "journal.json"
                assert json.loads(destination.read_bytes())["state"] == "capturing"
                doc = json.loads(stage.read_bytes())
                assert doc["state"] == kind.removeprefix("kill_")
                event = "capture_stopped" if kind == "kill_closed" else "capture_error"
                assert doc["events"][-1]["kind"] == event
                os._exit(17)
            Path.replace = kill_finish
            if kind == "kill_closed":
                j.finish()
            else:
                j.finish(OSError("synthetic device failure"))
            raise AssertionError("Missing final replace")
        replace = Path.replace
        held = []
        def hold_first(stage, destination):
            if held:
                return replace(stage, destination)
            assert destination == j.directory / "journal.json"
            assert json.loads(stage.read_bytes())["state"] == "capturing"
            if kind == "kill":
                os._exit(17)
            readers.enter_context(stage.open("rb"))
            try:
                return replace(stage, destination)
            except OSError as exc:
                assert exc.winerror == 32, exc
                held.append(stage)
                raise

        with ExitStack() as readers:
            Path.replace = hold_first
            writer.write(np.ones(1024, np.int16))
            writer.checkpoint(live=True)
            writer.close()
            Path.replace = replace
            stage, = held
            original = stage.lstat()
            if kind in ("late", "delayed", "late_copy"):
                j.finish()
                assert stage.is_file()
                if kind == "delayed":
                    # Keep the legitimate reader open until interpreter shutdown.
                    Recording.readers = readers.pop_all()
                if kind != "late_copy":
                    return
        data = stage.read_bytes()
        if kind == "notes":
            data = json.dumps({**json.loads(data), "notes": "user data"}).encode()
        elif kind == "foreign":
            data = b"non-journal user data"
        elif kind == "empty":
            data = b""
        replacement = j.root / "replacement"
        replacement.write_bytes(data)
        replacement.replace(stage)
        assert not os.path.samestat(original, stage.lstat())
        if kind != "late_copy":
            j.finish()
        assert stage in j._live_checkpoint.protected
        (j.root / "expected").write_bytes(data)
        if kind == "error":
            raise RuntimeError("synthetic close failure")

windows._ThreadedWindowsRecording = Recording
raise SystemExit(run())
"""


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file sharing semantics")
@pytest.mark.parametrize(
    "kind",
    [
        "copy",
        "notes",
        "foreign",
        "empty",
        "kill",
        "kill_closed",
        "kill_interrupted",
        "stop",
        "late",
        "delayed",
        "late_copy",
        "error",
    ],
)
def test_discard_respects_stage_identity_across_helper_exit(tmp_path, kind):
    def launch(action, params):
        return OwnedHelper(action, params, command=[sys.executable, "-c", _STAGE_HELPER, kind])

    handle = WindowsRecordingHandle(sessions_root=tmp_path, helper_factory=launch)
    directory = handle._journal.directory
    if kind == "stop":
        handle.stop()
        handle.wait().cleanup()
    else:
        handle.cancel()
        with pytest.raises(RuntimeError, match="cancelled"):
            handle.wait()
    helper = handle._helper
    if kind != "error":
        assert helper.get("error") is None
    if kind.startswith("kill"):
        assert helper.process.returncode == 17
        assert helper.get("result") is None
        assert not directory.exists()
    elif kind in ("late", "delayed"):
        assert helper.process.returncode == 0
        assert not directory.exists()
    else:
        if kind == "error":
            assert helper.process.returncode == 1
            report = helper.get("error")
            assert report["message"] == "synthetic close failure"
        else:
            assert helper.process.returncode == 0
            report = helper.get("result")["value"]
        (stage,) = directory.iterdir()
        assert stage.match(".journal.json.*.stage")
        assert stage.read_bytes() == (tmp_path / "expected").read_bytes()
        if kind == "late_copy":
            # The helper last saw a locked original, not the replacement.
            name, device, inode = report["pending_stage"]
            assert name == stage.name
            assert (stage.stat().st_dev, stage.stat().st_ino) != (device, inode)
        else:
            assert report["protected_stages"] == [stage.name]


def test_discard_preflights_orphan_stage_before_deleting_any_files(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    writer.close()
    foreign = tmp_path / "unrelated"
    foreign.write_bytes(b"keep")
    stage = capture.directory / ".journal.json.abcd1234.stage"
    os.link(foreign, stage)
    with pytest.raises(UnsafeSessionPath):
        capture.discard()
    assert (capture.directory / "journal.json").is_file() and writer.path.is_file()
    assert stage.read_bytes() == foreign.read_bytes() == b"keep"


def test_discard_drains_inflight_replace_and_prevents_resurrection(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    writer.write(np.ones(CHUNK, np.int16))
    writer.close()
    replacing, release, discarding = threading.Event(), threading.Event(), threading.Event()
    replace = Path.replace

    def delay(stage, target):
        if target == capture.directory / "journal.json":
            replacing.set()
            assert release.wait(5)
        return replace(stage, target)

    def discard():
        discarding.set()
        capture.discard()

    monkeypatch.setattr(Path, "replace", delay)
    capture._start_reader()
    worker = capture._worker
    assert worker is not None
    try:
        capture._request_live()
        assert replacing.wait(3)
        with ThreadPoolExecutor(1) as executor:
            done = executor.submit(discard)
            try:
                assert discarding.wait(2)
                with pytest.raises(TimeoutError):
                    done.result(timeout=0.2)
            finally:
                release.set()
            done.result(timeout=3)
        assert not worker.is_alive()
    finally:
        release.set()
        capture._stop_reader()
    capture._request_live()
    capture._publish()
    assert not capture.directory.exists()


@pytest.mark.parametrize("error_type", [OSError, UnsafeSessionPath])
def test_finish_surfaces_pending_publisher_failure(tmp_path, monkeypatch, error_type):
    capture = CaptureJournal.create(tmp_path)
    error = error_type("synthetic publication failure")

    def fail(*args):
        raise error

    monkeypatch.setattr(LiveCheckpoint, "publish", fail)
    capture._start_reader()
    worker = capture._worker
    assert worker is not None
    try:
        capture._request_live()
        worker.join(3)
        assert not worker.is_alive()
        with pytest.raises(error_type) as caught:
            capture.finish()
        assert caught.value is error
    finally:
        capture._stop_reader()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.state == "interrupted"
    assert saved.document.events[-1]["details"]["error_message"] == str(error)


def test_finish_stops_live_publisher_before_remaining_writers_close(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    writers = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    try:
        for writer in writers:
            writer.start_reader()
            writer.write(np.ones(CHUNK, np.int16))
        worker = capture._worker
        assert worker is not None and worker.is_alive()
        capture.finish()
        assert not worker.is_alive()
    finally:
        for writer in writers:
            writer.close()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.state == "closed"
    assert [source.frames for source in saved.recording_session().sources] == [CHUNK, CHUNK]


def test_finish_preserves_device_error_and_concurrent_publication_failure(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    device = OSError("device disconnected")
    failure = OSError("failed to publish")
    entered, release = threading.Event(), threading.Event()

    def fail(*args):
        entered.set()
        assert release.wait(5)
        raise failure

    monkeypatch.setattr(LiveCheckpoint, "publish", fail)
    capture._start_reader()
    try:
        capture._request_live()
        assert entered.wait(3)
        with ThreadPoolExecutor(1) as executor:
            done = executor.submit(capture.finish, device)
            try:
                with pytest.raises(TimeoutError):
                    done.result(timeout=0.2)
            finally:
                release.set()
            done.result(timeout=3)
    finally:
        release.set()
        capture._stop_reader()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.state == "interrupted"
    assert [event["details"]["error_message"] for event in saved.document.events] == [
        str(device),
        str(failure),
    ]


def test_busy_live_publication_never_owns_the_readers_or_overwrites_close(tmp_path, monkeypatch):
    # Exercise actual lock contention independently of the host's scheduler.
    clock = threading.local()
    monkeypatch.setattr(windows, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    capture = CaptureJournal.create(tmp_path)
    writers = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    publishing, release = threading.Event(), threading.Event()
    reached = [threading.Event(), threading.Event()]
    publish = LiveCheckpoint.publish
    attempts = []

    def blocked(self, path, content):
        attempts.append(content)
        publishing.set()
        assert release.wait(10)
        publish(self, path, content)

    monkeypatch.setattr(LiveCheckpoint, "publish", blocked)
    errors: list[Exception] = []

    def record(index):
        clock.now = 0.0
        stop = threading.Event()
        writer = writers[index]
        count = 0

        def read(frames, **kwargs):
            nonlocal count
            clock.now += PERIOD
            count += 1
            if count == 2:
                assert publishing.wait(3)
            writer._checkpoint_at -= 1
            if count == 12:
                stop.set()
            return np.full(frames, count, np.int16).tobytes()

        def delivered(*args):
            if count == 12:
                reached[index].set()

        windows._capture_windows_stream_to_file(
            SimpleNamespace(get_read_available=lambda: CHUNK, read=read),
            chunk=CHUNK,
            sample_rate=RATE,
            channels=1,
            writer=writer,
            stop_event=stop,
            errors=errors,
            label=SOURCES[index],
            written_frames=[0],
            block_sink=delivered,
        )

    readers = [threading.Thread(target=record, args=(i,)) for i in range(2)]
    for reader in readers:
        reader.start()
    try:
        assert publishing.wait(3)
        assert all(done.wait(2) for done in reached)
        assert all(reader.is_alive() for reader in readers)
    finally:
        release.set()
        for reader in readers:
            reader.join(5)
    assert not errors and not any(reader.is_alive() for reader in readers)
    assert 1 <= len(attempts) <= 2
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.state == "closed"
    for source, writer in zip(saved.document.sources, writers, strict=True):
        assert source.frames == sf.info(writer.path).frames == 12 * CHUNK


def test_external_edit_during_publication_cannot_corrupt_snapshot(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    validate = capture._validate_paths

    def edit(document):
        validate(document)
        capture.document.events[0]["details"]["frames"] = []

    monkeypatch.setattr(capture, "_validate_paths", edit)
    capture._publish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.events[0]["details"]["frames"] == 0
    with pytest.raises(ValidationError):
        capture.validate()


def test_other_channel_cannot_publish_gap_ahead_of_the_wav_header(tmp_path):
    capture = CaptureJournal.create(tmp_path)
    mic, system = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    mic.start_reader()
    try:
        mic.write(np.ones(CHUNK, np.int16))
        mic.checkpoint()
        mic.write(np.zeros(CHUNK, np.int16))
        capture.event(
            "scheduling_gap",
            source=SOURCES[0],
            _elapsed=2 * PERIOD,
            inserted_silence_frames=CHUNK,
            gap_seconds=PERIOD,
            omitted_seconds=0,
        )
        system.write(np.ones(CHUNK, np.int16))
        system.checkpoint()
        saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
        assert saved.document.sources[0].frames == CHUNK
        assert not saved.document.events
    finally:
        mic.close()
        system.close()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert saved.document.sources[0].frames == 2 * CHUNK
    assert saved.document.events[0]["details"]["inserted_silence_frames"] == CHUNK


@pytest.mark.parametrize("other_ahead", [False, True])
def test_two_gaps_around_real_pcm_preserve_the_initial_silence_boundary(tmp_path, other_ahead):
    capture = CaptureJournal.create(tmp_path)
    if other_ahead:
        other = capture.open_writer(label=SOURCES[1], sample_rate=RATE, channels=1)
        other.write(np.ones(10 * CHUNK, np.int16))
        other.close()
    writer = capture.open_writer(label=SOURCES[0], sample_rate=RATE, channels=1)
    writer.start_reader()
    try:
        for i in range(2):
            if i:
                writer.write(np.ones(CHUNK, np.int16))
            writer.write(np.zeros(CHUNK, np.int16))
            capture.event(
                "scheduling_gap",
                source=SOURCES[0],
                _elapsed=(2 * i + 1) * PERIOD,
                inserted_silence_frames=CHUNK,
                gap_seconds=PERIOD,
                omitted_seconds=0,
            )
    finally:
        writer.close()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    assert [e["details"]["inserted_silence_frames"] for e in saved.document.events] == [
        CHUNK,
        CHUNK,
    ]


def test_close_checkpoints_tail_before_waiting_for_slow_journal(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    busy, release, draining = threading.Event(), threading.Event(), threading.Event()
    stop = capture._stop_reader

    def hold(*args):
        busy.set()
        assert release.wait(5)

    def drain():
        draining.set()
        stop()

    monkeypatch.setattr(LiveCheckpoint, "publish", hold)
    monkeypatch.setattr(capture, "_stop_reader", drain)
    writer.start_reader()
    block = np.arange(CHUNK, dtype=np.int16)
    writer.write(block)
    writer.checkpoint(live=True)
    assert busy.wait(2)
    writer.write(-block)
    closer = threading.Thread(target=writer.close)
    closer.start()
    try:
        assert draining.wait(2)
        recovered = capture.recording_session().sources[0]
        assert recovered.frames == 2 * CHUNK
        pcm, _ = sf.read(recovered.path, dtype="int16")
        np.testing.assert_array_equal(pcm, np.concatenate((block, -block)))
    finally:
        release.set()
        closer.join(3)
    assert not closer.is_alive()


def test_one_dual_reader_stall_does_not_feed_back_into_more_silence(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    local = threading.local()
    # Give each reader its own deterministic timeline. Both still compete for
    # the same journal and have to reach the next device read together.
    clock = SimpleNamespace(
        perf_counter=lambda: local.now,
        monotonic=lambda: getattr(local, "now", 0.0),
    )
    monkeypatch.setattr(windows, "time", clock)
    monkeypatch.setattr(journal, "time", clock)
    writers = [
        capture.open_writer(label=source, sample_rate=RATE, channels=1) for source in SOURCES
    ]
    rendezvous = threading.Barrier(2, timeout=5)
    publish = LiveCheckpoint.publish
    charges = [0, 0]

    def slow_publish(self, *args, **kwargs):
        if hasattr(local, "reader"):
            charges[local.reader] += 1
            local.now += 0.040
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(LiveCheckpoint, "publish", slow_publish)
    errors: list[Exception] = []
    delivered: dict[str, list[np.ndarray]] = {source: [] for source in SOURCES}

    def record(index):
        local.reader = index
        local.now = 0.0
        local.reads = 0
        stop = threading.Event()

        def read(frames, **kwargs):
            rendezvous.wait()
            local.reads += 1
            local.now += PERIOD
            if local.reads == 4:
                local.now += 1.5 * PERIOD
            if local.reads == 48:
                stop.set()
            return np.full(frames, 100 * index + local.reads, np.int16).tobytes()

        windows._capture_windows_stream_to_file(
            SimpleNamespace(get_read_available=lambda: CHUNK, read=read),
            chunk=CHUNK,
            sample_rate=RATE,
            channels=1,
            writer=writers[index],
            stop_event=stop,
            errors=errors,
            label=SOURCES[index],
            written_frames=[0],
            start_time=0.0,
            block_sink=lambda label, data, *_: delivered[label].append(data.copy()),
        )

    readers = [threading.Thread(target=record, args=(i,)) for i in range(2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(15)
        assert not reader.is_alive()
    assert not errors
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    gaps = [e["details"] for e in saved.document.events if e["kind"] == "scheduling_gap"]
    silence = [sum(not np.any(block) for block in delivered[label]) for label in SOURCES]
    assert (silence, len(gaps), charges) == ([1, 1], 2, [0, 0])
    assert {gap["source"]: gap["inserted_silence_frames"] for gap in gaps} == dict.fromkeys(
        SOURCES, CHUNK
    )
    for i, writer in enumerate(writers):
        expected = np.repeat(np.insert(np.arange(1, 49) + 100 * i, 4, 0), CHUNK)
        wav, rate = sf.read(writer.path, dtype="int16")
        assert rate == RATE
        assert saved.document.sources[i].frames == len(expected)
        np.testing.assert_array_equal(wav, expected)
        np.testing.assert_array_equal(np.concatenate(delivered[SOURCES[i]]).ravel(), expected)


@pytest.mark.parametrize("spacing", [0.0, 1.0])
def test_gap_storm_bounds_journal_without_losing_source_totals(tmp_path, monkeypatch, spacing):
    capture = CaptureJournal.create(tmp_path)
    with monkeypatch.context() as patch:
        # Isolate event accounting from disk latency, then really persist/reload.
        patch.setattr(capture, "_publish", lambda **kwargs: None)
        for i in range(2000):
            capture.event(
                "scheduling_gap",
                _elapsed=i * spacing,
                source=SOURCES[i % 2],
                inserted_silence_frames=CHUNK,
                gap_seconds=PERIOD + 0.001,
                omitted_seconds=0.001,
            )
    capture.finish()
    saved = CaptureJournal.load(tmp_path, capture.document.capture_id)
    events = saved.document.events
    assert events[-1]["kind"] == "capture_stopped"
    assert len(events) < 100
    assert (saved.directory / "journal.json").stat().st_size < 64 * 1024
    for source in SOURCES:
        gaps = [e["details"] for e in events[:-1] if e["details"]["source"] == source]
        assert sum(g["inserted_silence_frames"] for g in gaps) == 1000 * CHUNK
        assert sum(g["gap_seconds"] for g in gaps) == pytest.approx(1000 * (PERIOD + 0.001))
        assert sum(g["omitted_seconds"] for g in gaps) == pytest.approx(1.0)


def test_checkpoints_do_not_revalidate_unchanged_history(tmp_path, monkeypatch):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    capture.document.events *= 2000
    capture.validate()
    capture._publish()
    capture = CaptureJournal.load(tmp_path, capture.document.capture_id)
    writer = capture.open_writer(label="microphone", sample_rate=RATE, channels=1)
    validate = SessionEventMetadata.model_validate
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return validate(*args, **kwargs)

    monkeypatch.setattr(SessionEventMetadata, "model_validate", staticmethod(counted))
    try:
        capture.event("resumed", source="microphone", frames=0)
        writer.checkpoint()
    finally:
        writer.close()
    capture.validate()
    assert calls == 1


@pytest.mark.parametrize("mutation", ["append", "replace", "nested"])
def test_external_event_edits_are_revalidated(tmp_path, mutation):
    capture = CaptureJournal.create(tmp_path)
    capture.event("paused", source="microphone", frames=0)
    events = capture.document.events
    if mutation == "append":
        events.append({})
    elif mutation == "replace":
        events[0] = {}
    else:
        events[0]["details"]["frames"] = []
    with pytest.raises(ValidationError):
        capture.validate()
