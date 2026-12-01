"""Synthetic acceptance canary for the composed M5 A and M5 B privacy boundary.

Direct product components exercise the real operations. Reanchor to the integrated
A+B tree to validate its entrypoint and admission wiring.
"""

from __future__ import annotations

import json
import platform
import struct
import sys
import tempfile
from collections.abc import Iterator
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest
import soundfile
from fixtures.m5_settings_cases import DIAGNOSTICS_DEVICE_NAME, REDACTION_CANARIES
from here.application import (
    ApplicationEvent,
    ApplicationState,
    EventKind,
    StartRequest,
    create_default_controller,
)
from here.application.diagnostics_export import DiagnosticsExport
from here.cli import app
from here.config.paths import get_preferences_path
from here.intelligence.models import QuestionRequest
from here.intelligence.store import ProductIntelligence
from here.logging_setup import configure_logging
from here.memory.database import open_library
from here.memory.models import MeetingPatch, SearchPage, SearchQuery
from here.memory.portability import PortabilityService
from here.memory.search import SearchService
from here.memory.service import NotFound
from here.output.metadata import SessionMetadata
from here.recording import windows
from here.transcription import client as transcription_client
from here.ui.first_run import FirstRunDialog
from here.ui.gui import create_production_desktop
from loguru import logger
from openai import OpenAI
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QLabel, QPushButton
from pytestqt.qtbot import QtBot
from typer.testing import CliRunner

_LEGACY_ACCENT = "#31a09b"
_SAMPLE_RATE = 8000
_SYSTEM_DEVICE = "Salida sintética de bucle"
_PARTICIPANT = "Ágata Ñandú del mirador"
_LOG_NAMES = {"here.log", "here.1.log", "here.2.log"}
_SAFE_LOG_FIELDS = {
    "level",
    "time_utc",
    "stage",
    "error_type",
    "operation_id",
    "meeting_count",
    "segment_count",
    "claim_count",
    "citation_count",
    "bytes_count",
    "duration_seconds",
    "elapsed_seconds",
}


class _PcmInput:
    def __init__(self, sample: int) -> None:
        self._sample = sample
        self._reads = 0
        self.captured = Event()

    def get_read_available(self) -> int:
        return windows.WINDOWS_CAPTURE_CHUNK

    def read(self, frames: int, *, exception_on_overflow: bool) -> bytes:
        assert not exception_on_overflow
        self._reads += 1
        if self._reads == 5:
            # The reader writes and delivers each prior block before asking for more.
            self.captured.set()
        return struct.pack("<h", self._sample) * frames

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        pass


def _install_synthetic_hardware(monkeypatch: pytest.MonkeyPatch) -> tuple[_PcmInput, _PcmInput]:
    microphone, system = _PcmInput(1234), _PcmInput(-2345)

    class SyntheticPyAudio:
        def get_default_input_device_info(self) -> dict[str, object]:
            return {
                "index": 1,
                "name": DIAGNOSTICS_DEVICE_NAME,
                "defaultSampleRate": _SAMPLE_RATE,
                "maxInputChannels": 1,
            }

        def get_default_wasapi_loopback(self) -> dict[str, object]:
            return {
                "index": 2,
                "name": _SYSTEM_DEVICE,
                "defaultSampleRate": _SAMPLE_RATE,
                "maxInputChannels": 1,
            }

        def open(self, *, input_device_index: int, **kwargs: object) -> _PcmInput:
            assert kwargs["rate"] == _SAMPLE_RATE and kwargs["channels"] == 1
            return {1: microphone, 2: system}[input_device_index]

        def terminate(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=SyntheticPyAudio, paInt16=8)
    )
    # Run the real capture backend in process so its PortAudio seam can use PCM fixtures.
    # The capture writer, journal, block delivery and live transcription remain real.
    monkeypatch.setattr(windows, "WindowsRecordingHandle", windows._ThreadedWindowsRecording)
    return microphone, system


@pytest.fixture
def privacy_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "library"
    root.mkdir()
    dotenv = tmp_path / "synthetic.env"
    dotenv.write_text(f"OPENAI_API_KEY={REDACTION_CANARIES['credential']}\n", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(dotenv))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "legacy.ini"))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(root / "sessions"))
    monkeypatch.setenv("TRANSCRIPTION_MODEL", "gpt-4o-transcribe-diarize")
    monkeypatch.setenv("CLEANUP_ENABLED", "false")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def forbidden_network(*args: object, **kwargs: object) -> None:
        pytest.fail("The privacy canary must not open a network connection")

    monkeypatch.setattr("socket.socket.connect", forbidden_network)
    monkeypatch.setattr("socket.socket.connect_ex", forbidden_network)
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    configure_logging(root)
    try:
        yield root
    finally:
        logger.complete()
        logger.remove()


def _accept_first_run(qtbot: QtBot, tmp_path: Path, credential: str) -> tuple[Path, Path]:
    ini = tmp_path / "legacy.ini"
    legacy = QSettings(str(ini), QSettings.Format.IniFormat)
    legacy.setFallbacksEnabled(False)
    legacy.setValue("visual/accent", _LEGACY_ACCENT)
    legacy.sync()
    assert legacy.status() is QSettings.Status.NoError
    assert ini.is_file() and _LEGACY_ACCENT.encode() in ini.read_bytes()
    assert legacy.allKeys() == ["visual/accent"]

    preferences = tmp_path / "localappdata" / "here" / "settings.json"
    assert get_preferences_path() == preferences and not preferences.exists()
    desktop = create_production_desktop()
    try:
        desktop.show()
        dialog = desktop.main_window.findChild(FirstRunDialog)
        assert dialog is not None
        qtbot.waitUntil(dialog.isVisible)
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        assert "Credencial de OpenAI disponible." in labels
        assert all(credential not in label for label in labels)
        assert not preferences.exists()

        (continue_button,) = (
            button for button in dialog.findChildren(QPushButton) if button.text() == "Continuar"
        )
        qtbot.mouseClick(continue_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(preferences.is_file)
        assert desktop.preferences.accent.name() == _LEGACY_ACCENT
        assert not (tmp_path / "library" / "settings.json").exists()
    finally:
        desktop.main_window.hide()
        desktop.jobs.close()
        desktop.bridge.close()
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
    return ini, preferences


def _assert_no_canaries(payload: bytes, *, permit_device_metadata: bool = False) -> None:
    decoded = payload.decode("utf-8")
    canaries = (*REDACTION_CANARIES.values(), _PARTICIPANT, _SYSTEM_DEVICE)
    for canary in canaries:
        if permit_device_metadata and canary in {DIAGNOSTICS_DEVICE_NAME, _SYSTEM_DEVICE}:
            continue
        assert canary not in decoded
        assert json.dumps(canary, ensure_ascii=True)[1:-1] not in decoded


def _assert_diagnostics(root: Path, destination: Path) -> None:
    logger.complete()
    log_paths = set((root / "logs").glob("*.log"))
    assert 1 <= len(log_paths) <= 3
    assert {path.name for path in log_paths} <= _LOG_NAMES
    assert all(0 < path.stat().st_size <= 10 * 1024 * 1024 for path in log_paths)
    expected_logs = {f"logs/{path.name}": path.read_bytes() for path in log_paths}
    assert expected_logs["logs/here.log"].strip()
    for payload in expected_logs.values():
        _assert_no_canaries(payload)
        for line in payload.splitlines():
            event = json.loads(line)
            assert {"level", "time_utc"} <= event.keys() <= _SAFE_LOG_FIELDS

    devices = (DIAGNOSTICS_DEVICE_NAME, _SYSTEM_DEVICE)
    exporter = DiagnosticsExport(root, device_names=devices)
    preview = exporter.describe()
    expected_members = {"diagnostics.json", *expected_logs}
    assert set(preview) == expected_members and len(preview) == len(expected_members)
    assert not destination.exists()
    assert exporter.write(destination) == destination
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == preview
        for name in preview:
            payload = archive.read(name)
            _assert_no_canaries(payload, permit_device_metadata=name == "diagnostics.json")
            if name in expected_logs:
                assert payload == expected_logs[name]
            else:
                assert json.loads(payload) == {
                    "data_dir": str(root),
                    "device_names": list(devices),
                    "versions": {
                        "here": version("here"),
                        "python": platform.python_version(),
                        "platform": platform.system(),
                    },
                }


@pytest.mark.usefixtures("owned_desktops")
@pytest.mark.skipif(sys.platform != "win32", reason="programmatic capture requires Windows")
def test_m5_privacy_canary_record_search_ask_export_delete(
    privacy_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot
) -> None:
    transcript = REDACTION_CANARIES["transcript"]
    title = REDACTION_CANARIES["title"]
    question = REDACTION_CANARIES["question"]
    credential = REDACTION_CANARIES["credential"]
    credential_bytes = credential.encode()
    legacy_ini, preferences_json = _accept_first_run(qtbot, tmp_path, credential)
    inputs = _install_synthetic_hardware(monkeypatch)
    uploads: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/v1/audio/transcriptions"
        assert request.headers["authorization"] == f"Bearer {credential}"
        assert b"RIFF" in request.read()
        uploads.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "duration": 0.25,
                "text": transcript,
                "segments": [
                    {
                        "id": "seg_0",
                        "type": "transcript.text.segment",
                        "speaker": "A",
                        "start": 0.0,
                        "end": 0.25,
                        "text": transcript,
                    }
                ],
            },
        )

    with OpenAI(
        api_key=credential,
        base_url="https://synthetic.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond), trust_env=False),
    ) as transcription:

        def connect_transcription(*, api_key: str) -> OpenAI:
            assert api_key == credential
            return transcription

        monkeypatch.setattr(transcription_client, "OpenAI", connect_transcription)
        controller = create_default_controller()
        # No test-authored log events. The capture/transcription must produce them.
        logger.complete()
        active_log = privacy_root / "logs" / "here.log"
        log_bytes_before_capture = active_log.stat().st_size if active_log.exists() else 0
        recording = Event()

        def on_application_event(event: ApplicationEvent) -> None:
            if event.kind is EventKind.STATE_CHANGED and event.state is ApplicationState.RECORDING:
                recording.set()

        unsubscribe = controller.subscribe(on_application_event)
        try:
            controller.start(StartRequest(output_dir=privacy_root / "sessions"))
            assert recording.wait(10), "The controller must enter RECORDING"
            for source in inputs:
                assert source.captured.wait(10), "Each native reader must deliver four PCM blocks"
            assert controller.snapshot.state is ApplicationState.RECORDING
            controller.stop()
            snapshot = controller.wait_until_terminal(30)
        finally:
            unsubscribe()
            if controller.snapshot.has_active_work:
                controller.cancel()
                controller.wait_until_terminal(30)

    logger.complete()
    assert active_log.stat().st_size > log_bytes_before_capture
    assert uploads
    assert snapshot.state is ApplicationState.COMPLETED, snapshot.last_error
    assert snapshot.worker_complete and snapshot.memory_warning is None
    assert snapshot.session_dir is not None
    session = SessionMetadata.model_validate_json(
        (snapshot.session_dir / "session.json").read_bytes()
    )
    assert session.status == "completed" and session.live_pipeline_used
    assert tuple((s.label, s.device_name) for s in session.capture_sources) == (
        ("microphone", DIAGNOSTICS_DEVICE_NAME),
        ("system audio", _SYSTEM_DEVICE),
    )
    assert all(s.frames >= 4 * windows.WINDOWS_CAPTURE_CHUNK for s in session.capture_sources)
    assert soundfile.info(snapshot.session_dir / "audio.wav").frames > 0
    assert transcript in (snapshot.session_dir / "transcript.txt").read_text(encoding="utf-8")
    assert session.meeting_id is not None
    meeting_id = session.meeting_id

    memory = controller.memory_service
    assert memory.data_dir == privacy_root
    details = memory.get_meeting(meeting_id)
    assert details.meeting.active_revision_id
    edited = memory.update_meeting(
        meeting_id, MeetingPatch(title=title), details.meeting.row_version
    )
    assert edited.meeting.title == title
    with_participant = memory.add_meeting_participant(meeting_id, _PARTICIPANT)
    (participant,) = with_participant.participants
    assert participant.display_name == _PARTICIPANT

    search = SearchService(lambda: open_library(memory.data_dir))
    query = SearchQuery("trébol sintético")
    page = search.search(query)
    assert isinstance(page, SearchPage) and not page.degraded
    (hit,) = page.items
    assert (hit.meeting_id, hit.revision_id, hit.title) == (
        meeting_id,
        details.meeting.active_revision_id,
        title,
    )

    uploads_before_ask = tuple(uploads)
    intelligence = ProductIntelligence(memory)
    request = QuestionRequest(question, meeting_ids=(meeting_id,), mode="local")
    result = intelligence.ask(request, Event())
    assert result.answer.status == "ok" and result.answer.mode == "local" and not result.cached
    assert result.answer_id and result.request == request
    assert tuple(uploads) == uploads_before_ask
    presentation = intelligence.present(result)
    assert presentation is not None
    (citation,) = presentation.targets
    target = presentation.targets[citation]
    assert (citation.meeting_id, citation.revision_id, citation.segment_id, citation.quote) == (
        hit.meeting_id,
        hit.revision_id,
        hit.segment_id,
        transcript,
    )
    assert target.text == transcript and target.audio_path is not None
    assert soundfile.info(target.audio_path).frames > 0

    portable = PortabilityService(memory)
    portable_zip = tmp_path / "selected-meeting.here.zip"
    published = portable.export(
        (meeting_id,),
        portable_zip,
        include_audio=True,
        progress=lambda _: None,
        cancellation=lambda: False,
    )
    assert published.path == portable_zip and published.archive_bytes == portable_zip.stat().st_size
    assert published.included_answer_ids == (result.answer_id,)
    summary = portable.inspect(portable_zip)
    assert summary.meeting_ids == (meeting_id,) and summary.manifest.audio_included
    assert summary.manifest.participant_ids == (participant.id,)
    assert summary.manifest.answer_ids == (result.answer_id,) and not summary.manifest.omitted
    with ZipFile(portable_zip) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == summary.entry_count
        for name in archive.namelist():
            assert credential_bytes not in name.encode()
            assert credential_bytes not in archive.read(name)
        for entry in summary.manifest.files:
            body = archive.read(entry.path)
            assert len(body) == entry.size and sha256(body).hexdigest() == entry.sha256
        prefix = f"meetings/{meeting_id}"
        assert json.loads(archive.read(f"{prefix}/meeting.json"))["title"] == title
        assert (
            transcript
            in json.loads(archive.read(f"{prefix}/revisions/1/revision.json"))["presentation_text"]
        )
        assert json.loads(archive.read("participants.json"))["participants"] == [
            {"id": participant.id, "display_name": _PARTICIPANT}
        ]
        assert json.loads(archive.read(f"answers/{result.answer_id}.json"))["question"] == question

    runner = CliRunner()
    delete = ["meetings", "delete", meeting_id, "--json"]
    unconfirmed = runner.invoke(app, delete)
    assert unconfirmed.exit_code != 0 and "--yes" in unconfirmed.output
    assert memory.get_meeting(meeting_id).meeting.title == title
    confirmed = runner.invoke(app, [*delete, "--yes"])
    assert confirmed.exit_code == 0, confirmed.output
    deleted = json.loads(confirmed.stdout)
    assert (deleted["status"], deleted["meeting_id"]) == ("completed", meeting_id)
    with pytest.raises(NotFound):
        memory.get_meeting(meeting_id)
    remaining = search.search(query)
    assert isinstance(remaining, SearchPage) and not remaining.degraded and not remaining.items
    assert intelligence.get_answer(result.answer_id) is None
    assert not target.audio_path.exists()
    assert portable.inspect(portable_zip).meeting_ids == (meeting_id,)
    ini_bytes = legacy_ini.read_bytes()
    prefs_bytes = preferences_json.read_bytes()
    assert _LEGACY_ACCENT.encode() in ini_bytes
    preferences = json.loads(prefs_bytes)
    assert preferences["schema_version"] == 1
    assert preferences["accent"] == _LEGACY_ACCENT
    assert credential_bytes not in ini_bytes and credential_bytes not in prefs_bytes
    _assert_diagnostics(privacy_root, tmp_path / "diagnostics.zip")
