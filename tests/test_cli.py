from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import here.application.processing as processing_module
import here.cli as cli_module
import pytest
import typer
from here.output.metadata import ErrorMetadata
from here.output.session_writer import write_session_artifacts
from here.recording.diagnostics import AudioDeviceInfo, SignalTestResult
from typer.testing import CliRunner

runner = CliRunner()


def _lifecycle_cli_json(arguments, expected_exit=0):
    result = runner.invoke(cli_module.app, ["memory", *arguments, "--json"])
    assert result.exit_code == expected_exit, result.output + repr(result.exception)
    assert result.stdout.strip(), result.output
    return json.loads(result.stdout)


@pytest.fixture
def lifecycle_cli(tmp_path, monkeypatch):
    from here.memory.service import MemoryService
    from memory_fixtures import MEETING_ID, make_session

    root = tmp_path / "data"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(tmp_path / "sessions"))

    def forbidden(*args, **kwargs):
        pytest.fail("Lifecycle CLI allocated provider/network work")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.transcription.client.build_client", forbidden)
    memory = MemoryService(root)
    source = make_session(tmp_path / "source", meeting_id=MEETING_ID)
    assert memory.ingest_session(source.directory).status == "inserted"
    return memory, MEETING_ID


def test_memory_lifecycle_cli_rename_persists_unicode_title_and_current_version(lifecycle_cli):
    memory, identity = lifecycle_cli
    version = memory.show(identity)["meeting"]["row_version"]
    result = _lifecycle_cli_json(["rename", identity, "Agenda sintética ágil"])
    assert result["meeting"]["title"] == "Agenda sintética ágil"
    assert memory.show(identity)["meeting"]["row_version"] == version + 1


@pytest.mark.parametrize("assign", [False, True])
def test_memory_lifecycle_cli_participant_links_and_optionally_assigns_stored_key(
    lifecycle_cli, assign
):
    import sqlite3
    from contextlib import closing

    memory, identity = lifecycle_cli
    shown = memory.show(identity)
    arguments = ["participant", identity, "Persona sintética"]
    if assign:
        arguments += ["--speaker", shown["segments"][0]["speaker_key"]]
    result = _lifecycle_cli_json(arguments)
    assert isinstance(result, dict)
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        participants = connection.execute("SELECT id,display_name FROM participants").fetchall()
        assert len(participants) == 1 and participants[0][1] == "Persona sintética"
        assert connection.execute(
            "SELECT meeting_id,participant_id FROM meeting_participants"
        ).fetchall() == [
            (identity, participants[0][0]),
        ]
        assignments = connection.execute(
            "SELECT revision_id,speaker_key,participant_id FROM speaker_assignments"
        ).fetchall()
        assert assignments == (
            [
                (
                    shown["meeting"]["active_revision_id"],
                    shown["segments"][0]["speaker_key"],
                    participants[0][0],
                )
            ]
            if assign
            else []
        )
    assert memory.show(identity)["segments"] == shown["segments"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["rename", "not-a-uuid", "Name"],
        ["participant", "not-a-uuid", "Name"],
        ["participant", "11111111-1111-4111-8111-111111111111", "  "],
        ["participant", "11111111-1111-4111-8111-111111111111", "Name", "--speaker", "speaker_0"],
    ],
)
def test_memory_lifecycle_cli_invalid_input_is_json_exit_two(lifecycle_cli, arguments):
    import sqlite3
    from contextlib import closing

    error = _lifecycle_cli_json(arguments, 2)
    assert error["error"]
    memory, _identity = lifecycle_cli
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        assert connection.execute("SELECT COUNT(*) FROM participants").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM speaker_assignments").fetchone()[0] == 0


@pytest.mark.parametrize("command", ["rename", "participant"])
def test_memory_lifecycle_cli_missing_meeting_is_json_exit_three(lifecycle_cli, command):
    error = _lifecycle_cli_json([command, "22222222-2222-4222-8222-222222222222", "Absent"], 3)
    assert error["error"]


@pytest.mark.parametrize("command", ["rename", "participant"])
def test_memory_lifecycle_cli_corrupt_catalog_is_json_exit_four(tmp_path, monkeypatch, command):
    root = tmp_path / "catalog"
    root.mkdir()
    database = root / "library.sqlite3"
    database.write_bytes(b"Synthetic corrupt lifecycle database")
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    error = _lifecycle_cli_json([command, "11111111-1111-4111-8111-111111111111", "Name"], 4)
    assert error["error"]
    assert database.read_bytes() == b"Synthetic corrupt lifecycle database"


def test_memory_lifecycle_cli_reconcile_exposes_detailed_local_outcomes(lifecycle_cli):
    memory, identity = lifecycle_cli
    memory.set_status(identity, "processing")
    result = _lifecycle_cli_json(["reconcile"])
    assert all(
        isinstance(result[name], list)
        for name in ("warnings", "completed", "reverted", "marked", "skipped")
    )
    assert any(item["identity"] == identity and item["reason"] for item in result["marked"])
    assert memory.show(identity)["meeting"]["status"] == "interrupted"


def test_memory_lifecycle_cli_stale_rename_is_json_conflict_without_overwrite(
    lifecycle_cli, monkeypatch
):
    from here.memory import models
    from here.memory.service import MemoryService

    memory, identity = lifecycle_cli
    original = MemoryService.update_meeting
    competed = []

    def concurrent_edit(self, meeting_id, patch, expected_version):
        if not competed:
            competed.append(meeting_id)
            original(
                memory,
                meeting_id,
                models.MeetingPatch(title="Concurrent winner"),
                expected_version=expected_version,
            )
        return original(self, meeting_id, patch, expected_version=expected_version)

    monkeypatch.setattr(MemoryService, "update_meeting", concurrent_edit)
    error = _lifecycle_cli_json(["rename", identity, "Stale CLI loser"], 3)
    assert error["error"]
    assert competed == [identity]
    assert memory.show(identity)["meeting"]["title"] == "Concurrent winner"


class _FakeSource:
    label = "microphone"
    device_name = "Asterisk Nova"
    sample_rate = 16000
    channels = 1
    frames = 32000

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate


class _FakeSession:
    def __init__(self) -> None:
        self.cleaned = False
        self.sources = [_FakeSource()]

    @property
    def duration_seconds(self) -> float:
        return max(source.duration_seconds for source in self.sources)

    def cleanup(self) -> None:
        self.cleaned = True


def _patch_recoverable_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "materialize_normalized_session",
        lambda session, working_dir, output_name: session,
    )


class _FrozenDateTime:
    @staticmethod
    def now() -> datetime:
        return datetime(2026, 4, 10, 22, 0, 0)


class _SequentialDateTime:
    calls = 0

    @classmethod
    def now(cls) -> datetime:
        cls.calls += 1
        if cls.calls == 1:
            return datetime(2026, 4, 10, 22, 0, 0)
        return datetime(2026, 4, 10, 22, 5, 0)


class _FakeLiveController:
    def __init__(self, result: object | None = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.aborted = False
        self.cleaned = False

    def complete(self) -> object:
        if self.error is not None:
            raise self.error
        return self.result

    def abort(self) -> None:
        self.aborted = True

    def cleanup(self) -> None:
        self.cleaned = True


def test_save_transcription_writes_file_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = _FakeSession()
    captured: dict[str, object] = {}

    def _transcribe_recording_session(
        recorded_session: object, **kwargs: object
    ) -> SimpleNamespace:
        del recorded_session
        captured.update(kwargs)
        return SimpleNamespace(final_text="hola")

    monkeypatch.setattr(cli_module, "transcribe_recording_session", _transcribe_recording_session)
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)
    _patch_recoverable_audio(monkeypatch)

    cli_module._save_transcription(session, tmp_path)

    output_dir = tmp_path / "20260410_220000"
    output_file = output_dir / "transcript.txt"
    metadata_file = output_dir / "session.json"
    markdown_file = output_dir / "transcript.md"
    chunks_file = output_dir / "chunks.json"
    assert output_file.read_text(encoding=cli_module.TRANSCRIPT_ENCODING) == "hola"
    assert metadata_file.exists()
    assert markdown_file.exists()
    assert chunks_file.exists()
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["session_id"] == "20260410_220000"
    assert metadata["duration_seconds"] == 2.0
    assert metadata["sources"][0]["label"] == "microphone"
    assert metadata["sources"][0]["device_name"] == "Asterisk Nova"
    assert metadata["transcription_model"] == "gpt-4o-transcribe-diarize"
    assert metadata["alt_model_used"] is False
    assert metadata["live_pipeline_attempted"] is False
    assert metadata["fallback_used"] is False
    assert metadata["status"] == "completed"
    assert metadata["recoverable_audio"] == "audio.wav"
    assert json.loads(chunks_file.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "chunks": [],
    }
    markdown = markdown_file.read_text(encoding="utf-8")
    assert "# Recording 2026-04-10 22:00" in markdown
    assert "- Session ID: `20260410_220000`" in markdown
    assert session.cleaned
    assert captured["use_alt_transcription_model"] is False


def test_save_transcription_uses_recording_completion_time_for_session_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session = _FakeSession()
    _SequentialDateTime.calls = 0

    def _transcribe_recording_session(
        recorded_session: object, **kwargs: object
    ) -> SimpleNamespace:
        del recorded_session, kwargs
        cli_module.datetime.now()
        return SimpleNamespace(final_text="hola")

    monkeypatch.setattr(cli_module, "transcribe_recording_session", _transcribe_recording_session)
    monkeypatch.setattr(cli_module, "datetime", _SequentialDateTime)
    _patch_recoverable_audio(monkeypatch)

    cli_module._save_transcription(session, tmp_path)

    assert (tmp_path / "20260410_220000" / "session.json").exists()
    assert not (tmp_path / "20260410_220500").exists()


def test_save_transcription_can_use_alt_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = _FakeSession()
    captured: dict[str, object] = {}

    def _transcribe_recording_session(
        recorded_session: object, **kwargs: object
    ) -> SimpleNamespace:
        del recorded_session
        captured.update(kwargs)
        return SimpleNamespace(final_text="hola")

    monkeypatch.setattr(cli_module, "transcribe_recording_session", _transcribe_recording_session)
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)
    _patch_recoverable_audio(monkeypatch)

    cli_module._save_transcription(session, tmp_path, use_alt_transcription_model=True)

    assert captured["use_alt_transcription_model"] is True


def test_save_transcription_preserves_audio_when_transcription_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session = _FakeSession()
    monkeypatch.setattr(
        cli_module,
        "transcribe_recording_session",
        lambda recorded_session, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)
    _patch_recoverable_audio(monkeypatch)

    with pytest.raises(RuntimeError, match="Transcription failed"):
        cli_module._save_transcription(session, tmp_path)

    output_dir = tmp_path / "20260410_220000"
    assert (output_dir / "session.json").exists()
    assert (output_dir / "chunks.json").exists()
    assert (output_dir / "errors.json").exists()
    metadata = json.loads((output_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["failure_stage"] == "offline_transcription"
    assert metadata["recoverable_audio"] == "audio.wav"
    assert session.cleaned


def test_save_transcription_writes_failed_session_when_recoverable_audio_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session = _FakeSession()
    live_controller = _FakeLiveController()
    monkeypatch.setattr(
        cli_module,
        "materialize_normalized_session",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)

    with pytest.raises(RuntimeError, match="Recoverable audio preparation failed"):
        cli_module._save_transcription(session, tmp_path, live_controller=live_controller)

    output_dir = tmp_path / "20260410_220000"
    assert (output_dir / "session.json").exists()
    assert (output_dir / "chunks.json").exists()
    assert (output_dir / "errors.json").exists()
    assert not (output_dir / "audio.wav").exists()
    metadata = json.loads((output_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["failure_stage"] == "recoverable_audio"
    assert metadata["recoverable_audio"] is None
    errors = json.loads((output_dir / "errors.json").read_text(encoding="utf-8"))
    assert errors["errors"][0]["stage"] == "recoverable_audio"
    assert errors["errors"][0]["type"] == "OSError"
    assert errors["errors"][0]["message"] == "disk full"
    assert not session.cleaned
    assert live_controller.aborted


def test_transcribe_session_prefers_live_result() -> None:
    live_controller = _FakeLiveController(result=SimpleNamespace(final_text="live"))

    result = cli_module._transcribe_session(
        _FakeSession(),
        live_controller=live_controller,
    )

    assert result.final_text == "live"


def test_transcribe_session_falls_back_to_offline_when_live_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_controller = _FakeLiveController(error=RuntimeError("live failed"))
    captured: dict[str, object] = {}

    def _transcribe_recording_session(
        recorded_session: object, **kwargs: object
    ) -> SimpleNamespace:
        del recorded_session
        captured.update(kwargs)
        return SimpleNamespace(final_text="offline")

    monkeypatch.setattr(cli_module, "transcribe_recording_session", _transcribe_recording_session)

    result = cli_module._transcribe_session(
        _FakeSession(),
        use_alt_transcription_model=True,
        live_controller=live_controller,
    )

    assert result.final_text == "offline"
    assert captured["use_alt_transcription_model"] is True


def test_run_recording_wraps_runtime_errors_as_typer_exit(tmp_path: Path) -> None:
    class _Controller:
        snapshot = SimpleNamespace(
            state=cli_module.ApplicationState.FAILED,
            last_error=SimpleNamespace(message="broken"),
            has_active_work=False,
            worker_complete=True,
        )

        def start(self, request: object) -> None:
            del request

    controller = _Controller()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(cli_module, "create_default_controller", lambda: controller)
    with pytest.raises(typer.Exit) as exc_info:
        cli_module._run_recording(
            cli_module.record_mic_until_enter,
            tmp_path,
            expected_source_count=1,
        )
    monkeypatch.undo()

    assert exc_info.value.exit_code == 1


@pytest.mark.parametrize("input_error", [EOFError("stdin closed"), RuntimeError("stdin failed")])
def test_run_recording_cleans_up_active_work_after_unexpected_input_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    input_error: Exception,
) -> None:
    class Controller:
        def __init__(self) -> None:
            self.snapshot = SimpleNamespace(
                state=cli_module.ApplicationState.IDLE,
                last_error=None,
                has_active_work=False,
                worker_complete=True,
            )
            self.cancelled = False
            self.waited = False

        def start(self, request: object) -> None:
            del request
            self.snapshot = SimpleNamespace(
                state=cli_module.ApplicationState.RECORDING,
                last_error=None,
                has_active_work=True,
                worker_complete=False,
            )

        def cancel(self) -> None:
            self.cancelled = True
            self.snapshot = SimpleNamespace(
                state=cli_module.ApplicationState.CANCELLED,
                last_error=None,
                has_active_work=False,
                worker_complete=False,
            )

        def wait_until_terminal(self) -> object:
            self.waited = True
            return self.snapshot

    controller = Controller()
    monkeypatch.setattr(cli_module, "create_default_controller", lambda: controller)
    monkeypatch.setattr(
        "builtins.input",
        lambda: (_ for _ in ()).throw(input_error),
    )

    with pytest.raises(typer.Exit) as exc_info:
        cli_module._run_recording(
            cli_module.record_mic_until_enter,
            tmp_path,
            expected_source_count=1,
        )

    assert exc_info.value.exit_code == 1
    assert controller.cancelled
    assert controller.waited


def test_record_main_uses_settings_directory_when_no_subcommand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def _run_recording(
        capture_fn: object,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        expected_source_count: int,
    ) -> None:
        captured["capture_fn"] = capture_fn
        captured["target_dir"] = target_dir
        captured["use_alt_transcription_model"] = use_alt_transcription_model
        captured["expected_source_count"] = expected_source_count

    monkeypatch.setattr(cli_module, "_run_recording", _run_recording)
    monkeypatch.setattr(
        cli_module, "get_settings", lambda: SimpleNamespace(TRANSCRIPTIONS_DIR=tmp_path)
    )

    cli_module.record_main(SimpleNamespace(invoked_subcommand=None), None)

    assert captured["capture_fn"] is cli_module.record_both_until_enter
    assert captured["target_dir"] == tmp_path
    assert captured["use_alt_transcription_model"] is False
    assert captured["expected_source_count"] == 2


def test_record_main_returns_early_when_subcommand_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_module,
        "_run_recording",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    cli_module.record_main(SimpleNamespace(invoked_subcommand="alt"), None)


def test_devices_command_prints_windows_audio_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "get_windows_audio_devices",
        lambda: [
            AudioDeviceInfo(
                source="microphone",
                name="Mic",
                index=1,
                sample_rate=48000,
                channels=1,
            ),
            AudioDeviceInfo(
                source="system audio",
                name="Speakers",
                index=2,
                sample_rate=48000,
                channels=2,
            ),
        ],
    )

    result = runner.invoke(cli_module.app, ["devices"])

    assert result.exit_code == 0
    assert "microphone: Mic" in result.output
    assert "system audio: Speakers" in result.output


def test_audio_test_command_prints_signal_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "test_windows_audio_signal",
        lambda source, *, duration_seconds: SignalTestResult(
            source=source,
            device=AudioDeviceInfo(
                source=source,
                name="Mic",
                index=1,
                sample_rate=48000,
                channels=1,
            ),
            duration_seconds=duration_seconds,
            peak=0.25,
            rms=0.1,
            has_signal=True,
        ),
    )

    result = runner.invoke(cli_module.app, ["test", "mic", "--duration", "0.5"])

    assert result.exit_code == 0
    assert "peak=0.2500" in result.output
    assert "status=signal detected" in result.output


def test_trans_command_transcribes_external_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "external.wav"
    audio_path.write_bytes(b"audio")
    output_dir = tmp_path / "transcriptions"

    monkeypatch.setattr(
        processing_module.sf,
        "info",
        lambda path: SimpleNamespace(samplerate=16000, channels=1, frames=32000),
    )
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)

    def _materialize_normalized_session(
        session: object, working_dir: Path, output_name: str
    ) -> _FakeSession:
        (working_dir / output_name).write_bytes(b"normalized")
        return _FakeSession()

    monkeypatch.setattr(
        cli_module, "materialize_normalized_session", _materialize_normalized_session
    )
    monkeypatch.setattr(
        cli_module,
        "transcribe_recording_session",
        lambda session, **kwargs: SimpleNamespace(final_text="external transcript", chunks=[]),
    )

    result = runner.invoke(
        cli_module.app, ["trans", str(audio_path), "--output-dir", str(output_dir)]
    )

    assert result.exit_code == 0
    session_dir = output_dir / "20260410_220000"
    assert (session_dir / "audio.wav").exists()
    assert (session_dir / "transcript.txt").read_text(encoding=cli_module.TRANSCRIPT_ENCODING) == (
        "external transcript"
    )
    metadata = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["recoverable_audio"] == "audio.wav"


def test_trans_command_writes_failed_session_when_recoverable_audio_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "external.wav"
    audio_path.write_bytes(b"audio")
    output_dir = tmp_path / "transcriptions"

    monkeypatch.setattr(
        processing_module.sf,
        "info",
        lambda path: SimpleNamespace(samplerate=16000, channels=1, frames=32000),
    )
    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)
    monkeypatch.setattr(
        cli_module,
        "materialize_normalized_session",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    result = runner.invoke(
        cli_module.app, ["trans", str(audio_path), "--output-dir", str(output_dir)]
    )

    assert result.exit_code == 1
    session_dir = output_dir / "20260410_220000"
    assert (session_dir / "session.json").exists()
    assert (session_dir / "errors.json").exists()
    assert not (session_dir / "audio.wav").exists()
    metadata = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["failure_stage"] == "recoverable_audio"
    assert metadata["recoverable_audio"] is None


def test_trans_command_completes_failed_session_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import wave

    session_dir = tmp_path / "transcriptions" / "20260410_220000"
    session_dir.mkdir(parents=True)
    audio_path = session_dir / "audio.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x01\x00" * 32000)
    write_session_artifacts(
        session=_FakeSession(),
        target_dir=tmp_path / "transcriptions",
        completed_at=datetime(2026, 4, 10, 22, 0, 0),
        transcription_model="gpt-4o-transcribe-diarize",
        cleanup_model="gpt-4.1-mini",
        cleanup_enabled=False,
        alt_model_used=False,
        live_pipeline_attempted=True,
        live_pipeline_used=False,
        fallback_used=True,
        status="failed",
        failure_stage="offline_transcription",
        recoverable_audio="audio.wav",
        errors=[
            ErrorMetadata(
                stage="offline_transcription",
                type="RuntimeError",
                message="no credits",
                retryable=True,
                occurred_at=datetime(2026, 4, 10, 22, 1, 0),
            )
        ],
        session_dir=session_dir,
        session_id="20260410_220000",
    )

    monkeypatch.setattr(cli_module, "datetime", _FrozenDateTime)
    monkeypatch.setattr(
        cli_module,
        "transcribe_recording_session",
        lambda session, **kwargs: SimpleNamespace(final_text="recovered", chunks=[]),
    )

    result = runner.invoke(cli_module.app, ["trans", str(audio_path)])

    assert result.exit_code == 0
    assert (session_dir / "transcript.txt").read_text(
        encoding=cli_module.TRANSCRIPT_ENCODING
    ) == "recovered"
    assert not (session_dir / "errors.json").exists()
    metadata = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["fallback_used"] is True


def test_error_metadata_includes_wrapped_root_cause() -> None:
    try:
        try:
            raise ValueError("no credits")
        except ValueError as exc:
            raise RuntimeError("Transcription failed") from exc
    except RuntimeError as exc:
        error = cli_module._error_metadata("offline_transcription", exc)

    assert error.type == "RuntimeError"
    assert error.message == "Transcription failed"
    assert error.cause_type == "ValueError"
    assert error.cause_message == "no credits"


def test_record_alt_command_uses_alt_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def _run_recording(
        capture_fn: object,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        expected_source_count: int,
    ) -> None:
        captured["capture_fn"] = capture_fn
        captured["target_dir"] = target_dir
        captured["use_alt_transcription_model"] = use_alt_transcription_model
        captured["expected_source_count"] = expected_source_count

    monkeypatch.setattr(cli_module, "_run_recording", _run_recording)
    monkeypatch.setattr(
        cli_module, "get_settings", lambda: SimpleNamespace(TRANSCRIPTIONS_DIR=tmp_path)
    )

    result = runner.invoke(cli_module.app, ["record", "alt"])

    assert result.exit_code == 0
    assert captured["capture_fn"] is cli_module.record_both_until_enter
    assert captured["target_dir"] == tmp_path
    assert captured["use_alt_transcription_model"] is True
    assert captured["expected_source_count"] == 2


def test_record_mic_command_uses_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def _run_recording(
        capture_fn: object,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        expected_source_count: int,
    ) -> None:
        captured["capture_fn"] = capture_fn
        captured["target_dir"] = target_dir
        captured["use_alt_transcription_model"] = use_alt_transcription_model
        captured["expected_source_count"] = expected_source_count

    monkeypatch.setattr(cli_module, "_run_recording", _run_recording)
    monkeypatch.setattr(
        cli_module, "get_settings", lambda: SimpleNamespace(TRANSCRIPTIONS_DIR=tmp_path)
    )

    result = runner.invoke(cli_module.app, ["record", "mic"])

    assert result.exit_code == 0
    assert captured["capture_fn"] is cli_module.record_mic_until_enter
    assert captured["target_dir"] == tmp_path
    assert captured["use_alt_transcription_model"] is False
    assert captured["expected_source_count"] == 1


def test_record_mic_alt_command_uses_alt_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def _run_recording(
        capture_fn: object,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        expected_source_count: int,
    ) -> None:
        captured["capture_fn"] = capture_fn
        captured["target_dir"] = target_dir
        captured["use_alt_transcription_model"] = use_alt_transcription_model
        captured["expected_source_count"] = expected_source_count

    monkeypatch.setattr(cli_module, "_run_recording", _run_recording)
    monkeypatch.setattr(
        cli_module, "get_settings", lambda: SimpleNamespace(TRANSCRIPTIONS_DIR=tmp_path)
    )

    result = runner.invoke(cli_module.app, ["record", "mic", "alt"])

    assert result.exit_code == 0
    assert captured["capture_fn"] is cli_module.record_mic_until_enter
    assert captured["target_dir"] == tmp_path
    assert captured["use_alt_transcription_model"] is True
    assert captured["expected_source_count"] == 1


def test_record_os_alt_command_uses_alt_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def _run_recording(
        capture_fn: object,
        target_dir: Path,
        *,
        use_alt_transcription_model: bool = False,
        expected_source_count: int,
    ) -> None:
        captured["capture_fn"] = capture_fn
        captured["target_dir"] = target_dir
        captured["use_alt_transcription_model"] = use_alt_transcription_model
        captured["expected_source_count"] = expected_source_count

    monkeypatch.setattr(cli_module, "_run_recording", _run_recording)
    monkeypatch.setattr(
        cli_module, "get_settings", lambda: SimpleNamespace(TRANSCRIPTIONS_DIR=tmp_path)
    )

    result = runner.invoke(cli_module.app, ["record", "os", "alt"])

    assert result.exit_code == 0
    assert captured["capture_fn"] is cli_module.record_os_until_enter
    assert captured["target_dir"] == tmp_path
    assert captured["use_alt_transcription_model"] is True
    assert captured["expected_source_count"] == 1


# Task 5: actual CLI adapters and real temporary catalog; no new public flags.
def test_memory_delete_cli_requires_yes_without_touching_rows_or_owned_files(lifecycle_cli):
    memory, identity = lifecycle_cli
    help_result = runner.invoke(cli_module.app, ["memory", "delete", "--help"])
    assert help_result.exit_code == 0, help_result.output
    before = memory.show(identity)
    result = runner.invoke(cli_module.app, ["memory", "delete", identity, "--json"])
    assert result.exit_code == 2, result.output
    assert memory.show(identity) == before
    assert not (memory.data_dir / ".deletions" / f"{identity}.json").exists()


def test_memory_delete_cli_yes_purges_real_meeting_and_returns_typed_result(lifecycle_cli):
    memory, identity = lifecycle_cli
    result = _lifecycle_cli_json(["delete", identity, "--yes"])
    assert result["status"] == "completed" and result["meeting_id"] == identity
    assert isinstance(result["reason"], str)
    assert result["error_category"] is None
    assert memory.show(identity) is None
    assert not list((memory.data_dir / "meetings" / identity).rglob("*"))


def test_memory_delete_cli_pending_is_distinct_from_rejected_io(lifecycle_cli):
    memory, identity = lifecycle_cli
    unknown = memory.data_dir / "meetings" / identity / "keep-unknown.txt"
    unknown.write_text("unregistered synthetic material")
    result = _lifecycle_cli_json(["delete", identity, "--yes"], 4)
    assert result["status"] == "pending" and result["meeting_id"] == identity
    assert result["reason"] and result["error_category"] == "io"
    assert unknown.read_text() == "unregistered synthetic material"
    assert memory.show(identity) is None


@pytest.mark.parametrize(
    "identity,exit_code",
    [
        ("invalid-identity", 2),
        ("99999999-9999-4999-8999-999999999999", 3),
    ],
)
def test_memory_delete_cli_validation_keeps_existing_error_categories(
    lifecycle_cli, identity, exit_code
):
    memory, original = lifecycle_cli
    result = _lifecycle_cli_json(["delete", identity, "--yes"], exit_code)
    assert result["error_category"] == ("invalid_input" if exit_code == 2 else "conflict")
    assert memory.show(original) is not None


def test_memory_reindex_cli_delegates_to_single_real_index_use_case(lifecycle_cli):
    import sqlite3
    from contextlib import closing

    memory, identity = lifecycle_cli
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        connection.execute("DELETE FROM segments_fts")
        connection.commit()
    result = _lifecycle_cli_json(["reindex"])
    assert result["indexed_meetings"] == 1 and result["indexed_segments"] == 2
    assert isinstance(result["warnings"], list)
    with closing(sqlite3.connect(memory.data_dir / "library.sqlite3")) as connection:
        assert connection.execute("SELECT DISTINCT meeting_id FROM segments_fts").fetchall() == [
            (identity,)
        ]


_INTELLIGENCE_QUOTE = "Confirmar el montaje."
_INTELLIGENCE_FIRST = f"😀 Ágata: {_INTELLIGENCE_QUOTE}"
_INTELLIGENCE_SECOND = "Revisar los planos."


@pytest.fixture
def intelligence_cli(tmp_path, monkeypatch):
    import httpx
    from here.intelligence import providers
    from here.memory.service import MemoryService
    from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session, write_json
    from openai import OpenAI
    from test_intelligence_provider import response_body

    root = tmp_path / "library"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("INTELLIGENCE_MODEL", "gpt-6-luna")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def reject_network(*args, **kwargs):
        pytest.fail("Unexpected real network access")

    monkeypatch.setattr("socket.socket.connect", reject_network)
    sent = []

    def respond(request):
        wire = json.loads(json.loads(request.content)["input"])
        sent.append(wire)
        if wire["extraction_kinds"]:
            block = next(
                block for block in wire["evidence"] if block["text"] == _INTELLIGENCE_SECOND
            )
            payload = {
                "claims": [],
                "extractions": [
                    {
                        "kind": "task",
                        "text": _INTELLIGENCE_SECOND,
                        "evidence_ids": [block["id"]],
                        "owner_text": None,
                        "due_text": None,
                    }
                ],
            }
        else:
            block = next(
                block for block in wire["evidence"] if block["text"] == _INTELLIGENCE_FIRST
            )
            payload = {
                "claims": [
                    {
                        "kind": "synthesis",
                        "text": "Síntesis sobre el montaje.",
                        "evidence_ids": [block["id"]],
                        "quotes": [_INTELLIGENCE_QUOTE],
                        "uncertainty": False,
                    }
                ],
                "extractions": [],
            }
        response = response_body(payload)
        response["usage"] = {
            "input_tokens": 125,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 12,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 137,
        }
        return httpx.Response(200, json=response)

    def build_client():
        return OpenAI(
            api_key="synthetic-test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(respond), trust_env=False),
        )

    monkeypatch.setattr(providers, "build_client", build_client)
    session = make_session(
        tmp_path / "complete",
        meeting_id=MEETING_ID,
        transcript_text=f"{_INTELLIGENCE_FIRST}\n{_INTELLIGENCE_SECOND}",
        segments=[
            {"text": _INTELLIGENCE_FIRST, "start": 0.0, "end": 1.0},
            {"text": _INTELLIGENCE_SECOND, "start": None, "end": None},
        ],
    )
    partial = make_session(tmp_path / "partial", meeting_id=OTHER_MEETING_ID)
    metadata = json.loads(partial.metadata.read_text(encoding="utf-8"))
    metadata["status"] = "failed"
    write_json(partial.metadata, metadata)
    memory = MemoryService(root)
    assert memory.ingest_session(session.directory).status == "inserted"
    assert memory.ingest_session(partial.directory).status == "inserted"
    return memory, MEETING_ID, OTHER_MEETING_ID, sent


def _intelligence_arguments(command, meeting_id, *, question="montaje"):
    return (
        ["ask", question, "--meeting", meeting_id] if command == "ask" else ["extract", meeting_id]
    )


def _intelligence_result(arguments, status=0, *, mode="provider"):
    result = runner.invoke(cli_module.app, [*arguments, "--mode", mode, "--json"])
    assert result.exit_code == status, result.output + repr(result.exception)
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (["ask", "montaje"], 2),
        (["ask", "montaje", "--all", "--meeting", "11111111"], 2),
        (["ask", "montaje", "--meeting", "invalid"], 2),
        (["extract", "invalid"], 2),
        (["ask", "montaje", "--meeting", "eeeeeeee"], 3),
        (["extract", "eeeeeeee"], 3),
    ],
)
def test_intelligence_cli_validates_arguments_and_scope_before_credential(
    intelligence_cli, arguments, code
):
    *_, sent = intelligence_cli
    result = _intelligence_result(arguments, code)
    assert result["error_category"] == ("invalid_input" if code == 2 else "conflict")
    assert "status" not in result
    assert sent == []


def _assert_key_error(result):
    assert result["error_category"] == "provider"
    assert "OPENAI_API_KEY" in json.dumps(result)
    assert {"cached", "status", "claims", "extractions"}.isdisjoint(result)


@pytest.mark.parametrize("command", ["ask", "extract"])
def test_intelligence_cli_needs_provider_key_on_miss_and_on_eligible_hit(
    intelligence_cli, monkeypatch, command
):
    _, meeting_id, _, sent = intelligence_cli
    arguments = _intelligence_arguments(command, meeting_id[:8])
    _assert_key_error(_intelligence_result(arguments, 5))
    assert sent == []

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    first = _intelligence_result(arguments)
    assert first["status"] == "ok" and first["cached"] is False
    assert _intelligence_result(arguments) == {**first, "cached": True}
    assert len(sent) == 1

    monkeypatch.delenv("OPENAI_API_KEY")
    _assert_key_error(_intelligence_result(arguments, 5))
    assert len(sent) == 1


@pytest.mark.parametrize("command", ["ask", "extract"])
def test_intelligence_cli_needs_provider_key_before_no_evidence_abstention(
    intelligence_cli, monkeypatch, command
):
    _, _, partial_id, sent = intelligence_cli
    arguments = _intelligence_arguments(command, partial_id)
    _assert_key_error(_intelligence_result(arguments, 5))
    assert sent == []

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    abstention = _intelligence_result(arguments)
    assert abstention["status"] == "insufficient_evidence"
    assert abstention["cached"] is False
    assert abstention["claims"] == abstention["extractions"] == []
    assert _intelligence_result(arguments) == abstention
    assert sent == []


def test_intelligence_cli_shares_json_allowlist_and_preserves_evidence_values(
    intelligence_cli, monkeypatch
):
    memory, meeting_id, _, sent = intelligence_cli
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    answer = _intelligence_result(_intelligence_arguments("ask", meeting_id))
    extracted = _intelligence_result(_intelligence_arguments("extract", meeting_id))
    expected_keys = {
        "mode",
        "model",
        "status",
        "message",
        "cached",
        "coverage",
        "claims",
        "extractions",
    }
    for result in (answer, extracted):
        assert set(result) == expected_keys
        assert result["mode"] == "provider"
        assert result["model"] == "gpt-6-luna"
        assert result["status"] == "ok"
        assert result["message"] is None
        assert result["cached"] is False
        assert result["coverage"].keys() == {"segments", "meetings", "truncated", "degraded"}
        assert result["coverage"]["meetings"] == 1

    (claim,) = answer["claims"]
    (item,) = extracted["extractions"]
    assert answer["extractions"] == extracted["claims"] == []
    assert set(claim) == {"kind", "text", "uncertainty", "citations"}
    assert claim["kind"] == "synthesis" and claim["uncertainty"] is False
    assert set(item) == {"kind", "text", "owner_text", "due_text", "citations"}
    assert item["kind"] == "task" and item["owner_text"] is item["due_text"] is None

    (measured,) = claim["citations"]
    (untimed,) = item["citations"]
    detail = memory.show(meeting_id)["meeting"]
    for citation in (measured, untimed):
        assert set(citation) == {
            "meeting_id",
            "revision_id",
            "segment_id",
            "quote",
            "start_char",
            "end_char",
            "title",
            "started_at",
            "start_ms",
            "end_ms",
            "timing_source",
            "status",
        }
        assert citation["meeting_id"] == detail["id"]
        assert citation["revision_id"] == detail["active_revision_id"]
        assert citation["title"] == detail["title"]
        assert citation["started_at"] == detail["started_at"]
        assert citation["status"] == "current"
    assert measured["segment_id"] == sent[0]["evidence"][0]["segment_id"]
    assert (measured["quote"], measured["start_char"], measured["end_char"]) == (
        "Confirmar el montaje.",
        9,
        30,
    )
    assert (measured["start_ms"], measured["end_ms"], measured["timing_source"]) == (
        0,
        1000,
        "provider",
    )
    assert untimed["segment_id"] != measured["segment_id"]
    assert untimed["quote"] is untimed["start_char"] is untimed["end_char"] is None
    assert untimed["start_ms"] is untimed["end_ms"] is None
    assert untimed["timing_source"] == "absent"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["ask", "montaje", "--all"], id="ask"),
        pytest.param(
            ["extract", "11111111-1111-4111-8111-111111111111"],
            id="extract",
        ),
    ],
)
def test_intelligence_cli_redacts_catalog_io_error_paths(tmp_path, monkeypatch, arguments):
    root = tmp_path / "disposable-catalog"
    sensitive_path = root / "SYNTHETIC_PRIVATE_PATH_CANARY.sqlite3"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))

    def unavailable_catalog(data_dir):
        assert data_dir == root
        raise OSError(5, "Synthetic filesystem error", str(sensitive_path))

    monkeypatch.setattr(cli_module, "MemoryService", unavailable_catalog)
    outcome = runner.invoke(cli_module.app, [*arguments, "--mode", "local", "--json"])
    assert outcome.exit_code == 4, outcome.output + repr(outcome.exception)
    assert json.loads(outcome.stdout)["error_category"] == "io"
    assert "SYNTHETIC_PRIVATE_PATH_CANARY" not in outcome.output


@pytest.mark.parametrize(
    ("command", "answer_text"),
    [("ask", "Síntesis sobre el montaje."), ("extract", "Revisar los planos.")],
)
def test_intelligence_cli_plain_output_uses_stdout_without_logging_content(
    intelligence_cli, monkeypatch, command, answer_text
):
    from loguru import logger

    memory, meeting_id, _, sent = intelligence_cli
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    title = memory.show(meeting_id)["meeting"]["title"]
    logged = []
    sink = logger.add(logged.append, format="{message}", level="TRACE")
    try:
        result = runner.invoke(
            cli_module.app,
            [
                *_intelligence_arguments(command, meeting_id, question="¿montaje?"),
                "--mode",
                "provider",
            ],
        )
    finally:
        logger.remove(sink)
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert len(sent) == 1
    assert answer_text in result.stdout
    assert title in result.stdout
    log_text = "".join(logged)
    for protected in (answer_text, title, meeting_id, _INTELLIGENCE_QUOTE, "¿montaje?"):
        assert protected not in log_text


def test_intelligence_cli_rejects_result_if_uncited_source_is_deleted_before_presentation(
    intelligence_cli, tmp_path, monkeypatch
):
    from here.intelligence.store import ProductIntelligence
    from here.memory.service import MemoryService
    from memory_fixtures import make_session

    memory, meeting_id, _, sent = intelligence_cli
    owner = MemoryService(memory.data_dir, sessions_root=tmp_path)
    uncited_id = "33333333-3333-4333-8333-333333333333"
    uncited_text = "El montaje depende del contexto de respaldo."
    uncited = make_session(
        tmp_path / "context",
        meeting_id=uncited_id,
        transcript_text=uncited_text,
        segments=[{"text": uncited_text, "start": 0.0, "end": 1.0}],
    )
    assert memory.ingest_session(uncited.directory).status == "inserted"
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    original_ask = ProductIntelligence.ask
    observed = []

    def ask_then_delete(product, request, cancellation, *, progress=None):
        result = original_ask(product, request, cancellation, progress=progress)
        assert result.answer_id and result.answer.status == "ok"
        assert set(result.source_meeting_ids) == {meeting_id, uncited_id}
        (claim,) = result.answer.claims
        (citation,) = claim.citations
        assert citation.meeting_id == meeting_id
        outcome = owner.delete_meeting(uncited_id)
        assert outcome.status in ("completed", "pending"), outcome
        assert owner.show(uncited_id) is None
        assert owner.resolve_citation(citation).meeting_id == meeting_id
        observed.append(claim.text)
        return result

    monkeypatch.setattr(ProductIntelligence, "ask", ask_then_delete)
    result = runner.invoke(
        cli_module.app,
        ["ask", "montaje", "--all", "--mode", "provider", "--json"],
    )
    assert len(sent) == 1, result.output + repr(result.exception)
    assert len(observed) == 1, result.output + repr(result.exception)
    (claim_text,) = observed
    assert claim_text not in result.output
    assert _INTELLIGENCE_QUOTE not in result.output
