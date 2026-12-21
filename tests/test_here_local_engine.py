from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest
from here.transcription import local_engine
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment

_FAKE_CLI = """
import argparse, json, os, sys, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--language", choices=["auto"], required=True)
parser.add_argument("--file", choices=["-"], required=True)
parser.add_argument("--no-prints", action="store_true")
parser.add_argument("--output-json", action="store_true", required=True)
parser.add_argument("--output-file", required=True)
args = parser.parse_args()
assert sys.stdin.buffer.read().startswith(b"RIFF")
assert not {"OPENAI_API_KEY", "HERE_WHISPER_MODEL", "PRIVATE_VALUE"} & os.environ.keys()
target = Path(args.output_file + ".json")
assert target.absolute().parent == Path.cwd()
action = args.model.read_text(encoding="utf-8")
print("private-output", flush=True)
print("private-error", file=sys.stderr, flush=True)
if action == "sleep":
    time.sleep(8)
elif action == "fail":
    sys.exit(1)
elif action == "success":
    target.write_text(json.dumps({"transcription": [
        {"text": "  Hola.", "offsets": {"from": 0, "to": 320}},
        {"text": " ¿Qué tal?", "offsets": {"from": 370, "to": 940}},
        {"text": " Fin."},
    ]}, ensure_ascii=False), encoding="utf-8")
elif action != "missing":
    target.write_text(action, encoding="utf-8")
"""


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "private recording.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000))
    model = tmp_path / "local & model.bin"
    model.write_text("success", encoding="utf-8")
    cli = tmp_path / "whisper & cli.exe"
    cli.touch(mode=0o700)
    script = tmp_path / "synthetic.py"
    script.write_text(_FAKE_CLI, encoding="utf-8")
    monkeypatch.setenv("HERE_WHISPER_CLI", str(cli))
    monkeypatch.setenv("HERE_WHISPER_MODEL", str(model))
    monkeypatch.setenv("PRIVATE_VALUE", "private-canary")
    cancel = threading.Event()
    launches = []
    popen = subprocess.Popen

    def run_fake(args, **kwargs):
        assert args[0] == str(cli) and str(audio) not in args
        assert not kwargs.get("shell")
        if os.name == "nt":
            assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
        # Run a real child, including the actual stdin, environment and cancellation.
        python = getattr(sys, "_base_executable", sys.executable)
        process = popen([python, "-I", str(script), *args[1:]], **kwargs)
        launches.append((process, Path(kwargs["cwd"])))
        return process

    monkeypatch.setattr(subprocess, "Popen", run_fake)
    yield audio, model, cancel, launches
    for process, directory in launches:
        assert process.poll() is not None
        assert not directory.exists()
    assert audio.read_bytes().startswith(b"RIFF")


def test_local_engine_uses_private_stdin_and_converts_milliseconds(engine, capfd):
    audio, _, _, launches = engine
    result = local_engine.transcribe_local(audio)
    assert len(launches) == 1
    assert isinstance(result, TranscriptionResult)
    assert result.raw_text == result.final_text == "Hola.\n¿Qué tal?\nFin."
    assert result.segments == [
        TranscriptSegment("Hola.", 0, 0.32),
        TranscriptSegment("¿Qué tal?", 0.37, 0.94),
        TranscriptSegment("Fin."),
    ]
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("key", ["HERE_WHISPER_CLI", "HERE_WHISPER_MODEL"])
@pytest.mark.parametrize("value", [None, "relative.exe", "absent", "directory"])
def test_local_engine_requires_explicit_local_files(engine, monkeypatch, key, value):
    audio, model, _, launches = engine
    if value is None:
        monkeypatch.delenv(key)
    elif value == "absent":
        monkeypatch.setenv(key, str(model.parent / "private-absent.exe"))
    elif value == "directory":
        monkeypatch.setenv(key, str(model.parent))
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match=key) as error:
        local_engine.transcribe_local(audio)
    assert "private" not in str(error.value)
    assert not launches


@pytest.mark.parametrize(
    "payload", ["fail", "missing", "private-text", '{"transcription":[]}', '{"transcription":[{}]}']
)
def test_local_engine_rejects_failed_or_invalid_output_privately(engine, payload, capfd):
    audio, model, _, launches = engine
    model.write_text(payload, encoding="utf-8")
    with pytest.raises(RuntimeError) as error:
        local_engine.transcribe_local(audio)
    assert "private" not in str(error.value)
    assert len(launches) == 1
    assert capfd.readouterr() == ("", "")


def test_windows_busy_scratch_cleanup_preserves_original_timeout(engine, monkeypatch):
    audio, model, _, launches = engine
    model.write_text("sleep", encoding="utf-8")
    monkeypatch.setattr(local_engine, "_TIMEOUT_SECONDS", 0.1)
    attempts = []

    class LockedOnce(local_engine.TemporaryDirectory):
        def cleanup(self):
            attempts.append(self)
            if len(attempts) == 1:
                error = PermissionError("Synthetic sharing violation")
                error.winerror = 32
                raise error
            super().cleanup()

    monkeypatch.setattr(local_engine, "TemporaryDirectory", LockedOnce)
    try:
        with pytest.raises(TimeoutError):
            local_engine.transcribe_local(audio)
        assert 2 <= len(attempts) <= 5
        assert len(launches) == 1 and not launches[0][1].exists()
    finally:
        if attempts and Path(attempts[0].name).exists():
            attempts[0].cleanup()


def test_local_engine_bounds_output_before_parsing(engine, monkeypatch):
    audio, _, _, _ = engine
    monkeypatch.setattr(local_engine, "_MAX_RESULT_BYTES", 32)
    with pytest.raises(RuntimeError, match="size limit"):
        local_engine.transcribe_local(audio)


@pytest.mark.skipif(os.name != "nt", reason="Windows script dispatch")
def test_local_engine_refuses_windows_shell_scripts(engine, monkeypatch):
    audio, model, _, launches = engine
    script = model.with_suffix(".cmd")
    script.touch()
    monkeypatch.setenv("HERE_WHISPER_CLI", str(script))
    with pytest.raises(RuntimeError, match="HERE_WHISPER_CLI"):
        local_engine.transcribe_local(audio)
    assert not launches


def test_local_engine_does_not_start_when_cancelled(engine):
    audio, _, cancel, launches = engine
    cancel.set()
    with pytest.raises(InterruptedError):
        local_engine.transcribe_local(audio, cancel_event=cancel)
    assert not launches


@pytest.mark.parametrize("cancelled", [True, False])
def test_local_engine_reaps_child_on_cancellation_or_timeout(engine, monkeypatch, cancelled):
    audio, model, cancel, launches = engine
    model.write_text("sleep", encoding="utf-8")
    if cancelled:
        popen = subprocess.Popen

        def cancel_on_launch(*args, **kwargs):
            process = popen(*args, **kwargs)
            cancel.set()
            return process

        monkeypatch.setattr(subprocess, "Popen", cancel_on_launch)
    else:
        monkeypatch.setattr(local_engine, "_TIMEOUT_SECONDS", 0.1)
    started = time.monotonic()
    with pytest.raises(InterruptedError if cancelled else TimeoutError):
        local_engine.transcribe_local(audio, cancel_event=cancel)
    assert len(launches) == 1
    assert launches[0][0].poll() is not None
    assert time.monotonic() - started < 5
