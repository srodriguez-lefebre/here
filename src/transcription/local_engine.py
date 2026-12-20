"""Offline transcription with a trusted, user-installed whisper.cpp CLI and model."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from here.output.paths import session_artifact_path
from here.recording.process_owner import WindowsProcessOwner
from here.transcription.client import TranscriptionResult, format_transcript_segments
from here.transcription.segments import TranscriptSegment

_TIMEOUT_SECONDS = 2 * 60 * 60
_MAX_RESULT_BYTES = 16 * 1024 * 1024


def _configured_file(key: str, *, executable: bool = False) -> Path:
    path = Path(os.environ.get(key, ""))
    # Avoid even probing network shares and never dispatch a Windows shell script.
    if (
        path.is_absolute()
        and not path.anchor.startswith(("\\\\", "//"))
        and (not executable or os.name != "nt" or path.suffix.lower() == ".exe")
        and path.is_file()
        and os.access(path, os.X_OK if executable else os.R_OK)
    ):
        return path
    raise RuntimeError(f"Set {key} to an absolute path to a valid local file.")


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Local transcription cancelled")


def _wait_for_cli(process: subprocess.Popen[bytes], cancel_event: threading.Event | None) -> None:
    owner = None
    try:
        if os.name == "nt":
            owner = WindowsProcessOwner(process)
        deadline = time.monotonic() + _TIMEOUT_SECONDS
        while True:
            _check_cancelled(cancel_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Local transcription timed out")
            try:
                code = process.wait(timeout=min(remaining, 0.1))
                break
            except subprocess.TimeoutExpired:
                continue
        _check_cancelled(cancel_event)
        if code:
            raise RuntimeError("whisper.cpp failed to transcribe the audio.")
    finally:
        if owner is not None:
            owner.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def _seconds(milliseconds: object) -> float | None:
    if type(milliseconds) is int and 0 <= milliseconds < 2**63:
        return milliseconds / 1000
    return None


def _read_result(directory: Path) -> TranscriptionResult:
    path = session_artifact_path(directory, "result.json")
    if path.stat().st_size > _MAX_RESULT_BYTES:
        raise RuntimeError("whisper.cpp output exceeded the size limit.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("transcription") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError
    segments = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError
        text = row["text"].strip()
        if not text:
            continue
        offsets = row.get("offsets")
        if not isinstance(offsets, dict):
            offsets = {}
        segments.append(
            TranscriptSegment(text, _seconds(offsets.get("from")), _seconds(offsets.get("to")))
        )
    if not segments:
        raise RuntimeError("whisper.cpp returned no transcript text.")
    transcript = format_transcript_segments(segments)
    return TranscriptionResult(raw_text=transcript, final_text=transcript, segments=segments)


@contextmanager
def _scratch_directory() -> Iterator[str]:
    scratch = TemporaryDirectory(prefix="here-whisper-")
    try:
        yield scratch.name
    finally:
        # Windows can hold the child's working directory briefly after wait() returns.
        for delay in (0.01, 0.03, 0.07, 0.15):
            try:
                scratch.cleanup()
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {32, 33}:
                    raise
                time.sleep(delay)
        else:
            scratch.cleanup()


def transcribe_local(
    audio_file: Path, *, cancel_event: threading.Event | None = None
) -> TranscriptionResult:
    """Transcribe a WAV without a provider, downloads, cleanup or automatic fallback."""
    _check_cancelled(cancel_event)
    try:
        cli = _configured_file("HERE_WHISPER_CLI", executable=True)
        model = _configured_file("HERE_WHISPER_MODEL")
        if audio_file.anchor.startswith(("\\\\", "//")):
            raise ValueError
        audio = session_artifact_path(audio_file.parent, audio_file.name)
        with _scratch_directory() as directory, audio.open("rb") as source:
            # The recording path stays out of argv and the child inherits no provider keys.
            env = {"TEMP": directory, "TMP": directory, "TMPDIR": directory}
            if os.name == "nt":
                env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
            _check_cancelled(cancel_event)
            process = subprocess.Popen(
                [
                    str(cli),
                    "--model",
                    str(model),
                    "--language",
                    "auto",
                    "--file",
                    "-",
                    "--output-json",
                    "--output-file",
                    "result",
                    "--no-prints",
                ],
                shell=False,
                env=env,
                cwd=directory,
                stdin=source,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            _wait_for_cli(process, cancel_event)
            result = _read_result(Path(directory))
            _check_cancelled(cancel_event)
            return result
    except (InterruptedError, TimeoutError):
        raise
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError):
        # Filesystem and decoder exceptions can contain private paths and transcript data.
        raise RuntimeError("Unable to run whisper.cpp or read its transcript.") from None
