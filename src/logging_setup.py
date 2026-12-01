"""One product Loguru sink that writes only allowlisted event metadata."""

from __future__ import annotations

import json
import re
from contextlib import closing, suppress
from datetime import timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from here.config.preferences import LOG_LEVELS
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import UnsafeSessionPath, session_artifact_path, validate_session_directory
from loguru import logger

if TYPE_CHECKING:
    from loguru import Message

MAX_LOG_BYTES = 10 * 1024 * 1024
_LOG_NAMES = ("here.log", "here.1.log", "here.2.log")
_LOCK = Lock()
_LOG_IO_ERRORS = (OSError, UnsafeSessionPath, LeaseBusy)
_STAGES = {
    "startup",
    "settings",
    "migration",
    "capture",
    "processing",
    "recovery",
    "transcription",
    "search",
    "ask",
    "extract",
    "provider",
    "playback",
    "delete",
    "import",
    "export",
    "diagnostics_export",
    "shutdown",
}
_ERRORS = {
    "Exception",
    "RuntimeError",
    "ValueError",
    "TypeError",
    "OSError",
    "FileNotFoundError",
    "PermissionError",
    "TimeoutError",
    "ConnectionError",
    "UnicodeError",
    "KeyError",
    "AssertionError",
    "ProviderConfigurationError",
    "ProviderUnavailable",
    "VerificationFailed",
    "InvalidApplicationCommand",
    "ProcessingCancelled",
    "SessionProcessingFailed",
    "TranscriptionFailure",
    "TranscriptionPipelineError",
    "CaptureFailed",
    "LibraryError",
    "UnsupportedSchema",
    "IntegrityFailure",
    "Busy",
    "Conflict",
    "NotFound",
    "InvalidInput",
    "LeaseBusy",
    "UnsafeSessionPath",
}
_COUNTS = {
    "meeting_count",
    "segment_count",
    "claim_count",
    "citation_count",
    "bytes_count",
}
_DURATIONS = {"duration_seconds", "elapsed_seconds"}
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_MAX_LINE = 4096


def _error_name(kind: type[BaseException]) -> str:
    name = kind.__name__
    return name if name in _ERRORS else "Exception"


def redact(exc: BaseException) -> str:
    """Return a controlled class name without reading exception contents."""
    return _error_name(type(exc))


def _event_fields(source: dict[str, object]) -> dict[str, str | int | float]:
    result: dict[str, str | int | float] = {}
    for key, allowed in (("stage", _STAGES), ("level", LOG_LEVELS), ("error_type", _ERRORS)):
        value = source.get(key)
        if type(value) is str and value in allowed:
            result[key] = value
    for key, pattern in (("operation_id", _UUID), ("time_utc", _UTC)):
        value = source.get(key)
        if type(value) is str and pattern.fullmatch(value):
            result[key] = value
    for key in _COUNTS:
        value = source.get(key)
        if type(value) is int and 0 <= value <= 10**12:
            result[key] = value
    for key in _DURATIONS:
        value = source.get(key)
        if (type(value) is int or type(value) is float) and 0 <= value <= 10**8:
            result[key] = value
    return result


def _encode(fields: dict) -> bytes:
    return (json.dumps(fields, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _lease_path(data_dir: Path) -> Path:
    return data_dir / ".locks" / "product-log.lock"


class _ProductSink:
    def __init__(self, data_dir: Path) -> None:
        self.directory = data_dir / "logs"
        self.lease = _lease_path(data_dir)
        self.needs_prune = True

    def __call__(self, message: Message) -> None:
        record = message.record
        fields = _event_fields(record["extra"])
        level = record["level"].name
        fields["level"] = level if level in LOG_LEVELS else "INFO"
        fields["time_utc"] = record["time"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        exception = record["exception"]
        if exception is not None and exception.type is not None:
            fields["error_type"] = _error_name(exception.type)
        line = _encode(fields)
        if len(line) > MAX_LOG_BYTES:
            return

        # Loguru's internal sink error reporter can print the original record.
        # Drop an event when its destination is unavailable or unsafe.
        with suppress(*_LOG_IO_ERRORS), closing(FileLease(self.lease, timeout=0, create=False)):
            if self.needs_prune:
                self.prune()
            self._append(line)

    def prune(self) -> None:
        managed = [session_artifact_path(self.directory, name) for name in _LOG_NAMES]
        for path in managed:
            if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
                path.unlink()
        self.needs_prune = False

    def _append(self, line: bytes) -> None:
        active = session_artifact_path(self.directory, _LOG_NAMES[0])
        if active.exists() and active.stat().st_size + len(line) > MAX_LOG_BYTES:
            recent, oldest = (
                session_artifact_path(self.directory, name) for name in _LOG_NAMES[1:]
            )
            if recent.exists():
                recent.replace(oldest)
            active.replace(recent)
        with active.open("ab") as output:
            output.write(line)


def configure_logging(data_dir: Path, level: str = "INFO") -> None:
    """Replace the previous Loguru boundary and synchronously drain its handlers."""
    if level not in LOG_LEVELS:
        raise ValueError("Unsupported log level")
    data_dir = Path(data_dir).absolute()
    sink = _ProductSink(data_dir)
    with _LOCK:
        logger.remove()
        try:
            validate_session_directory(sink.directory)
            sink.directory.mkdir(parents=True, exist_ok=True)
            validate_session_directory(sink.lease.parent)
            sink.lease.parent.mkdir(parents=True, exist_ok=True)
            try:
                with closing(FileLease(sink.lease, timeout=0)):
                    sink.prune()
            except LeaseBusy:
                # Validate the destination now; the first acquired write will prune.
                for name in _LOG_NAMES:
                    session_artifact_path(sink.directory, name)
        except (OSError, UnsafeSessionPath):
            return

        # A callable formatter avoids automatic rendering of exception details.
        logger.add(
            sink,
            level=level,
            format=lambda _: "",
            backtrace=False,
            diagnose=False,
            catch=False,
        )


def _read_log_members(data_dir: Path) -> dict[str, bytes]:
    # An absent lease prevents a coordinated snapshot.
    # Opening it without create also keeps a preview free of filesystem writes.
    snapshot = {}
    with closing(FileLease(_lease_path(data_dir), timeout=0, create=False)):
        for name in _LOG_NAMES:
            try:
                path = session_artifact_path(data_dir / "logs", name)
                with path.open("rb") as log:
                    snapshot[name] = log.read(MAX_LOG_BYTES + 1)
            except (OSError, UnsafeSessionPath):
                continue
    return snapshot


def sanitized_log_members(data_dir: Path) -> dict[str, bytes]:
    """Snapshot only complete, validated records from the product log names."""
    try:
        snapshot = _read_log_members(data_dir)
    except _LOG_IO_ERRORS:
        return {}
    members = {}
    for name, data in snapshot.items():
        if len(data) > MAX_LOG_BYTES:
            continue
        lines = []
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n") or len(line) > _MAX_LINE:
                continue
            try:
                source = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if type(source) is dict:
                fields = _event_fields(source)
                if "level" in fields and "time_utc" in fields and _encode(fields) == line:
                    lines.append(line)
        if lines:
            members[f"logs/{name}"] = b"".join(lines)
    return members
