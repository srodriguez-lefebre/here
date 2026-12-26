"""One product Loguru sink that writes only allowlisted event metadata."""

from __future__ import annotations

import json
import re
from contextlib import closing, suppress
from datetime import timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from here.config import paths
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
    "halo",
    "shutdown",
}
_HALO_EVENTS = frozenset(
    "memory_consolidated pipeline_timing "
    "semantic_evaluated semantic_silent semantic_routed cache_hit budget_notice "
    "session_start assistance_changed first_partial first_confirmed no_match "
    "card_suppressed card_fallback card_shown card_queued "
    "worker_error muted lookup_started lookup_completed lookup_failed "
    "realtime_turn_failed realtime_reconnecting "
    "realtime_connecting realtime_ready realtime_failed realtime_fallback".split()
)
_HALO_FIELDS = {
    "category": frozenset(
        "calculation dates conversion tasks decisions questions suggestions prices "
        "weather places concepts exchange search".split()
    ),
    "mode": frozenset("web ai audio_only local deferred live realtime".split()),
    "reason": frozenset(
        "helpful not_helpful rhetorical chatter already_answered private_info needs_web "
        "routed_web routed_local direct_answer cache_hit permission_denied request_limit "
        "missing_city invalid_query sensitive_query "
        "missing_credential cancelled timeout connection_error api_error incomplete_response "
        "invalid_response unsupported_content multiple_messages answer_too_long "
        "insufficient_answer search_incomplete sources_rejected sources_only "
        "citation_missing citation_type citation_url citation_bounds weather_feed_only "
        "citation_rejected multiple_citations answer_rejected not_live disabled active "
        "category_disabled skipped duplicate card_limit cooldown busy worker_error "
        "no_result detector context audio_incomplete queue_overflow".split()
    ),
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
    "input_tokens",
    "output_tokens",
    "meeting_count",
    "segment_count",
    "claim_count",
    "citation_count",
    "bytes_count",
}
_DURATIONS = {"duration_seconds", "elapsed_seconds"}
_PIPELINE_DURATIONS = frozenset(
    "stt_ms wait_ms local_ms semantic_ms web_ms compact_ms ui_ms total_ms elapsed_seconds".split()
)
_PIPELINE_CODES = {
    "category": _HALO_FIELDS["category"],
    "mode": frozenset(("local", "ai", "web")),
    "reason": _HALO_FIELDS["reason"],
}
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
    for key, allowed in (("stage", _STAGES), ("level", LOG_LEVELS)):
        value = source.get(key)
        if type(value) is str and value in allowed:
            result[key] = value
    timestamp = source.get("time_utc")
    if type(timestamp) is str and _UTC.fullmatch(timestamp):
        result["time_utc"] = timestamp
    event = source.get("event")
    pipeline = False
    if result.get("stage") == "halo" and type(event) is str and event in _HALO_EVENTS:
        result["event"] = event
        pipeline = event == "pipeline_timing"
        codes = _PIPELINE_CODES if pipeline else _HALO_FIELDS
        for field, options in codes.items():
            value = source.get(field)
            if type(value) is str and value in options:
                result[field] = value
        status = source.get("http_status")
        if not pipeline and type(status) is int and 100 <= status <= 599:
            result["http_status"] = status
    for key in _PIPELINE_DURATIONS if pipeline else _DURATIONS:
        value = source.get(key)
        if (type(value) is int or type(value) is float) and 0 <= value <= 10**8:
            result[key] = value
    if pipeline:
        return result
    error = source.get("error_type")
    if type(error) is str and error in _ERRORS:
        result["error_type"] = error
    operation = source.get("operation_id")
    if type(operation) is str and _UUID.fullmatch(operation):
        result["operation_id"] = operation
    for key in _COUNTS:
        value = source.get(key)
        if type(value) is int and 0 <= value <= 10**12:
            result[key] = value
    return result


def halo_log(
    event: str,
    *,
    reason: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    elapsed_seconds: float | None = None,
    http_status: int | None = None,
    operation_id: str | None = None,
    category: str | None = None,
    mode: str | None = None,
    **timings: float | None,
) -> None:
    """Log only controlled event codes, even when the product sink isn't installed yet."""
    if event == "pipeline_timing" and not paths.is_development():
        return
    fields = _event_fields(
        {
            **{key: value for key, value in timings.items() if key in _PIPELINE_DURATIONS},
            "stage": "halo",
            "event": event,
            "reason": reason,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "category": category,
            "elapsed_seconds": elapsed_seconds,
            "operation_id": operation_id,
            "http_status": http_status,
            "mode": mode,
        }
    )
    if "event" not in fields:
        return
    warning = event in {"worker_error", "card_fallback", "lookup_failed", "realtime_failed"}
    logger.bind(**fields).log("WARNING" if warning else "INFO", "Halo")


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
        pipeline = fields.get("event") == "pipeline_timing"
        if pipeline and not paths.is_development():
            return
        level = record["level"].name
        fields["level"] = level if level in LOG_LEVELS else "INFO"
        fields["time_utc"] = record["time"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        exception = record["exception"]
        if not pipeline and exception is not None and exception.type is not None:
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


def _validated_line(line: bytes) -> dict[str, str | float | int] | None:
    if not line.endswith(b"\n") or len(line) > _MAX_LINE:
        return None
    try:
        source = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if type(source) is dict:
        fields = _event_fields(source)
        if "level" in fields and "time_utc" in fields and _encode(fields) == line:
            return fields
    return None


def recent_halo_events(data_dir: Path) -> list[dict[str, str | float | int]]:
    """Read only a bounded tail. Ignore truncated, foreign and unvalidated records."""
    result = []
    for name in _LOG_NAMES:
        try:
            path = session_artifact_path(data_dir / "logs", name)
            with path.open("rb") as stream:
                offset = max(0, stream.seek(0, 2) - 65536)
                stream.seek(offset)
                lines = stream.read(65536).splitlines(keepends=True)
        except _LOG_IO_ERRORS:
            continue
        for line in reversed(lines[1:] if offset else lines):
            fields = _validated_line(line)
            if fields and "event" in fields:
                result.append(fields)
                if len(result) == 80:
                    return result
    return result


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
            if _validated_line(line):
                lines.append(line)
        if lines:
            members[f"logs/{name}"] = b"".join(lines)
    return members
