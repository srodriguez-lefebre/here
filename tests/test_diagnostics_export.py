"""RED coverage for opt-in diagnostic export with temporary synthetic data."""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from fixtures.m5_settings_cases import (
    DIAGNOSTICS_DEVICE_NAME,
    REDACTION_CANARIES,
    SAFE_AGGREGATE_METRICS,
)
from loguru import logger


def test_diagnostic_preview_matches_explicit_zip_and_excludes_private_data(
    tmp_path: Path, monkeypatch
):
    from here.application.diagnostics_export import DiagnosticsExport
    from here.logging_setup import configure_logging

    root = tmp_path / "Biblioteca sintética"
    logs = root / "logs"
    logs.mkdir(parents=True)

    dotenv = root / ".env"
    dotenv.write_text(f"OPENAI_API_KEY={REDACTION_CANARIES['credential']}\n", encoding="utf-8")
    monkeypatch.setenv("HERE_ENV_FILE", str(dotenv))
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    local_data = tmp_path / "localappdata"
    prefs = local_data / "here" / "settings.json"
    prefs.parent.mkdir(parents=True)
    prefs.write_text(
        json.dumps({"schema_version": 1, "data_dir": str(root), "accent": "#19aa81"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCALAPPDATA", str(local_data))

    sessions = root / "sessions"
    sessions.mkdir()
    (sessions / "transcript.txt").write_text(REDACTION_CANARIES["transcript"], encoding="utf-8")
    unrelated = "synthetic-unrelated-log-directory-file"
    (logs / "notes.txt").write_text(unrelated, encoding="utf-8")

    operation_id = "a6032990-452a-460b-af95-ca77a1294d5b"
    raw_message = "synthetic private free-form message from diagnostics"
    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        configure_logging(root)
        logger.bind(
            stage="diagnostics_export", operation_id=operation_id, **SAFE_AGGREGATE_METRICS
        ).info(raw_message)
        logger.complete()
    finally:
        logger.remove()

    historical_message = "synthetic private message from a pre-redaction log"
    (logs / "here.2026-11-29_10-00-00_000000.log").write_text(historical_message, encoding="utf-8")

    destination = tmp_path / "diagnostics.zip"
    export = DiagnosticsExport(root, device_names=(DIAGNOSTICS_DEVICE_NAME,))
    preview = export.describe()
    assert isinstance(preview, list) and preview
    assert not tuple(tmp_path.rglob("*.zip"))

    assert export.write(destination) == destination
    with ZipFile(destination) as archive:
        members = archive.namelist()
        assert sorted(members) == sorted(preview)
        assert len(members) == len(set(members))
        names = tuple(Path(name).name for name in members)
        assert {"here.log"}.issubset(names)
        assert {".env", "notes.txt", "transcript.txt"}.isdisjoint(names)
        log_text = archive.read(members[names.index("here.log")]).decode("utf-8")
        assert operation_id in log_text
        assert "diagnostics_export" in log_text
        all_text = "\n".join(archive.read(name).decode("utf-8") for name in members)
        metadata = "\n".join(
            archive.read(name).decode("utf-8") for name in members if Path(name).name != "here.log"
        )
    assert raw_message not in all_text
    assert historical_message not in all_text
    for canary in REDACTION_CANARIES.values():
        assert canary not in log_text
    # Accept ordinary UTF-8 text or JSON escaping without fixing member filenames.
    for expected in (
        str(root),
        version("here"),
        platform.python_version(),
        DIAGNOSTICS_DEVICE_NAME,
    ):
        assert expected in metadata or json.dumps(expected)[1:-1] in metadata
    for excluded in (*REDACTION_CANARIES.values(), unrelated, "accent", "#19aa81"):
        if excluded != DIAGNOSTICS_DEVICE_NAME:
            assert excluded not in metadata
            assert json.dumps(excluded)[1:-1] not in metadata
