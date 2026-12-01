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
        log_members = "\n".join(
            archive.read(name).decode("utf-8") for name in members if name != "diagnostics.json"
        )
        metadata = json.loads(archive.read("diagnostics.json"))

    assert metadata == {
        "data_dir": str(root),
        "device_names": [DIAGNOSTICS_DEVICE_NAME],
        "versions": {
            "here": version("here"),
            "python": platform.python_version(),
            "platform": platform.system(),
        },
    }
    metadata_text = json.dumps(metadata, ensure_ascii=False)
    for excluded in (*REDACTION_CANARIES.values(), raw_message, historical_message, unrelated):
        assert excluded not in log_members
        assert json.dumps(excluded)[1:-1] not in log_members
        if excluded != DIAGNOSTICS_DEVICE_NAME:
            assert excluded not in metadata_text
    assert "accent" not in metadata_text
    assert "#19aa81" not in metadata_text
