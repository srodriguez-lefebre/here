"""RED coverage for opt-in diagnostic export with temporary synthetic data."""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from fixtures.m5_settings_cases import DIAGNOSTICS_DEVICE_NAME, REDACTION_CANARIES


def test_diagnostic_preview_matches_explicit_zip_and_excludes_private_data(
    tmp_path: Path, monkeypatch
):
    from here.application.diagnostics_export import DiagnosticsExport
    from here.logging_setup import redact

    root = tmp_path / "Biblioteca sintética"
    logs = root / "logs"
    logs.mkdir(parents=True)
    safe_log_marker = "diagnostic-operation-finished"
    safe_error = redact(RuntimeError(REDACTION_CANARIES["question"]))
    (logs / "here.log").write_text(f"{safe_log_marker}\n{safe_error}\n", encoding="utf-8")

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
        assert safe_log_marker in log_text
        metadata = "\n".join(
            archive.read(name).decode("utf-8") for name in members if Path(name).name != "here.log"
        )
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
