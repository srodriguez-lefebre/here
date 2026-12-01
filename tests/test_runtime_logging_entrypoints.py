"""Normal entrypoints attach the selected data root's log before delegating."""

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from loguru import logger

OPERATION_ID = "a6032990-452a-460b-af95-ca77a1294d5b"


@pytest.mark.parametrize(
    ("entry_name", "callback_name", "exit_code"),
    (
        ("cli_main", "app", None),
        ("gui_main", "main", 23),
        ("record_main", "record_app", None),
    ),
)
def test_normal_entrypoint_routes_work_logs_to_explicit_data_root(
    tmp_path: Path, monkeypatch, capsys, entry_name: str, callback_name: str, exit_code: int | None
):
    from here import cli, distribution, entrypoints
    from here.ui import gui

    data_dir = tmp_path / "active library"
    local_app_data = tmp_path / "local app data"
    monkeypatch.setenv("HERE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
    monkeypatch.setenv("XDG_DATA_HOME", str(local_app_data))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "preferences.ini"))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(sys, "argv", ["here"])
    monkeypatch.setattr(distribution, "ApplicationMutex", nullcontext)
    monkeypatch.setattr(logger, "_core", type(logger._core)())

    output = f"{entry_name} callback completed"
    fallback_log = local_app_data / "here" / "logs" / "here.log"

    def perform_work() -> int | None:
        logger.bind(operation_id=OPERATION_ID, stage="capture").info("synthetic work")
        print(output)
        return exit_code

    monkeypatch.setattr(gui if entry_name == "gui_main" else cli, callback_name, perform_work)
    try:
        assert getattr(entrypoints, entry_name)() == exit_code
        logger.complete()
    finally:
        logger.remove()

    assert capsys.readouterr().out == f"{output}\n"
    log = data_dir / "logs" / "here.log"
    assert log.is_file(), "normal work had no log at the selected data root"
    assert OPERATION_ID in log.read_text(encoding="utf-8"), "log was unavailable during normal work"
    assert not fallback_log.exists()
