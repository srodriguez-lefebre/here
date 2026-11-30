"""Exercise wheel, Windows bundle and installer distribution contracts."""

import json
import os
import subprocess
from pathlib import Path

import pytest


def test_smoke_environment_isolates_and_restores_preferences_anchor(tmp_path, monkeypatch):
    from here.config.paths import get_preferences_path
    from here.config.settings import get_settings
    from here.distribution import _isolated_environment

    canary = '{"schema_version":1,"intelligence_mode":"provider","intelligence_model":"canary"}'
    anchors = {
        "LOCALAPPDATA": tmp_path / "existing local app data",
        "XDG_DATA_HOME": tmp_path / "existing XDG data",
    }
    for name, anchor in anchors.items():
        monkeypatch.setenv(name, str(anchor))
        (anchor / "here").mkdir(parents=True)
        (anchor / "here" / "settings.json").write_text(canary, encoding="utf-8")

    for name in tuple(os.environ):
        if name.upper() in {"OPENAI_API_KEY", "INTELLIGENCE_MODE", "INTELLIGENCE_MODEL"}:
            monkeypatch.delenv(name)

    scratch = tmp_path / "smoke scratch"
    scratch.mkdir()
    with _isolated_environment(scratch):
        assert get_preferences_path().is_relative_to(scratch)
        settings = get_settings()
        assert settings.INTELLIGENCE_MODE == "local"
        assert settings.INTELLIGENCE_MODEL == "gpt-6-luna"
        assert settings.OPENAI_API_KEY is None

    for name, anchor in anchors.items():
        assert os.environ[name] == str(anchor)
        assert (anchor / "here" / "settings.json").read_text(encoding="utf-8") == canary


def test_native_search_smoke_queries_one_real_active_hit(tmp_path, monkeypatch):
    from here.distribution import _native_search_proof
    from here.memory.models import SearchPage
    from here.memory.search import SearchService

    search = SearchService.search
    pages = []

    def record_search(service, query):
        page = search(service, query)
        pages.append(page)
        return page

    monkeypatch.setattr(SearchService, "search", record_search)
    _native_search_proof(tmp_path / "owned catalog")

    (page,) = pages
    assert isinstance(page, SearchPage)
    assert not page.degraded
    assert len(page.items) == 1
    assert not page.items[0].partial


@pytest.mark.parametrize("entry", ["cli_main", "gui_main"])
def test_wheel_smoke_opens_isolated_desktop_and_reaps_helper(tmp_path, entry):
    interpreter = os.environ.get("HERE_WHEEL_PYTHON")
    if not interpreter:
        pytest.skip("Set HERE_WHEEL_PYTHON to the noneditable wheel acceptance environment")
    report = tmp_path / "report with spaces.json"
    environment = os.environ.copy()
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("PYTHONPATH", None)
    # A synthetic existing data root must remain untouched by smoke.
    real_root = tmp_path / "existing user data"
    real_root.mkdir()
    canary = real_root / "canary.txt"
    canary.write_text("preserve-existing-data", encoding="utf-8")
    environment["HERE_DATA_DIR"] = str(real_root)
    environment["HERE_ENV_FILE"] = str(real_root / "absent.env")
    command = [
        interpreter,
        "-I",
        "-B",
        "-c",
        f"from here.entrypoints import {entry}; raise SystemExit({entry}() or 0)",
        "--smoke-check",
        str(report),
    ]
    result = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["status"] == "ok"
    assert data["checks"]["desktop_visible"] is True
    assert data["checks"]["jobs_drained"] is True
    assert data["checks"]["helper_rejected_request"] is True
    assert data["checks"]["helper_timeout_reaped"] is True
    assert data["checks"]["provider_configured"] is False
    assert data["checks"]["hardware_opened"] is False
    assert data["checks"]["recording_started"] is False
    assert data["checks"]["editable_finder"] is False
    assert canary.read_text(encoding="utf-8") == "preserve-existing-data"
    assert sorted(path.name for path in real_root.iterdir()) == ["canary.txt"]


def test_windows_bundle_contains_qt_multimedia_runtime():
    bundle_path = os.environ.get("HERE_WINDOWS_BUNDLE")
    if not bundle_path:
        pytest.skip("Set HERE_WINDOWS_BUNDLE to the freshly built Windows onedir bundle")
    bundle = Path(bundle_path)
    inventory_path = bundle / "_internal/notices/bundle-inventory.json"
    assert inventory_path.is_file(), f"Missing audited Windows bundle inventory: {inventory_path}"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    shipped = {entry["path"] for entry in inventory["files"]}

    qt = "_internal/PySide6"
    required = {f"{qt}/QtMultimedia.pyd", f"{qt}/Qt6Multimedia.dll"}
    missing = sorted(
        path for path in required if path not in shipped or not (bundle / path).is_file()
    )
    assert not missing, f"Missing QtMultimedia runtime files: {missing}"
    backends = {
        f"{qt}/plugins/multimedia/windowsmediaplugin.dll",
        f"{qt}/plugins/multimedia/ffmpegmediaplugin.dll",
    }
    assert any((bundle / path).is_file() for path in backends & shipped), (
        "Missing a QtMultimedia playback backend in the audited Windows bundle"
    )


def test_installer_mutex_blocks_only_while_owned_process_is_alive():
    if os.name != "nt":
        pytest.skip("Windows installation lifetime mutex")
    import ctypes
    from ctypes import wintypes

    from here.distribution import ApplicationMutex

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    name = "Local\\here-test-" + os.urandom(12).hex()
    with ApplicationMutex(name):
        handle = kernel.OpenMutexW(0x00100000, False, name)
        assert handle
        kernel.CloseHandle(handle)
    assert not kernel.OpenMutexW(0x00100000, False, name)


def test_windows_acceptance_isolates_and_restores_inherited_transcription_path(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows acceptance script environment")
    root = Path(__file__).resolve().parents[1]
    trap = tmp_path / "outside transcript trap"
    trap.mkdir()
    canary = trap / "preserve.txt"
    canary.write_text("owned external data", encoding="utf-8")
    bundle = tmp_path / "fake bundle"
    bundle.mkdir()
    evidence = tmp_path / "evidence"
    harness = tmp_path / "spawn-boundary.ps1"
    harness.write_text(
        """param($SmokeScript, $Bundle, $Evidence, $Trap)
$ErrorActionPreference = 'Stop'
$env:TRANSCRIPTIONS_DIR = $Trap
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, [switch]$PassThru, $WindowStyle)
    if ($env:TRANSCRIPTIONS_DIR) { throw 'Inherited external transcripts reached child spawn' }
    # Deliberately stop at the real script's first process boundary: no app launched.
    throw 'expected-isolated-spawn-boundary'
}
try {
    & $SmokeScript -BundlePath $Bundle -EvidenceDirectory $Evidence
    throw 'Acceptance unexpectedly bypassed the spawn boundary'
} catch {
    if ($_.Exception.Message -ne 'expected-isolated-spawn-boundary') { throw }
}
if ($env:TRANSCRIPTIONS_DIR -ne $Trap) { throw 'Inherited transcripts were not restored' }
Write-Output 'isolated process environment and restored caller environment'
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(harness),
            str(root / "scripts/smoke_windows.ps1"),
            str(bundle),
            str(evidence),
            str(trap),
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"restored caller environment" in result.stdout
    assert canary.read_text(encoding="utf-8") == "owned external data"
    assert sorted(path.name for path in trap.iterdir()) == ["preserve.txt"]
