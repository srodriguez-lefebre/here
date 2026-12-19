"""Exercise wheel, Windows bundle and installer distribution contracts."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fixtures.m5_windows_version_cases import BUNDLED_BUILD_PROVENANCE_PATH, SYNTHETIC_VERSION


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


@pytest.mark.parametrize(
    "unavailable",
    [None, "qt_local_ipc", "qt_tray_constructed", "fts5_available", "multimedia_loadable"],
)
def test_distribution_smoke_requires_qt_runtime(tmp_path, unavailable):
    report = tmp_path / "qt runtime.json"
    source = Path(__file__).resolve().parents[1] / "src"
    # Use this checkout's source even if pytest shares a virtual environment.
    command = """
import importlib.metadata
import json
import sqlite3
import sys
from pathlib import Path
from types import ModuleType

package = ModuleType("here")
package.__path__ = [sys.argv[1]]
sys.modules["here"] = package
unavailable = sys.argv[3]
proof = {"fts5_vm": False, "media_player": False}
original_version = importlib.metadata.version
importlib.metadata.version = lambda name: sys.argv[4] if name == "here" else original_version(name)

real_connect = sqlite3.connect

def observe(sqlite_action, name, module, database, source):
    if sqlite_action == sqlite3.SQLITE_CREATE_VTABLE and module == "fts5" and database == "temp":
        proof["fts5_vm"] = True
        if unavailable == "fts5_available":
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK

def observed_connect(*args, **kwargs):
    database = args[0] if args else kwargs["database"]
    connection = real_connect(*args, **kwargs)
    if database == ":memory:":
        connection.set_authorizer(observe)
    return connection

sqlite3.connect = observed_connect

from PySide6 import QtMultimedia

class ObservedPlayer(QtMultimedia.QMediaPlayer):
    def __init__(self, *args, **kwargs):
        proof["media_player"] = True
        if unavailable == "multimedia_loadable":
            raise RuntimeError("synthetic multimedia constructor failure")
        super().__init__(*args, **kwargs)

QtMultimedia.QMediaPlayer = ObservedPlayer

if unavailable == "qt_local_ipc":
    from PySide6 import QtNetwork

    class UnavailableLocalServer(QtNetwork.QLocalServer):
        def listen(self, name):
            return False

    QtNetwork.QLocalServer = UnavailableLocalServer
elif unavailable == "qt_tray_constructed":
    from PySide6 import QtWidgets

    class UnavailableTrayIcon(QtWidgets.QSystemTrayIcon):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("synthetic tray constructor failure")

    QtWidgets.QSystemTrayIcon = UnavailableTrayIcon

from here.distribution import smoke_check

result = smoke_check(Path(sys.argv[2]))
Path(sys.argv[2]).with_suffix(".proof.json").write_text(json.dumps(proof), encoding="utf-8")
raise SystemExit(result)
"""
    environment = os.environ.copy()
    environment["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            command,
            str(source),
            str(report),
            unavailable or "",
            SYNTHETIC_VERSION,
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        timeout=30,
    )
    assert report.is_file(), result.stderr.decode(errors="replace")
    data = json.loads(report.read_text(encoding="utf-8"))
    checks = data["checks"]
    proof = json.loads(report.with_suffix(".proof.json").read_text(encoding="utf-8"))
    assert data["version"] == SYNTHETIC_VERSION
    if unavailable is None:
        assert result.returncode == 0, data
        assert data["status"] == "ok"
        assert {key: checks.get(key) for key in ("qt_local_ipc", "qt_tray_constructed")} == {
            "qt_local_ipc": True,
            "qt_tray_constructed": True,
        }
        assert checks["provider_configured"] is False
        assert checks["hardware_opened"] is False
        assert checks["recording_started"] is False
        assert checks.get("fts5_available") is True
        assert checks.get("multimedia_loadable") is True
        assert proof == {"fts5_vm": True, "media_player": True}
    else:
        assert result.returncode == 1, data
        assert data["status"] == "failed"
        assert checks.get(unavailable) is not True
        if unavailable == "fts5_available":
            assert proof["fts5_vm"] is True
        elif unavailable == "multimedia_loadable":
            assert proof["media_player"] is True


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
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert (
        data["version"]
        == tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    )
    assert data["status"] == "ok"
    assert data["checks"]["qt_local_ipc"] is True
    assert data["checks"]["qt_tray_constructed"] is True
    assert data["checks"]["desktop_visible"] is True
    assert data["checks"]["jobs_drained"] is True
    assert data["checks"]["helper_rejected_request"] is True
    assert data["checks"]["helper_timeout_reaped"] is True
    assert data["checks"]["provider_configured"] is False
    assert data["checks"]["hardware_opened"] is False
    assert data["checks"]["recording_started"] is False
    assert data["checks"]["editable_finder"] is False
    assert data["checks"]["fts5_available"] is True
    assert data["checks"]["multimedia_loadable"] is True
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
    network = {f"{qt}/QtNetwork.pyd", f"{qt}/Qt6Network.dll"}
    missing_network = sorted(
        path for path in network if path not in shipped or not (bundle / path).is_file()
    )
    assert not missing_network, f"Missing QtNetwork runtime files: {missing_network}"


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
    _write_bundled_smoke_version(bundle)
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


def test_windows_acceptance_isolates_fixed_preferences_at_process_spawn(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows acceptance script environment")
    script = Path(__file__).resolve().parents[1] / "scripts/smoke_windows.ps1"
    caller_home = tmp_path / "caller local app data"
    caller_preferences = caller_home / "here" / "settings.json"
    caller_preferences.parent.mkdir(parents=True)
    canary = b'{"schema_version":1,"close_to_tray":true,"launch_at_login":true}'
    caller_preferences.write_bytes(canary)
    caller_ini = tmp_path / "caller preferences.ini"
    caller_ini.write_bytes(b"[General]\naccent=blue\n")
    bundle = tmp_path / "fake bundle"
    _write_bundled_smoke_version(bundle)
    installer = tmp_path / "fake installer.exe"
    installer.touch()
    harness = tmp_path / "preferences-boundary.ps1"
    harness.write_text(
        """param($SmokeScript, $Bundle, $Installer, $Evidence, $CallerHome, $CallerIni)
$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = $CallerHome
$env:HERE_SETTINGS_FILE = $CallerIni
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, [switch]$PassThru, $WindowStyle)
    $isolatedHome = [IO.Path]::GetRelativePath($WorkingDirectory, $env:LOCALAPPDATA)
    if ([IO.Path]::IsPathRooted($isolatedHome) -or ($isolatedHome -split '[\\\\/]')[0] -eq '..') {
        throw 'The Windows process can read fixed preferences outside the owned smoke root'
    }
    if ($env:HERE_SETTINGS_FILE -eq $CallerIni) { throw 'Inherited legacy INI reached spawn' }
    $fixedPreferences = Join-Path $env:LOCALAPPDATA 'here/settings.json'
    if (-not (Test-Path -LiteralPath $fixedPreferences -PathType Leaf)) {
        throw 'Fixed preferences must be seeded before the first acceptance child'
    }
    $preferences = Get-Content -Raw -LiteralPath $fixedPreferences | ConvertFrom-Json
    $version = $preferences.schema_version
    if (($version -isnot [int] -and $version -isnot [long]) -or $version -ne 1) {
        throw 'Expected acceptance preferences schema version 1'
    }
    foreach ($field in @('close_to_tray', 'launch_at_login')) {
        if ($preferences.$field -isnot [bool] -or $preferences.$field) {
            throw "Expected explicit false for acceptance preference $field"
        }
    }
    # Stop before running any executable or querying the Windows registry.
    throw 'expected-isolated-spawn-boundary'
}
try {
    & $SmokeScript -BundlePath $Bundle -InstallerPath $Installer -EvidenceDirectory $Evidence
    throw 'Acceptance unexpectedly bypassed the spawn boundary'
} catch {
    if ($_.Exception.Message -ne 'expected-isolated-spawn-boundary') { throw }
}
if ($env:LOCALAPPDATA -ne $CallerHome) { throw 'Caller LOCALAPPDATA was not restored' }
if ($env:HERE_SETTINGS_FILE -ne $CallerIni) { throw 'Caller legacy INI was not restored' }
Write-Output 'restored caller preference environment'
""",
        encoding="utf-8",
    )
    environment = os.environ | {"TMP": str(tmp_path), "TEMP": str(tmp_path)}
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(harness),
            str(script),
            str(bundle),
            str(installer),
            str(tmp_path / "evidence"),
            str(caller_home),
            str(caller_ini),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"restored caller preference environment" in result.stdout
    assert caller_preferences.read_bytes() == canary
    assert caller_ini.read_bytes() == b"[General]\naccent=blue\n"


def _write_bundled_smoke_version(bundle):
    provenance = bundle / BUNDLED_BUILD_PROVENANCE_PATH
    provenance.parent.mkdir(parents=True)
    provenance.write_text(json.dumps({"version": SYNTHETIC_VERSION}), encoding="utf-8")


@pytest.mark.skipif(os.name != "nt", reason="Windows acceptance script environment")
@pytest.mark.parametrize(
    ("changed_binary", "change", "expected_failure"),
    [
        (None, None, None),
        ("here.exe", "version", "version"),
        ("here-cli.exe", "version", "version"),
        ("here.exe", "multimedia_loadable", "multimedia_loadable"),
        ("here-cli.exe", "fts5_available", "fts5_available"),
    ],
)
def test_frozen_acceptance_requires_version_and_real_probe_flags(
    tmp_path, changed_binary, change, expected_failure
):
    # Stub only the subprocess boundary. The production smoke script parses,
    # accepts/rejects and records evidence for both frozen entry points.
    script = Path(__file__).resolve().parents[1] / "scripts/smoke_windows.ps1"
    bundle = tmp_path / "fake bundle"
    _write_bundled_smoke_version(bundle)
    fixtures = tmp_path / "reports"
    fixtures.mkdir()
    for binary in ["here.exe", "here-cli.exe"]:
        report = {
            "status": "ok",
            "frozen": True,
            "version": SYNTHETIC_VERSION,
            "checks": {
                "provider_configured": False,
                "hardware_opened": False,
                "recording_started": False,
                "editable_finder": False,
                "native_search_v2": True,
                "qt_local_ipc": True,
                "qt_tray_constructed": True,
                "windowed_stdio_absent": binary == "here.exe",
                "fts5_available": True,
                "multimedia_loadable": True,
            },
        }
        if changed_binary == binary:
            assert isinstance(report["checks"], dict)
            if change == "version":
                report["version"] = "0.5.0"
            elif change == "fts5_available":
                del report["checks"][change]
            else:
                report["checks"][change] = "true"
        (fixtures / f"{binary}.json").write_text(json.dumps(report), encoding="utf-8")

    driver = tmp_path / "frozen-reports.ps1"
    driver.write_text(
        """param($Smoke, $Bundle, $Evidence, $Reports)
$ErrorActionPreference = 'Stop'
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, [switch]$PassThru, $WindowStyle)
    if ($ArgumentList[0] -ne '--smoke-check') { throw 'Unexpected subprocess' }
    $json = Join-Path $Reports ((Split-Path -Leaf $FilePath) + '.json')
    Copy-Item -LiteralPath $json -Destination $ArgumentList[1].Trim('"')
    $process = [pscustomobject]@{ExitCode=0}
    $process | Add-Member -MemberType ScriptMethod -Name WaitForExit -Value { return $true }
    $process
}
& $Smoke -BundlePath $Bundle -EvidenceDirectory $Evidence
""",
        encoding="utf-8",
    )
    evidence = tmp_path / "evidence"
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(driver),
            str(script),
            str(bundle),
            str(evidence),
            str(fixtures),
        ],
        env=os.environ | {"TMP": str(tmp_path), "TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    receipt = evidence / "acceptance.json"
    assert receipt.is_file(), result.stderr
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    if expected_failure is None:
        assert result.returncode == 0, result.stderr
        assert payload["status"] == "ok"
        assert payload["checks"]["offrepo-no-key"] is True
    else:
        assert result.returncode != 0, "Malformed frozen report was accepted"
        assert payload["status"] == "failed"
        assert expected_failure.casefold() in payload["error"].casefold()
