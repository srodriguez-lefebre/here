"""T5 upgrade harness contracts with inert installers and a separate SQLite control."""

import hashlib
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from test_memory_database import _database, _meeting, _open

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "upgrade_windows.ps1"

HARNESS = r"""
param($Script, $Old, $New, $Evidence, $Scratch, $Scenario, $OldHash, $NewHash)
$ErrorActionPreference = 'Stop'
$events = Join-Path $Scratch 'actions.txt'
$fakeLocal = Join-Path $Scratch 'synthetic local'
$fakeStart = Join-Path $Scratch 'synthetic programs'
$install = Join-Path $fakeLocal 'Programs/here'
$shortcut = Join-Path $fakeStart 'here/here.lnk'
$data = Join-Path $fakeLocal 'here'
$legacy = Join-Path $data 'sessions/20260101_120000/transcript.txt'
$preserve = Join-Path $data 'preserve.txt'
$appId = '{94BE3378-6B95-48A1-BD13-C534746C7319}'
$state = @{ Registration = $null }

# Catch accidental process dispatch. Both supplied .exe files are inert text anyway.
function Start-Process {
    Add-Content -LiteralPath $events -Value 'unexpected-real-launch'
    throw 'The upgrade test must never launch a product process'
}
$env:LOCALAPPDATA = Join-Path $Scratch 'redirected caller local'
$cli = @{ OldInstaller = $Old; NewInstaller = $New; EvidenceDirectory = $Evidence }
if ($Scenario -eq 'public-unowned') {
    & $Script @cli
    return
}

New-Item -ItemType Directory -Path @($fakeLocal, $fakeStart) | Out-Null
. $Script
$registration = @{
    AppId = $appId; InstallLocation = $install; StartShortcut = $shortcut
}
if ($Scenario -eq 'preinstalled') { $state.Registration = $registration.Clone() }
$readProfile = {
    $sid = 'S-1-5-21-10-20-30-1001'
    $authorization = $sid
    if ($Scenario -eq 'sid-mismatch') { $authorization = 'S-1-5-21-10-20-30-1002' }
    @{
        Sid = $sid; AuthorizedSid = $authorization
        LocalAppData = $fakeLocal; Programs = $fakeStart
    }
}
$readPins = {
    if ($Scenario -eq 'old-hash') { $OldHash = '0' * 64 }
    if ($Scenario -eq 'new-hash') { $NewHash = '0' * 64 }
    @{ OldSha256 = $OldHash; NewSha256 = $NewHash }
}
$readInstallation = {
    if ($Scenario -eq 'sid-mismatch') {
        Add-Content -LiteralPath $events -Value 'unowned-installation-lookup'
        throw 'Profile authorization must precede Windows installation observations'
    }
    $state.Registration
}
$invokeAction = {
    param($Phase, $Path)
    Add-Content -LiteralPath $events -Value $Phase
    switch ($Phase) {
        'install-old' {
            if ($Path -ne $Old) { throw 'Wrong N installer' }
            New-Item -ItemType Directory -Path $install -Force | Out-Null
            New-Item -ItemType Directory -Path (Split-Path $shortcut) -Force | Out-Null
            [IO.File]::WriteAllText($shortcut, 'synthetic Start shortcut')
            $state.Registration = $registration.Clone()
        }
        'start-old' {
            if ($Path -ne $shortcut) { throw 'N did not start from its Start shortcut' }
            New-Item -ItemType Directory -Path (Split-Path $legacy) -Force | Out-Null
            [IO.File]::WriteAllText($legacy, 'synthetic M1 transcript')
            [IO.File]::WriteAllText($preserve, 'preserve synthetic canary')
        }
        'exit-old' {
            if ($Scenario -eq 'foreign-registration') {
                $state.Registration.StartShortcut = Join-Path $Scratch 'unowned.lnk'
            }
        }
        'install-new' {
            if ($Path -ne $New) { throw 'Wrong N+1 installer' }
            if ($Scenario -eq 'changed-data') {
                [IO.File]::WriteAllText($legacy, 'synthetic changed transcript')
                Remove-Item -LiteralPath $preserve
            }
        }
        'start-new' {
            if ($Path -ne $shortcut) { throw 'N+1 did not use the same Start shortcut' }
        }
        'exit-new' {}
        default { throw "Unexpected simulated process action: $Phase" }
    }
}
Invoke-HereWindowsUpgrade @cli -ReadProfile $readProfile -ReadInstallerPins $readPins `
    -ReadInstallation $readInstallation -InvokeAction $invokeAction
"""

LEGACY = "sessions/20260101_120000/transcript.txt"
CANARY = "preserve.txt"


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@pytest.fixture
def run_upgrade(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows PowerShell upgrade contract")
    harness = tmp_path / "invoke upgrade.ps1"
    harness.write_text(HARNESS, encoding="utf-8")
    old = tmp_path / "here-0.2.0-windows-x64-setup.exe"
    old.write_bytes(b"inert N setup fixture")
    new = tmp_path / "here-1.0.0-windows-x64-setup.exe"
    new.write_bytes(b"inert N+1 setup fixture")
    evidence = tmp_path / "evidence"
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("HERE_", "OPENAI_", "INTELLIGENCE_", "TRANSCRIPTIONS_"))
    }
    environment.update(TMP=str(tmp_path), TEMP=str(tmp_path))

    def run(scenario):
        assert SCRIPT.is_file(), "T5 upgrade PowerShell entry point is missing"
        result = subprocess.run(
            [
                "pwsh",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(harness),
                str(SCRIPT),
                str(old),
                str(new),
                str(evidence),
                str(tmp_path),
                scenario,
                hashlib.sha256(old.read_bytes()).hexdigest(),
                hashlib.sha256(new.read_bytes()).hexdigest(),
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        events = tmp_path / "actions.txt"
        actions = events.read_text(encoding="utf-8").splitlines() if events.is_file() else []
        receipt = evidence / "upgrade.json"
        report = json.loads(receipt.read_text(encoding="utf-8-sig")) if receipt.is_file() else {}
        assert "unexpected-real-launch" not in actions
        return result, actions, report

    return run


def test_upgrade_refuses_unowned_profile_before_launching_either_installer(run_upgrade):
    result, actions, _ = run_upgrade("public-unowned")

    assert result.returncode != 0
    assert "profile" in (result.stdout + result.stderr).lower()
    assert actions == []


@pytest.mark.parametrize(
    ("scenario", "diagnostic"),
    [
        ("sid-mismatch", "profile"),
        ("old-hash", "sha"),
        ("new-hash", "sha"),
        ("preinstalled", "install"),
    ],
)
def test_upgrade_preflight_refuses_invalid_inputs_without_launch(run_upgrade, scenario, diagnostic):
    result, actions, report = run_upgrade(scenario)

    assert result.returncode != 0 or report.get("status") == "failed"
    assert diagnostic in (result.stdout + result.stderr + json.dumps(report)).lower()
    assert actions == []


def test_upgrade_refuses_registration_mismatch_before_new_installer(run_upgrade):
    result, actions, report = run_upgrade("foreign-registration")

    assert result.returncode != 0 or report.get("status") == "failed"
    assert actions == ["install-old", "start-old", "exit-old"]


@pytest.mark.parametrize("modified", [False, True], ids=["preserved", "changed-and-missing"])
def test_upgrade_compares_observed_file_only_baseline(run_upgrade, tmp_path, modified):
    result, actions, report = run_upgrade("changed-data" if modified else "preserved")

    assert actions[:5] == ["install-old", "start-old", "exit-old", "install-new", "start-new"]
    assert actions[5:] in ([], ["exit-new"])
    assert report["status"] == ("failed" if modified else "ok")
    if not modified:
        assert result.returncode == 0, result.stderr
    assert report["baseline"]["catalog"] == "absent"
    absolute_temp = str(tmp_path).replace("\\", "/").casefold()
    receipt_text = json.dumps(report, ensure_ascii=False).replace("\\\\", "/").casefold()
    assert absolute_temp not in receipt_text
    hashes = {
        record["path"]: (record["before_sha256"], record["after_sha256"])
        for record in report["files"]
    }
    original = _sha("synthetic M1 transcript")
    canary = _sha("preserve synthetic canary")
    assert hashes[LEGACY] == (
        original,
        _sha("synthetic changed transcript") if modified else original,
    )
    assert hashes[CANARY] == (canary, None if modified else canary)


def _catalog_state(connection):
    return (
        connection.execute("PRAGMA user_version").fetchone()[0],
        tuple(tuple(row) for row in connection.execute("SELECT * FROM meetings ORDER BY id")),
        tuple(
            tuple(row)
            for row in connection.execute(
                "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
            )
        ),
    )


def _assert_integrity(connection):
    assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_upgrade_backup_control_preserves_v1_state_with_current_migrations(tmp_path, monkeypatch):
    database = _database()
    migrations = database.MIGRATIONS
    root = tmp_path / "separate v1 catalog"
    with monkeypatch.context() as v1_only:
        v1_only.setattr(database, "MIGRATIONS", migrations[:1])
        library = _open(root)
    try:
        _meeting(library.connection)
        library.connection.commit()
        before = _catalog_state(library.connection)
        assert before[0] == 1
        assert before[2][0][:2] == (1, "initial_catalog")
    finally:
        library.close()

    library = database.open_library(root)
    try:
        report = database.migrate(library)
        backup = report.backup_path
        assert backup is not None
        assert backup.parent == root / "backups"
        assert backup in library.managed_backup_paths()
        assert (report.from_version, report.to_version) == (1, migrations[-1].version)
        assert tuple(report.applied_versions) == tuple(m.version for m in migrations[1:])
        after = _catalog_state(library.connection)
        assert after[0] == migrations[-1].version
        assert after[1] == before[1]
        assert tuple(row[:2] for row in after[2]) == tuple(
            (migration.version, migration.name) for migration in migrations
        )
        _assert_integrity(library.connection)
        with closing(sqlite3.connect(f"{backup.as_uri()}?mode=ro", uri=True)) as backup_db:
            assert _catalog_state(backup_db) == before
            _assert_integrity(backup_db)
    finally:
        library.close()


PROFILE_RECEIPT_HARNESS = r"""
param($Script, $Evidence)
$ErrorActionPreference = 'Stop'
. $Script
if (-not (Get-Command Read-HereUpgradeProfileReceipt -CommandType Function -ErrorAction Ignore)) {
    throw 'Missing profile receipt reader'
}
try {
    $receipt = Read-HereUpgradeProfileReceipt -EvidenceDirectory $Evidence
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 11
}
$receipt | ConvertTo-Json -Depth 5 -Compress
"""


@pytest.fixture
def profile_receipt(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows PowerShell upgrade profile receipt")
    evidence = tmp_path / "private evidence"
    evidence.mkdir()
    document = {
        "version": 1,
        "purpose": "here-clean-windows-upgrade",
        "sid": "S-1-5-21-10-20-30-1001",
        "profile_directory": str(tmp_path / "authorized profile"),
        "local_app_data": str(tmp_path / "authorized profile" / "Local"),
        "programs": str(tmp_path / "authorized profile" / "Programs"),
        "new_installer_sha256": "a" * 64,
    }
    harness = tmp_path / "read receipt.ps1"
    harness.write_text(PROFILE_RECEIPT_HARNESS, encoding="utf-8")
    return evidence, document, harness


def _read_profile_receipt(harness, evidence):
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("HERE_", "OPENAI_", "INTELLIGENCE_", "TRANSCRIPTIONS_"))
    }
    environment.update(TMP=str(harness.parent), TEMP=str(harness.parent))
    return subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(harness),
            str(SCRIPT),
            str(evidence),
        ],
        cwd=harness.parent,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def _assert_receipt_refused(result, evidence, document):
    assert result.returncode == 11, result.stderr
    assert result.stdout == ""
    assert "Upgrade profile receipt" in result.stderr
    assert str(evidence) not in result.stderr
    assert document["sid"] not in result.stderr
    for field in ("profile_directory", "local_app_data", "programs", "new_installer_sha256"):
        assert document[field] not in result.stderr


def test_upgrade_profile_receipt_reads_explicit_authorization(profile_receipt):
    evidence, document, harness = profile_receipt
    (evidence / "upgrade-inputs.json").write_text(json.dumps(document), encoding="utf-8")

    result = _read_profile_receipt(harness, evidence)

    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert {key: observed[key] for key in document} == document
    assert type(observed["version"]) is int


@pytest.mark.parametrize(
    "scenario",
    [
        "absent",
        "malformed",
        "array",
        "wrong-purpose",
        "string-version",
        "boolean-version",
        "float-version",
        "invalid-sid",
        "nonstring-programs",
        "relative-profile",
        "relative-local",
        "drive-relative-programs",
        "invalid-sha256",
    ],
)
def test_upgrade_profile_receipt_rejects_unusable_authorization(profile_receipt, scenario):
    evidence, document, harness = profile_receipt
    receipt = evidence / "upgrade-inputs.json"
    changes = {
        "wrong-purpose": {"purpose": "another-purpose"},
        "string-version": {"version": "1"},
        "boolean-version": {"version": True},
        "float-version": {"version": 1.0},
        "invalid-sid": {"sid": "synthetic-invalid-sid"},
        "nonstring-programs": {"programs": [document["programs"]]},
        "relative-profile": {"profile_directory": "relative/profile"},
        "relative-local": {"local_app_data": "relative/local"},
        "drive-relative-programs": {"programs": "C:relative"},
        "invalid-sha256": {"new_installer_sha256": "g" * 64},
    }
    if scenario == "malformed":
        receipt.write_text("{", encoding="utf-8")
    elif scenario == "array":
        receipt.write_text(json.dumps([document]), encoding="utf-8")
    elif scenario != "absent":
        receipt.write_text(json.dumps(document | changes[scenario]), encoding="utf-8")

    _assert_receipt_refused(_read_profile_receipt(harness, evidence), evidence, document)


@pytest.mark.parametrize("link_kind", ["directory", "leaf"])
def test_upgrade_profile_receipt_rejects_reparse_points(profile_receipt, link_kind):
    evidence, document, harness = profile_receipt
    target = evidence / "upgrade-inputs.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    try:
        if link_kind == "directory":
            alias = evidence.with_name("linked evidence")
            alias.symlink_to(evidence, target_is_directory=True)
            evidence = alias
        else:
            outside = evidence.with_name("outside receipt.json")
            target.rename(outside)
            target.symlink_to(outside)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("Creating Windows symlinks requires an unavailable privilege")

    _assert_receipt_refused(_read_profile_receipt(harness, evidence), evidence, document)
