"""Release artifact propagation with a synthetic checkout and no Windows toolchain."""

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixtures.m5_windows_version_cases import (
    BUILD_CHECKOUT_SHA,
    BUILD_PROVENANCE_NAME,
    BUNDLED_BUILD_PROVENANCE_PATH,
    BUNDLED_NOTICE_PATH,
    CHECKSUM_MANIFEST_NAME,
    CHECKSUM_MEMBERS,
    COMPILER_PROVENANCE_NAME,
    INSTALLER_NAME,
    INVENTORY_NAME,
    MATCHING_NOTICE_BYTES,
    NOTICE_HEADING,
    NOTICE_NAME,
    ONEDIR_ZIP_NAME,
    PROJECT_TOML,
    SYNTHETIC_VERSION,
    UPLOAD_ARTIFACT_NAME,
    WHEEL_NAME,
)

ROOT = Path(__file__).resolve().parents[1]


def _sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


@pytest.fixture
def release_root(tmp_path):
    root = tmp_path / "synthetic checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text(PROJECT_TOML, encoding="utf-8")
    return root


@pytest.fixture
def notices(release_root, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "windows_notices_under_test", ROOT / "scripts/windows_notices.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", release_root)

    def installed_version(name):
        return {"here": SYNTHETIC_VERSION, "pyinstaller": "6.22.3"}[name]

    monkeypatch.setattr(module.metadata, "version", installed_version)
    monkeypatch.setattr(module, "distributions", lambda: [])
    return module


def test_notice_heading_follows_synthetic_project_version(release_root, notices, monkeypatch):
    packaging_notices = release_root / "packaging/notices"
    packaging_notices.mkdir(parents=True)
    (packaging_notices / "sources.json").write_text("[]", encoding="utf-8")
    native = release_root / "native-build"
    (native / "native-search").mkdir(parents=True)
    wheel = release_root / WHEEL_NAME
    wheel.write_bytes(b"synthetic wheel bytes")
    runtime = release_root / "runtime"
    runtime.mkdir()
    (runtime / "LICENSE.txt").write_text("Synthetic license", encoding="utf-8")
    monkeypatch.setattr(notices.sys, "base_prefix", str(runtime))
    for relative in ("licensing/license_notes.md", "_soundfile_data/COPYING"):
        path = runtime / relative
        path.parent.mkdir()
        path.write_text("Synthetic SoundFile license", encoding="utf-8")
    monkeypatch.setattr(
        notices.metadata, "distribution", lambda name: SimpleNamespace(locate_file=runtime.joinpath)
    )

    output = release_root / "notice output"
    notices.prepare(output, wheel, native)

    assert NOTICE_HEADING in (output / NOTICE_NAME).read_text(encoding="utf-8").splitlines()


@pytest.fixture
def audited_bundle(release_root, notices, monkeypatch):
    destination = release_root / "delivery"
    bundle = destination / "here"
    (bundle / BUNDLED_NOTICE_PATH).parent.mkdir(parents=True)
    (bundle / BUNDLED_NOTICE_PATH).write_bytes(MATCHING_NOTICE_BYTES)
    wheel = destination / WHEEL_NAME
    wheel.write_bytes(b"synthetic noneditable wheel")
    lock = release_root / "uv.lock"
    lock.write_text("# synthetic lock bytes", encoding="utf-8")
    compiler = release_root / "ISCC.exe"
    compiler.write_bytes(b"synthetic compiler bytes")

    native = release_root / "native-build"
    native.mkdir()
    dll = native / notices.NATIVE_DLL
    dll.write_bytes(b"synthetic native search DLL")
    shipped_dll = bundle / notices.NATIVE_RELATIVE
    shipped_dll.parent.mkdir(parents=True)
    shutil.copyfile(dll, shipped_dll)
    source = release_root / notices.NATIVE_SOURCE
    source.parent.mkdir()
    source.write_bytes(b"synthetic native source")
    receipt = {
        "path": notices.NATIVE_RELATIVE,
        "sha256": _sha(dll),
        "source": {"path": notices.NATIVE_SOURCE, "sha256": _sha(source)},
        "notices": [],
    }
    (native / "native-search-provenance.json").write_text(json.dumps(receipt), encoding="utf-8")
    runtime = release_root / "runtime"
    runtime.mkdir()
    for filename in ("python.exe", "python313.dll"):
        (runtime / filename).write_bytes(filename.encode())
    monkeypatch.setattr(notices.sys, "base_prefix", str(runtime))
    monkeypatch.setattr(notices, "pe_version", lambda path: None)
    monkeypatch.setattr(
        notices, "source_records", lambda item: {_sha(dll): [{"kind": "synthetic input"}]}
    )

    # Resolve a real HEAD from an owned Git checkout. The fixture SHA is used
    # below as a non-HEAD control and cannot be mistaken for build provenance.
    subprocess.run(["git", "init", "-q", str(release_root)], check=True, timeout=15)
    subprocess.run(
        [
            "git",
            "-C",
            str(release_root),
            "-c",
            "user.name=Synthetic",
            "-c",
            "user.email=synthetic@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=" + str(release_root / "absent hooks"),
            "commit",
            "--allow-empty",
            "-qm",
            "Synthetic package checkout",
        ],
        check=True,
        timeout=15,
    )
    sha = subprocess.check_output(
        ["git", "-C", str(release_root), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    assert sha != BUILD_CHECKOUT_SHA
    notices.audit(bundle, wheel, native)

    return destination, bundle, wheel, lock, compiler, sha


def test_build_provenance_identifies_checkout_and_shipped_bytes(audited_bundle):
    destination, bundle, wheel, lock, _, checkout_sha = audited_bundle
    external = destination / BUILD_PROVENANCE_NAME
    shipped = bundle / BUNDLED_BUILD_PROVENANCE_PATH
    assert external.read_bytes() == shipped.read_bytes()
    provenance = json.loads(external.read_bytes())
    assert provenance["source_commit"] == checkout_sha
    assert provenance["version"] == SYNTHETIC_VERSION
    assert provenance["wheel"] == {"filename": WHEEL_NAME, "sha256": _sha(wheel)}
    assert provenance["lock_sha256"] == _sha(lock)

    inventory = json.loads((destination / INVENTORY_NAME).read_bytes())
    rows = {entry["path"]: entry for entry in inventory["files"]}
    assert set(rows) == {
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file() and path.name != INVENTORY_NAME
    }
    for relative, row in rows.items():
        expected_file = bundle / relative
        assert row["bytes"] == expected_file.stat().st_size
        assert row["sha256"] == _sha(expected_file)


def test_checksums_package_synthetic_version_and_all_delivery_files(audited_bundle, notices):
    destination, bundle, _, _, compiler, _ = audited_bundle
    (destination / INSTALLER_NAME).write_bytes(b"synthetic setup")
    notices.checksums(destination, compiler)

    manifest = (destination / CHECKSUM_MANIFEST_NAME).read_text(encoding="utf-8")
    actual = {
        name: digest for digest, name in (line.split("  ", 1) for line in manifest.splitlines())
    }
    assert set(actual) == set(CHECKSUM_MEMBERS)
    for name in CHECKSUM_MEMBERS:
        assert actual[name] == _sha(destination / name)
    assert actual[NOTICE_NAME] == _sha(bundle / BUNDLED_NOTICE_PATH)
    with zipfile.ZipFile(destination / ONEDIR_ZIP_NAME) as archive:
        for relative, name in (
            (BUNDLED_NOTICE_PATH, NOTICE_NAME),
            (BUNDLED_BUILD_PROVENANCE_PATH, BUILD_PROVENANCE_NAME),
        ):
            assert archive.read(f"here/{relative}") == (destination / name).read_bytes()
    compiler_receipt = json.loads((destination / COMPILER_PROVENANCE_NAME).read_bytes())
    assert compiler_receipt == {"version": "6.7.0", "sha256": _sha(compiler)}


def test_build_provenance_records_build_date_in_utc(audited_bundle):
    destination, _, _, _, _, _ = audited_bundle
    provenance = json.loads((destination / BUILD_PROVENANCE_NAME).read_bytes())
    assert "build_date_utc" in provenance
    assert datetime.fromisoformat(provenance["build_date_utc"]).utcoffset() == timedelta(0)


def test_workflow_uses_checkout_version_for_installer_and_upload():
    # Hosted workflow expression substitution belongs to Actions. Resolve just
    # the declared version output here so user-facing paths are asserted.
    workflow = (ROOT / ".github/workflows/windows-package.yml").read_text(encoding="utf-8")
    output_reference = re.compile(r"\$\{\{\s*steps\.version\.outputs\.version\s*\}\}")
    resolved = output_reference.sub(SYNTHETIC_VERSION, workflow)
    installer = re.search(r"-InstallerPath\s+([^\s]+)", resolved)
    upload = re.search(r"^\s*name:\s+(here-[^\s]+-windows-x64)\s*$", resolved, re.M)
    assert installer is not None and installer[1].rstrip('"').endswith(f"/{INSTALLER_NAME}")
    assert upload is not None and upload[1] == UPLOAD_ARTIFACT_NAME
    assert re.search(r"^\s*dist/windows/THIRD_PARTY_NOTICES\.md\s*$", resolved, re.M)


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell 7 required")
@pytest.mark.skipif(sys.platform != "win32", reason="Windows build entry point")
def test_build_installs_exact_wheel_and_passes_version_to_inno(release_root):
    scripts = release_root / "scripts"
    scripts.mkdir()
    packaging = release_root / "packaging"
    packaging.mkdir()
    shutil.copyfile(ROOT / "packaging/installer.iss", packaging / "installer.iss")

    # Keep the PowerShell orchestration and its file operations. Replace only
    # the private interpreter executable with a local argv-recording script.
    build = (ROOT / "scripts/build_windows.ps1").read_text(encoding="utf-8")
    python_boundary = "'Scripts/python.exe'"
    assert build.count(python_boundary) == 1
    (scripts / "build_windows.ps1").write_text(
        build.replace(python_boundary, "'Scripts/python-stub.ps1'"), encoding="utf-8"
    )
    (scripts / "build_search_native.ps1").write_text(
        """param($Python, $OutputDirectory, $ToolchainArchives)
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
Set-Content -LiteralPath (Join-Path $OutputDirectory '_native_search_manifest.py') -Value '# stub'
""",
        encoding="utf-8",
    )
    python = r"""$global:LASTEXITCODE = 0
if ($args[0] -eq '-c' -or $args[2] -eq '-c') {
    if ($args[-1] -match 'sysconfig.get_path') {
        Join-Path $pwd 'site-packages'
    } elseif ($args[-1] -match 'sys.base_prefix') {
        $pwd.Path
    } elseif ($args[-1] -match "metadata.version\('here'\)") {
        $args[-1] | Set-Content -LiteralPath 'installed-assertion.txt'
    }
} elseif ($args[2] -eq '-m') {
    New-Item -ItemType Directory -Path 'dist/windows/here' | Out-Null
}
"""
    compiler = r"""$global:LASTEXITCODE = 0
$appVersion = ($args | Where-Object { $_ -like '/DAppVersion=*' }).Substring(13)
$output = ($args | Where-Object { $_ -like '/DOutputDir=*' }).Substring(12)
$script = Get-Content -LiteralPath $args[-1] -Raw
if ($script -notmatch '(?m)^AppVersion=\{#AppVersion\}') { throw 'AppVersion not propagated' }
if ($script -notmatch '(?m)^OutputBaseFilename=(?<stem>[^\r\n]+)') {
    throw 'Missing OutputBaseFilename'
}
$stem = $Matches.stem.Replace('{#AppVersion}', $appVersion)
Set-Content -LiteralPath (Join-Path $output "$stem.exe") -Value 'synthetic setup'
Set-Content -LiteralPath 'compiler-app-version.txt' -Value $appVersion
"""
    (release_root / "ISCC.ps1").write_text(compiler, encoding="utf-8")
    harness = """
param($Root)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $Root
New-Item -ItemType Directory -Force -Path 'site-packages/here/memory' | Out-Null
function global:uv {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'version' {
            $project = Get-Content -LiteralPath 'pyproject.toml' -Raw
            if ($project -notmatch '(?m)^version = "([^"]+)"') { throw 'Invalid fixture version' }
            $Matches[1]
        }
        'venv' {
            $scripts = Join-Path $args[-1] 'Scripts'
            New-Item -ItemType Directory -Force -Path $scripts | Out-Null
            Copy-Item -LiteralPath 'python-stub.ps1' -Destination $scripts
        }
        'build' {
            $wheelRoot = $args[([array]::IndexOf($args, '--out-dir') + 1)]
            New-Item -ItemType Directory -Force -Path $wheelRoot | Out-Null
            Set-Content -LiteralPath (Join-Path $wheelRoot '@WHEEL@') -Value 'synthetic wheel'
            $stale = Join-Path $wheelRoot 'here-0.5.0-py3-none-any.whl'
            Set-Content -LiteralPath $stale -Value 'stale wheel'
        }
        'pip' {
            if ($args[1] -eq 'install') {
                (Split-Path -Leaf $args[-1]) | Set-Content -LiteralPath 'installed-wheel.txt'
            }
        }
    }
}
& ./scripts/build_windows.ps1 -CompilerPath (Join-Path $Root 'ISCC.ps1')
""".replace("@WHEEL@", WHEEL_NAME)
    (release_root / "python-stub.ps1").write_text(python, encoding="utf-8")
    driver = release_root / "invoke-build.ps1"
    driver.write_text(harness, encoding="utf-8")
    result = subprocess.run(
        ["pwsh", "-NoProfile", "-File", str(driver), str(release_root)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (release_root / "installed-wheel.txt").read_text().strip() == WHEEL_NAME
    assertion = (release_root / "installed-assertion.txt").read_text()
    assert "site-packages" in assertion and "__editable__" in assertion
    assert SYNTHETIC_VERSION in assertion and "'0.5.0'" not in assertion
    assert (release_root / "compiler-app-version.txt").read_text().strip() == SYNTHETIC_VERSION
    assert (release_root / "dist/windows" / INSTALLER_NAME).is_file()
