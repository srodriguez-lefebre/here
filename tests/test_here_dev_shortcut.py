"""Build the real Shell link only in a disposable Windows directory."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")
def test_shortcut_points_to_editable_windowed_python_with_private_profile(tmp_path):
    checkout = Path(__file__).resolve().parents[1]
    script = checkout / "scripts" / "install_here_dev.ps1"
    assert script.is_file()
    code = """
    $ErrorActionPreference="Stop"
    & $env:DEV_SCRIPT -DesktopFolder $env:DEV_DESKTOP -UseExistingEnvironment $env:DEV_VENV
    $lnk=(New-Object -ComObject WScript.Shell).CreateShortcut(
        (Join-Path $env:DEV_DESKTOP 'Here Dev.lnk'))
    if ($lnk.TargetPath -ne (Join-Path $env:DEV_VENV 'Scripts/pythonw.exe') -or
        $lnk.Arguments -ne '-I -B -X utf8 -m here.dev' -or
        $lnk.WorkingDirectory -ne $env:DEV_ROOT) {throw "Wrong launch target"}
    $icon=$lnk.IconLocation.Split(',')[0]
    if (-not (Test-Path -LiteralPath $icon -PathType Leaf)) {throw "Missing icon"}
    """

    subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", code],
        env={
            **os.environ,
            "DEV_SCRIPT": str(script),
            "DEV_DESKTOP": str(tmp_path),
            "DEV_VENV": sys.prefix,
            "DEV_ROOT": str(checkout),
            "LOCALAPPDATA": str(tmp_path),
        },
        check=True,
        timeout=45,
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")
def test_do_not_replace_other_files_via_a_linked_icon(tmp_path):
    other = tmp_path / "external"
    other.write_bytes(b"untouched")
    dev = tmp_path / "Here Dev"
    dev.mkdir()
    (dev / "here-dev.ico").hardlink_to(other)
    script = Path(__file__).resolve().parents[1] / "scripts" / "install_here_dev.ps1"
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script),
            "-DesktopFolder",
            str(tmp_path),
            "-UseExistingEnvironment",
            sys.prefix,
        ],
        env={**os.environ, "LOCALAPPDATA": str(tmp_path)},
        capture_output=True,
        timeout=45,
    )
    assert other.read_bytes() == b"untouched"
    assert result.returncode != 0
