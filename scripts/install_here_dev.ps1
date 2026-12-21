# Install a source-backed shortcut without replacing the distributed application.
[CmdletBinding()]
param(
    [string]$DesktopFolder = [Environment]::GetFolderPath('DesktopDirectory'),
    [string]$UseExistingEnvironment
)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'Here Dev desktop shortcuts require Windows.' }
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$destination = Join-Path (Resolve-Path -LiteralPath $DesktopFolder).Path 'Here Dev.lnk'
$venv = if ($UseExistingEnvironment) {
    (Resolve-Path -LiteralPath $UseExistingEnvironment).Path
} else {
    Join-Path $root 'build\here-dev\venv'
}
$target = Join-Path $venv 'Scripts\pythonw.exe'
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($destination)
if ((Test-Path -LiteralPath $destination) -and $link.TargetPath -ne $target) {
    throw 'Here Dev.lnk already points to another program.'
}
if (-not $UseExistingEnvironment) {
    $previous = $env:UV_PROJECT_ENVIRONMENT
    try {
        $env:UV_PROJECT_ENVIRONMENT = $venv
        uv sync --project $root --frozen --no-default-groups --managed-python --python 3.13.15
        if ($LASTEXITCODE) { throw 'Could not prepare the editable Python runtime.' }
    } finally {
        $env:UV_PROJECT_ENVIRONMENT = $previous
    }
}
$icon = Join-Path $env:LOCALAPPDATA 'Here Dev\here-dev.ico'
$makeIcon = @'
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from here import dev
from here.output.paths import replace_artifact, reserve_artifact_path, session_artifact_path
from here.ui.identity import icon
if Path(dev.__file__).resolve() != Path(sys.argv[1], "src", "dev.py").resolve():
    raise RuntimeError("The runtime is not editable in this checkout")
root = dev.prepare_profile()
app = QApplication(["Here Dev", "-platform", "offscreen"])
destination = session_artifact_path(root, "here-dev.ico")
stage = reserve_artifact_path(destination, ".ico")
try:
    if not icon("here-dev").pixmap(256).save(str(stage), "ICO"):
        raise RuntimeError("Could not create the development icon")
    replace_artifact(stage, destination)
finally:
    stage.unlink(missing_ok=True)
'@
& (Join-Path $venv 'Scripts\python.exe') -I -B -X utf8 -c $makeIcon $root
if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $target -PathType Leaf)) {
    throw 'Cannot verify the Here Dev launcher.'
}
$link.TargetPath = $target
$link.WorkingDirectory = $root
$link.Arguments = '-I -B -X utf8 -m here.dev'
$link.IconLocation = "$icon,0"
$link.Description = 'Here Dev · Pruebas de Halo y diagnóstico local'
$link.Save()
Write-Output $destination
