[CmdletBinding()]
param(
    [string]$OldInstaller,
    [string]$NewInstaller,
    [string]$EvidenceDirectory
)

function Assert-HereUpgradePath([string]$Path) {
    $ancestors = [Collections.Generic.Stack[string]]::new()
    for ($current = $Path; $current; $current = [IO.Path]::GetDirectoryName($current)) {
        $ancestors.Push($current)
    }
    foreach ($current in $ancestors) {
        try { $item = Get-Item -LiteralPath $current -Force -ErrorAction Stop }
        catch [System.Management.Automation.ItemNotFoundException] { break }
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Unexpected reparse point'
        }
    }
}

function Get-HereUpgradeHash([string]$Path) {
    Assert-HereUpgradePath $Path
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

function Assert-HereUpgradeRegistration($Registration, $InstallPath, $Shortcut) {
    if (!$Registration -or $Registration.AppId -ne '{94BE3378-6B95-48A1-BD13-C534746C7319}' -or
        $Registration.InstallLocation.TrimEnd('\') -ne $InstallPath -or
        $Registration.StartShortcut -ne $Shortcut) {
        throw 'Unexpected installation registration'
    }
    Assert-HereUpgradePath $InstallPath
    Assert-HereUpgradePath $Shortcut
    if (!(Test-Path -LiteralPath $InstallPath -PathType Container) -or
        !(Test-Path -LiteralPath $Shortcut -PathType Leaf)) {
        throw 'Missing installation or Start entry'
    }
}

function Get-HereUpgradeCatalog($Data) {
    $path = Join-Path $Data 'library.sqlite3'
    Assert-HereUpgradePath $path
    if (Test-Path -LiteralPath $path -PathType Leaf) { return 'present' }
    if (Test-Path -LiteralPath $path) { throw 'Unexpected catalog path' }
    return 'absent'
}

function Invoke-HereWindowsUpgrade {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$OldInstaller,
        [Parameter(Mandatory)][string]$NewInstaller,
        [Parameter(Mandatory)][string]$EvidenceDirectory,
        [Parameter(Mandatory)][scriptblock]$ReadProfile,
        [Parameter(Mandatory)][scriptblock]$ReadInstallerPins,
        [Parameter(Mandatory)][scriptblock]$ReadInstallation,
        [Parameter(Mandatory)][scriptblock]$InvokeAction,
        [scriptblock]$PrepareFixture
    )
    $ErrorActionPreference = 'Stop'
    $pending = @('schema and catalog integrity', 'separate SQLite v1 backup control',
        'supported legacy opening or import', 'search', 'seek', 'local question')
    $report = [ordered]@{
        status = 'failed'; phase = 'profile'; code = 'profile_unverified'
        baseline = @{ catalog = 'unobserved' }; after = @{ catalog = 'unobserved' }
        files = @(); installer_sha256 = @{}; pending = $pending
    }
    $receipt = $null
    try {
        $profileProof = & $ReadProfile
        if (!$profileProof.Sid -or $profileProof.Sid -ne $profileProof.AuthorizedSid -or
            ![IO.Path]::IsPathFullyQualified($profileProof.LocalAppData) -or
            ![IO.Path]::IsPathFullyQualified($profileProof.Programs)) {
            throw 'Unverified disposable profile'
        }
        $report.phase = 'evidence'
        $report.code = 'evidence_destination_unavailable'
        $output = [IO.Path]::GetFullPath($EvidenceDirectory, $PWD.ProviderPath)
        Assert-HereUpgradePath $output
        [IO.Directory]::CreateDirectory($output) | Out-Null
        $receipt = [IO.File]::Open((Join-Path $output 'upgrade.json'), 'CreateNew', 'Write', 'Read')

        $report.phase = 'installer-hashes'
        $report.code = 'installer_sha256_mismatch'
        $pins = & $ReadInstallerPins
        $OldInstaller = [IO.Path]::GetFullPath($OldInstaller, $PWD.ProviderPath)
        $NewInstaller = [IO.Path]::GetFullPath($NewInstaller, $PWD.ProviderPath)
        $oldHash = Get-HereUpgradeHash $OldInstaller
        $newHash = Get-HereUpgradeHash $NewInstaller
        if ($pins.OldSha256 -notmatch '^[a-fA-F0-9]{64}$' -or
            $pins.NewSha256 -notmatch '^[a-fA-F0-9]{64}$' -or
            $oldHash -ne $pins.OldSha256 -or $newHash -ne $pins.NewSha256) {
            throw 'Installer SHA-256 mismatch'
        }
        $report.installer_sha256 = @{ old = $oldHash; new = $newHash }

        $report.phase = 'installation-preflight'
        $report.code = 'installation_conflict'
        $installPath = Join-Path $profileProof.LocalAppData 'Programs/here'
        $group = Join-Path $profileProof.Programs 'here'
        $shortcut = Join-Path $group 'here.lnk'
        $data = Join-Path $profileProof.LocalAppData 'here'
        foreach ($path in @($installPath, $group, $data)) {
            Assert-HereUpgradePath $path
            if (Test-Path -LiteralPath $path) { throw 'Existing install, Start or data path' }
        }
        if (& $ReadInstallation) { throw 'Existing installation registration' }

        # The real entry point supplies the receipted inventory. The private runner
        # also accepts the minimal file-only scenario from the contract tests.
        $paths = @('preserve.txt', 'sessions/20260101_120000/transcript.txt')
        if ($PrepareFixture) {
            $report.phase = 'fixture-preflight'
            $report.code = 'fixture_unverified'
            $paths = @(& $PrepareFixture 'verify' $data)
        }

        $report.phase = 'install-old'
        $report.code = 'old_installation_failed'
        & $InvokeAction 'install-old' $OldInstaller | Out-Null
        $registration = & $ReadInstallation
        Assert-HereUpgradeRegistration $registration $installPath $shortcut
        $report.phase = 'start-old'
        $report.code = 'old_launch_failed'
        & $InvokeAction 'start-old' $shortcut | Out-Null
        if ($PrepareFixture) {
            $report.phase = 'fixture-stage'
            $report.code = 'fixture_staging_failed'
            & $PrepareFixture 'stage' $data | Out-Null
        }
        $report.phase = 'exit-old'
        $report.code = 'old_exit_failed'
        & $InvokeAction 'exit-old' $shortcut | Out-Null

        $report.phase = 'baseline'
        $report.code = 'baseline_unverified'
        $report.baseline.catalog = Get-HereUpgradeCatalog $data
        if ($report.baseline.catalog -ne 'absent') { throw 'Expected file-only M1 baseline' }
        if ($PrepareFixture) { & $PrepareFixture 'baseline' $data | Out-Null }
        foreach ($relative in $paths) {
            $hash = Get-HereUpgradeHash (Join-Path $data $relative)
            if (!$hash) { throw 'Synthetic baseline file missing' }
            $report.files += [ordered]@{ path = $relative; before_sha256 = $hash; after_sha256 = $null }
        }

        $report.phase = 'upgrade-preflight'
        $report.code = 'installation_registration_changed'
        $currentRegistration = & $ReadInstallation
        Assert-HereUpgradeRegistration $currentRegistration $installPath $shortcut
        foreach ($proof in @('ExecutableSha256', 'UninstallerSha256', 'StartSha256', 'UninstallStartSha256',
            'UninstallString', 'QuietUninstallString')) {
            if ($currentRegistration[$proof] -ne $registration[$proof]) {
                throw 'Previously verified installation changed'
            }
        }
        if ((Get-HereUpgradeHash $NewInstaller) -ne $newHash) {
            $report.code = 'installer_sha256_mismatch'
            throw 'Candidate SHA-256 changed'
        }
        $report.phase = 'install-new'
        $report.code = 'new_installation_failed'
        & $InvokeAction 'install-new' $NewInstaller | Out-Null
        Assert-HereUpgradeRegistration (& $ReadInstallation) $installPath $shortcut
        $report.phase = 'start-new'
        $report.code = 'new_launch_failed'
        & $InvokeAction 'start-new' $shortcut | Out-Null
        $report.phase = 'exit-new'
        $report.code = 'new_exit_failed'
        & $InvokeAction 'exit-new' $shortcut | Out-Null
        $report.phase = 'comparison'
        $report.code = 'preservation_failed'
        $report.after.catalog = Get-HereUpgradeCatalog $data
        foreach ($record in $report.files) {
            $record.after_sha256 = Get-HereUpgradeHash (Join-Path $data $record.path)
        }
        if ($report.files | Where-Object { $_.after_sha256 -ne $_.before_sha256 }) {
            throw 'Synthetic baseline did not survive upgrade'
        }
        $report.status = 'ok'
        $report.code = 'automated_comparison_completed'
        $report.phase = 'complete'
    }
    catch [TimeoutException] {
        $report.code = 'setup_timed_out_may_still_be_running'
        throw "Here upgrade stopped ($($report.phase), $($report.code))."
    }
    catch {
        if ($_.Exception.Message -cmatch '^Upgrade profile receipt (missing|invalid|does not match Windows profile)\.$') {
            $report.code = switch ($Matches[1]) {
                'missing' { 'profile_receipt_missing' }
                'invalid' { 'profile_receipt_invalid' }
                default { 'profile_receipt_profile_mismatch' }
            }
            throw
        }
        throw "Here upgrade stopped ($($report.phase), $($report.code))."
    }
    finally {
        if ($receipt) {
            try {
                $bytes = [Text.Encoding]::UTF8.GetBytes(($report | ConvertTo-Json -Depth 6))
                $receipt.Write($bytes, 0, $bytes.Length)
                $receipt.Flush($true)
            }
            finally { $receipt.Dispose() }
        }
    }
}

function Read-HereUpgradeProfileReceipt {
    param([Parameter(Mandatory)][string]$EvidenceDirectory)
    # The operator stages this input for the dedicated account before invoking T5.
    $missing = $false
    try {
        $directory = [IO.Path]::GetFullPath($EvidenceDirectory, $PWD.ProviderPath)
        $path = Join-Path $directory 'upgrade-inputs.json'
        Assert-HereUpgradePath $path
        try { $item = Get-Item -LiteralPath $path -Force -ErrorAction Stop }
        catch [System.Management.Automation.ItemNotFoundException] {
            $missing = $true
            throw
        }
        if ($item -isnot [IO.FileInfo]) { throw 'Expected receipt file' }
        $document = Get-Content -LiteralPath $path -Raw -ErrorAction Stop |
            ConvertFrom-Json -AsHashtable -NoEnumerate -ErrorAction Stop
        if ($document -isnot [Collections.IDictionary] -or $document.Count -ne 7 -or
            $document.Keys -cnotcontains 'version' -or
            ($document.version -isnot [int] -and $document.version -isnot [long]) -or
            $document.version -ne 1) {
            throw 'Unexpected receipt structure'
        }
        $result = [ordered]@{ version = $document.version }
        foreach ($name in @('purpose', 'sid', 'profile_directory', 'local_app_data',
            'programs', 'new_installer_sha256')) {
            $value = $document[$name]
            if ($document.Keys -cnotcontains $name -or $value -isnot [string] -or
                [string]::IsNullOrWhiteSpace($value)) {
                throw 'Unexpected receipt field'
            }
            $result[$name] = $value
        }
        if ($result.purpose -cne 'here-clean-windows-upgrade' -or
            $result.sid -cnotmatch '\AS-1-5-21-(?:[0-9]+-){3}[0-9]+\z' -or
            $result.new_installer_sha256 -notmatch '\A[a-fA-F0-9]{64}\z') {
            throw 'Unexpected receipt purpose or identity'
        }
        foreach ($name in @('profile_directory', 'local_app_data', 'programs')) {
            if ($result[$name] -notmatch '\A[A-Za-z]:[\\/][^:*?"<>|\x00-\x1f]*\z' -or
                ![IO.Path]::IsPathFullyQualified($result[$name])) {
                throw 'Expected absolute Windows path'
            }
        }
        return $result
    }
    catch {
        if ($missing) { throw 'Upgrade profile receipt missing.' }
        throw 'Upgrade profile receipt invalid.'
    }
}

function Read-HereUpgradeProfile {
    $authorization = Read-HereUpgradeProfileReceipt -EvidenceDirectory $upgradeInputs
    try { Read-HereUpgradeEffectiveProfile $authorization }
    catch { throw 'Upgrade profile receipt does not match Windows profile.' }
}

function Read-HereUpgradeEffectiveProfile($Authorization) {
    if (!$IsWindows) { throw 'Windows profile required' }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    try {
        $sid = $identity.User.Value
        if ($sid -notmatch '^S-1-5-21-(?:\d+-){3}\d+$' -or
            $identity.Groups.Value -contains 'S-1-5-32-544') {
            throw 'Dedicated standard-user profile required'
        }
    }
    finally { $identity.Dispose() }

    $profileKey = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$sid"
    $homePath = (Get-ItemProperty -LiteralPath $profileKey -Name ProfileImagePath).ProfileImagePath
    $homePath = [Environment]::ExpandEnvironmentVariables($homePath)
    $local = [Environment]::GetFolderPath('LocalApplicationData')
    $roaming = [Environment]::GetFolderPath('ApplicationData')
    $programs = [Environment]::GetFolderPath('Programs')
    if ($homePath -notmatch '^[A-Za-z]:\\' -or $env:USERPROFILE -ne $homePath -or
        $local -ne (Join-Path $homePath 'AppData/Local') -or $env:LOCALAPPDATA -ne $local -or
        $roaming -ne (Join-Path $homePath 'AppData/Roaming') -or $env:APPDATA -ne $roaming -or
        $programs -ne (Join-Path $roaming 'Microsoft/Windows/Start Menu/Programs') -or
        !(Test-Path -LiteralPath "Registry::HKEY_USERS\$sid\Software")) {
        throw 'Unexpected effective Windows profile or Known Folder'
    }
    foreach ($path in @($homePath, $local, $roaming, $programs)) {
        Assert-HereUpgradePath $path
        if (!(Test-Path -LiteralPath $path -PathType Container)) { throw 'Profile path missing' }
    }
    if (Get-ChildItem Env: | Where-Object {
            $_.Name -match '^(HERE_|OPENAI_|INTELLIGENCE_|TRANSCRIPTIONS_DIR$|QT_)'
        }) {
        throw 'Application environment override present'
    }

    $install = Join-Path $local 'Programs/here'
    foreach ($protected in @($install, (Join-Path $local 'here'), (Join-Path $programs 'here'))) {
        if ($upgradeInputs -eq $protected -or
            $upgradeInputs.StartsWith($protected + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Evidence overlaps a managed destination'
        }
    }
    if ($Authorization.sid -ne $sid -or $Authorization.profile_directory -ne $homePath -or
        $Authorization.local_app_data -ne $local -or $Authorization.programs -ne $programs) {
        throw 'Disposable account receipt does not match the effective profile'
    }
    @{
        Sid = $sid; AuthorizedSid = $Authorization.sid; LocalAppData = $local; Programs = $programs
        NewSha256 = $Authorization.new_installer_sha256
    }
}

function Read-HereUpgradeInstallation {
    $appId = '{94BE3378-6B95-48A1-BD13-C534746C7319}'
    $root = 'Software\Microsoft\Windows\CurrentVersion\Uninstall'
    $key = "Registry::HKEY_USERS\$($realProfile.Sid)\$root\${appId}_is1"
    foreach ($hive in @(
        "Registry::HKEY_USERS\$($realProfile.Sid)\Software\WOW6432Node",
        'HKLM:\Software', 'HKLM:\Software\WOW6432Node'
    )) {
        if (Test-Path -LiteralPath "$hive\Microsoft\Windows\CurrentVersion\Uninstall\${appId}_is1") {
            throw 'Conflicting installation registration'
        }
    }
    $commonPrograms = [Environment]::GetFolderPath('CommonPrograms')
    if (!$commonPrograms -or (Test-Path -LiteralPath (Join-Path $commonPrograms 'here'))) {
        throw 'Conflicting common Start group'
    }
    if (!(Test-Path -LiteralPath $key)) {
        if ($realState.RequiredVersion -or
            (Test-Path -LiteralPath "Registry::HKEY_USERS\$($realProfile.Sid)\Software\here")) {
            throw 'Missing installation or existing Here preferences'
        }
        return
    }
    if (!$realState.RequiredVersion) { throw 'Existing installation registration' }
    $registration = Get-ItemProperty -LiteralPath $key
    $expected = Join-Path $realProfile.LocalAppData 'Programs/here'
    $group = Join-Path $realProfile.Programs 'here'
    $shortcut = Join-Path $group 'here.lnk'
    $uninstallShortcut = Join-Path $group 'Uninstall here.lnk'
    $exe = Join-Path $expected 'here.exe'
    $uninstaller = Join-Path $expected 'unins000.exe'
    $quotedUninstaller = '"' + [regex]::Escape($uninstaller) + '"'
    if ($registration.InstallLocation.TrimEnd('\') -ne $expected -or
        $registration.DisplayVersion -ne $realState.RequiredVersion) {
        throw 'Unexpected installed location or version'
    }
    if ($registration.UninstallString -notmatch ('^' + $quotedUninstaller + '$') -or
        $registration.QuietUninstallString -notmatch ('^' + $quotedUninstaller + ' /(?:SILENT|VERYSILENT)$')) {
        throw 'Unexpected uninstall command'
    }
    $exeHash = Get-HereUpgradeHash $exe
    $uninstallHash = Get-HereUpgradeHash $uninstaller
    $startHash = Get-HereUpgradeHash $shortcut
    $uninstallStartHash = Get-HereUpgradeHash $uninstallShortcut
    if (!$exeHash -or !$uninstallHash -or !$startHash -or !$uninstallStartHash) {
        throw 'Missing expected installed executable, uninstaller or Start entry'
    }
    $shell = New-Object -ComObject WScript.Shell
    try {
        $link = $shell.CreateShortcut($shortcut)
        try {
            if ($link.TargetPath -ne $exe -or $link.WorkingDirectory -ne $expected -or $link.Arguments) {
                throw 'Unexpected Start shortcut target'
            }
        }
        finally { [Runtime.InteropServices.Marshal]::ReleaseComObject($link) | Out-Null }
        $uninstallLink = $shell.CreateShortcut($uninstallShortcut)
        try {
            if ($uninstallLink.TargetPath -ne $uninstaller -or $uninstallLink.Arguments) {
                throw 'Unexpected uninstall shortcut target'
            }
        }
        finally { [Runtime.InteropServices.Marshal]::ReleaseComObject($uninstallLink) | Out-Null }
    }
    finally { [Runtime.InteropServices.Marshal]::ReleaseComObject($shell) | Out-Null }
    @{
        AppId = $appId; InstallLocation = $expected; StartShortcut = $shortcut
        ExecutableSha256 = $exeHash; UninstallerSha256 = $uninstallHash
        StartSha256 = $startHash; UninstallStartSha256 = $uninstallStartHash
        UninstallString = $registration.UninstallString
        QuietUninstallString = $registration.QuietUninstallString
    }
}

function Invoke-HereUpgradeFixture($Phase, $Data) {
    # Eight file roles in the verified m5-release-synthetic-kit-0d1b022.
    # Stage its legacy-library subdirectory in the evidence directory.
    $session = 'sessions/20260101_120000'
    $hashes = [ordered]@{
        'preserve.txt' = '63ffb0762c3940402be19ed666eaf8ebc85a9190514b25ce9bf1d5909ed56949'
        "$session/audio.wav" = '7afc4701245305c400922884655050eb4d3ebad16cd091c8eabfff456da58924'
        "$session/chunks.json" = '931c9cb33397d0871da1ae9800851550c42183c3c870d305dc75b014acd957fa'
        "$session/events.json" = '0be3291315a65d6884394c3fd541a69693e0b02e8e46e0830853198fc7353e46'
        "$session/segments.json" = '31f00fb3ea89e9c2e2cc8572ba962062ecfe70812bd5f070ea34fa1992b895df'
        "$session/session.json" = '4f1c2bc92005c0adf87e5f1cfbd9856bbe4bfc77630c8f144ae392579fc73ec6'
        "$session/transcript.md" = '530d96f99fec3d8c17e3ccc7c5febdccb00bddce1404b8053bfd962596454f46'
        "$session/transcript.txt" = '1a50a2ad77eb2d7ac0b9b4d4c3dbba88e2f7ac64c492d4089d59ecead7881105'
    }
    $kit = Join-Path $upgradeInputs 'legacy-library'
    foreach ($relative in $hashes.Keys) {
        $source = Join-Path $kit $relative
        if ((Get-HereUpgradeHash $source) -ne $hashes[$relative]) { throw 'Unexpected synthetic kit bytes' }
        if ($Phase -eq 'stage') {
            $destination = Join-Path $Data $relative
            Assert-HereUpgradePath $destination
            [IO.Directory]::CreateDirectory((Split-Path -Parent $destination)) | Out-Null
            [IO.File]::Copy($source, $destination, $false)
            if ((Get-HereUpgradeHash $destination) -ne $hashes[$relative]) {
                throw 'Unexpected staged fixture bytes'
            }
        }
        if ($Phase -eq 'baseline' -and (Get-HereUpgradeHash (Join-Path $Data $relative)) -ne $hashes[$relative]) {
            throw 'Unexpected baseline fixture bytes'
        }
    }
    $hashes.Keys
}

function Invoke-HereUpgradeAction($Phase, $Path) {
    $currentProfile = Read-HereUpgradeProfile
    foreach ($property in @('Sid', 'LocalAppData', 'Programs', 'NewSha256')) {
        if ($currentProfile[$property] -ne $realProfile[$property]) { throw 'Profile proof changed' }
    }
    $install = Join-Path $realProfile.LocalAppData 'Programs/here'
    $exe = Join-Path $install 'here.exe'
    Assert-HereUpgradePath $Path
    Assert-HereUpgradePath $install
    switch -Wildcard ($Phase) {
        'install-*' {
            $expectedHash = $realProfile.NewSha256
            $version = '1.0.0'
            if ($Phase -eq 'install-old') {
                $expectedHash = $originalSetupSha
                $version = '0.2.0'
                foreach ($destination in @($install, (Join-Path $realProfile.LocalAppData 'here'),
                    (Join-Path $realProfile.Programs 'here'))) {
                    Assert-HereUpgradePath $destination
                    if (Test-Path -LiteralPath $destination) { throw 'Existing destination' }
                }
            }
            else {
                $dataRoot = Join-Path $realProfile.LocalAppData 'here'
                foreach ($relative in @('settings.json', '.env')) {
                    $candidatePath = Join-Path $dataRoot $relative
                    Assert-HereUpgradePath $candidatePath
                    if (Test-Path -LiteralPath $candidatePath) { throw 'Unexpected data-root override or dotenv' }
                }
            }
            $null = Read-HereUpgradeInstallation
            if ((Get-HereUpgradeHash $Path) -ne $expectedHash -or
                (Get-Process -Name 'here' -ErrorAction SilentlyContinue)) {
                throw 'Setup changed or Here still running'
            }
            $arguments = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CURRENTUSER',
                ('/DIR="' + $install + '"'), '/GROUP=here')
            $setup = Start-Process -FilePath $Path -ArgumentList $arguments -WorkingDirectory $upgradeInputs -PassThru
            try {
                if (!$setup.WaitForExit(120000)) {
                    throw [TimeoutException]::new('Setup may still be active')
                }
                if ($setup.ExitCode -ne 0) { throw 'Setup did not complete successfully' }
            }
            finally { $setup.Dispose() }
            $realState.RequiredVersion = $version
        }
        'start-*' {
            $registration = Read-HereUpgradeInstallation
            if ($Path -ne $registration.StartShortcut -or
                (Get-Process -Name 'here' -ErrorAction SilentlyContinue)) {
                throw 'Unexpected shortcut or running instance'
            }
            Start-Process -FilePath $Path -WorkingDirectory $upgradeInputs
            $deadline = [DateTime]::UtcNow.AddSeconds(30)
            do {
                $gui = Get-Process -Name 'here' -ErrorAction SilentlyContinue |
                    Where-Object {
                        $_.Path -eq $exe -and $_.MainWindowHandle -ne [IntPtr]::Zero -and
                        $_.MainWindowTitle -ceq 'here'
                    } |
                    Select-Object -First 1
                if ($gui) {
                    $realState.Gui = $gui
                    return
                }
                Start-Sleep -Milliseconds 100
            } while ([DateTime]::UtcNow -lt $deadline)
            throw 'Expected application window did not appear'
        }
        'exit-*' {
            $gui = $realState.Gui
            try {
                if (!$gui -or $gui.HasExited) { throw 'Application already exited' }
                $null = Read-Host 'Choose Salir in the installed Here window, then press Enter'
                if (!$gui.WaitForExit(30000) -or $gui.ExitCode -ne 0 -or
                    (Get-Process -Name 'here' -ErrorAction SilentlyContinue)) {
                    throw 'Installed application did not exit cleanly'
                }
            }
            finally {
                if ($gui) { $gui.Dispose() }
                $realState.Gui = $null
            }
        }
        default { throw 'Unknown upgrade phase' }
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    $ErrorActionPreference = 'Stop'
    if (!$OldInstaller -or !$NewInstaller -or !$EvidenceDirectory) {
        throw 'Supply OldInstaller, NewInstaller and EvidenceDirectory.'
    }
    $originalSetupSha = '7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943'
    try {
        $upgradeInputs = [IO.Path]::GetFullPath($EvidenceDirectory, $PWD.ProviderPath)
    }
    catch { throw 'Upgrade profile receipt invalid.' }
    $realProfile = Read-HereUpgradeProfile
    $realState = @{ RequiredVersion = $null; Gui = $null }
    Invoke-HereWindowsUpgrade -OldInstaller $OldInstaller -NewInstaller $NewInstaller `
        -EvidenceDirectory $upgradeInputs -ReadProfile { $realProfile } `
        -ReadInstallerPins { @{ OldSha256 = $originalSetupSha; NewSha256 = $realProfile.NewSha256 } } `
        -ReadInstallation { Read-HereUpgradeInstallation } `
        -InvokeAction { param($Phase, $Path) Invoke-HereUpgradeAction $Phase $Path } `
        -PrepareFixture { param($Phase, $Data) Invoke-HereUpgradeFixture $Phase $Data }
}
