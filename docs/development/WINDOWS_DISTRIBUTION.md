# Building and verifying the Windows delivery

Here targets Windows 11 x64. The installer and onedir bundle include Python.
The release version comes from `[project].version` in `pyproject.toml`. The same
version identifies the selected wheel and its installed metadata, the installer
and its Inno AppVersion, the onedir ZIP, the notices, the workflow upload and
the smoke reports. About shows the installed version and bundled provenance.

M5 C targets 1.0.0. These instructions describe the release protocol. At the
`f30e87a` checkpoint the real workflow version step passed one synthetic
version test with 7.8.9 (level 2). The preliminary T4 package at `19f5dbc`
verified the installed wheel smoke, frozen FTS5 and Qt Multimedia probes, and
external notice byte equality (level 2).
[Preliminary T4 package](https://github.com/srodriguez-lefebre/here/actions/runs/46708881414/artifacts/15522955307)

The exact 1.0.0 delivery artifact and clean Windows receipts are pending.
The accepted M5 B 0.5.0 package has its own level-2 evidence, including
the stable-AppId lifecycle, native SQLite v2 and fallback.
[M5 B package](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)

## Build from a locked checkout

Run PowerShell 7 from the repository root. Use a fresh checkout of the source
you intend to deliver.

```powershell
uv python install 3.13.15
$releaseVersion = uv version --short --frozen
if ($LASTEXITCODE -ne 0 -or @($releaseVersion).Count -ne 1 -or $releaseVersion -notmatch '^\d+\.\d+\.\d+$') {
    throw 'Expected one Windows release version from pyproject.toml'
}
./scripts/build_windows.ps1 -Python (uv python find --managed-python 3.13.15)
```

The build exports the frozen runtime and build groups with hashes, installs
their wheels into `build/windows/venv`, then builds and installs the single
matching Here wheel noneditable. Verify that the installed version matches
the project and that imports resolve to that environment's `site-packages`
without an editable finder. PyInstaller 6.22.3 uses the locked hooks and tool
dependencies and resolves DLLs in the isolated build environment and Windows
system directories. The build checks the Inno Setup 6.7.0 download against its
pinned SHA-256 and valid Pyrsys B.V. signature. To use a verified compiler
already on disk, supply `-CompilerPath C:/path/to/ISCC.exe`. Application
signing requires a configured certificate.

## Run the frozen and installer smoke

Use a disposable current-user profile with no conflicting installation or
Start group for the delivered stable-AppId installer.

```powershell
$releaseInstaller = "./dist/windows/here-$releaseVersion-windows-x64-setup.exe"
./scripts/smoke_windows.ps1 -BundlePath ./dist/windows/here `
  -InstallerPath $releaseInstaller -ExpectedVersion $releaseVersion
```

The installer uses the stable AppId, current-user program path and Start
entries with `PrivilegesRequired=lowest`. It leaves startup settings alone.
`AppMutex` and `CloseApplications=no` keep a running app from being replaced.
Exit through **Salir** before installing an update so a running capture can
stop and save.

For a local lifecycle check alongside an existing installation, build a
clearly labeled variant with `-TestAppId <new-guid>` and
`-TestGroup 'here acceptance test'`. Pass that same GUID with `-AppId` and
group with `-Group` to the smoke. Keep the variant outputs and receipt tied
to that build. Use the delivered stable AppId on an isolated host or profile
for the exact-candidate receipt.

The smoke refuses pre-existing registrations or Start groups, owns a unique
program directory and synthetic data root, and launches from outside the
checkout with credentials unset. It checks both frozen entries, compares
installed payload hashes, starts the actual shortcut, verifies the refusal
to replace a running instance, closes the idle GUI, reinstalls and uninstalls.
Verify that the synthetic canary survives. The R99 idle-close automation uses
initialized synthetic preferences in isolated LOCALAPPDATA, with tray and login
startup disabled. Keep first-run acceptance on a fresh profile.

The frozen GUI and CLI `--smoke-check REPORT_PATH` must report the expected
version, `checks.fts5_available` and `checks.multimedia_loadable`. Exercise
an FTS5 virtual table and query in disposable SQLite, and load Qt Multimedia
through the frozen runtime and initialize its player without media output.
Use only synthetic inputs and keep devices, recordings, provider connections
and existing user sessions and preferences unopened. Retain native search
v2 and canonical fallback coverage. Check the shipped DLL's provenance and
parity separately, and audit the retained multimedia binaries and plugins
with a justification for each. The installed seek observation belongs to
the clean-machine protocol.

## Verify and pin the delivery

Run the complete Windows CI suite and the package workflow at the reviewed
source SHA. Keep the noneditable wheel smoke in its own workflow step and
JUnit receipt (`dist/windows/evidence/wheel-smoke.xml`). Set
`HERE_WHEEL_PYTHON` to `build/windows/venv/Scripts/python.exe` and exercise both
GUI and CLI cases of
`tests/test_distribution_smoke.py::test_wheel_smoke_opens_isolated_desktop_and_reaps_helper`.
Run the tests offscreen with a synthetic key and leave `TRANSCRIPTIONS_DIR`
unset for the full suite. Record wheel, SQLite, multimedia inventory and
frozen installer results with their respective receipts. Report the actual
runner OS. [Windows package workflow](https://github.com/srodriguez-lefebre/here/actions/workflows/windows-package.yml)

1. Record the workflow run, job, artifact ID and checkout SHA. Match
   `source_commit` in build provenance to the actual build checkout in the
   job log. Retain the downloaded artifact and verify its archive digest
   against GitHub's digest.
2. Verify the installer, onedir ZIP, wheel, native inventory,
   `build-provenance.json`, `compiler-provenance.json` and external
   `THIRD_PARTY_NOTICES.md` against `SHA256SUMS.txt`. Record their individual
   SHA-256 values and the manifest's own SHA-256 in the release evidence.
   Keep the manifest hash in the evidence and the hosted archive digest in
   its own field.
3. Match external build provenance to the bundled copy, including the
   release version, source commit, wheel filename and hash, and lock hash.
   Verify compiler provenance against the toolchain used and the inventory
   against the extracted onedir payload. The native inventory omits its own
   embedded copy to avoid a circular hash.
4. Compare the external `THIRD_PARTY_NOTICES.md` byte for byte with
   `here/_internal/notices/THIRD_PARTY_NOTICES.md` in the onedir payload.
   Full license and copyright texts stay under `here/_internal/notices`.
   Keep unknown binary dependency versions recorded as unknown and label
   candidate source versions as notice provenance.
5. Pin the resulting installer and ZIP hashes. Use those exact bytes for
   acceptance and delivery. Record the build checkout SHA separately from
   the product merge SHA and any later documentation commits.

## Update manually

Use **Acerca de** to check the installed version, build commit, date and tool
versions. Release preparation checks the official channel from
`[project.urls]`. When a verified installer is published there, use that
channel. Otherwise obtain the pinned installer and `SHA256SUMS.txt` through
the manual delivery route. Compare the installer SHA-256 with the manifest,
exit Here through **Salir**, then run the installer under the same Windows
account. Open Here from Start and verify the new version in About. An update
preserves the default `%LOCALAPPDATA%\here` and configured library. Uninstall
preserves the library. Updates are initiated by the user.

## Record Windows acceptance

Bind each receipt to its date, fixture, exact source and installer SHA-256,
actual Windows edition and observed outcome. For shared evidence use a
sanitized machine label and synthetic fixture identifiers. Keep hostnames,
usernames, private paths, credentials and personal desktop content out of
shared logs and screenshots. Record stable AppId and Start checks as
booleans without user paths. Store raw diagnostic logs locally with restricted
access. Record results and limits in
[M5 release evidence](M5_RELEASE_EVIDENCE.json) and the
[acceptance matrix](ACCEPTANCE.md).

- **Exact candidate, level 2.** Record the hosted stable-AppId lifecycle and
  frozen probes against the audited artifact, with the wheel and native
  evidence cited individually. Keep the local test-variant result and the
  installed dotenv selection control (R94/R96) in their own receipts.
- **Clean Windows 11, level 3 when observed.** Start from a disposable profile
  with no seeded Here preferences or credentials. Install to the normal
  per-user location, launch from **Inicio**, confirm first-run settings and
  exit through **Salir**. Record About, credential-free Library search, WAV
  seek and an explicit local question. Run export and import on synthetic
  data, and capture sanitized light and dark screenshots. Give short capture
  from both default sources, R19 opt-in provider runs, uninstall preservation
  and each explicit Settings deletion check the receipts specified in the
  [release plan](M5_RELEASE_PLAN.md).
- **Original 0.2.0 → 1.0.0 upgrade, level 3 when observed.** Use a separate
  disposable profile and the original 0.2.0 setup from run `37153737648`,
  artifact `11284653479`. Verify its setup SHA-256
  `7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943`
  against the original manifest. Use `scripts/upgrade_windows.ps1` with
  `-OldInstaller`, `-NewInstaller` and `-EvidenceDirectory`. The release
  operator stages `upgrade-inputs.json` in that directory while signed in
  to the clean disposable standard-user account. Use exactly seven keys.
  Set `version` to the integer `1` and `purpose` to
  `here-clean-windows-upgrade`. Set `sid` to the account's Windows SID,
  `profile_directory` to its full Windows profile path, `local_app_data`
  and `programs` to its Local Application Data and Start Menu Programs
  known-folder paths, and `new_installer_sha256` to the pinned candidate
  installer SHA-256 from the verified delivery manifest. The harness checks
  the receipt against the current Windows identity and known folders and
  verifies both installer hashes. The local receipt supplies the ownership
  proof without machine authorization registry edits. Keep it private and
  share the sanitized `upgrade.json` result with the supporting receipts.
  The synthetic guard focus at `23e1746` recorded 23 passes and two symlink
  skips in 12.10 seconds (`m5-c-upgrade-profile-green-23e1746`, level 2).
  Install and launch 0.2.0 under the stable
  AppId, seed a compatible synthetic M1 session and canary, and record file
  hashes and any existing catalog/schema. Exit through **Salir** and install
  the pinned 1.0.0 over 0.2.0 under the same account and data root. Verify
  preservation, legacy opening or import, search and seek. Where a prior
  catalog exists, verify the managed backup and resulting schema. For a
  file-only baseline, record the observed initialization and keep the
  separate prior-schema backup control and any criterion 17 gap visible.
  If the original is unavailable or fails verification, record the exact
  upgrade as blocked. A reconstruction has its own source and hash.
  [Original M1 package](https://github.com/srodriguez-lefebre/here/actions/runs/37153737648/artifacts/11284653479)

R5 records the two-hour capture and resource measurement as **omitted by user
instruction**. The original 0.2.0 upgrade and clean Windows 11 certification
remain pending until the exact candidate has been tested.
