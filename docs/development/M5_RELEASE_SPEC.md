# M5 release and acceptance specification

Status: R14 documentation handoff on the accepted M5 A/B product. The
preparation started from the merged M4 base
`ad110ccf8424bce9fceca25b518ab3388c738999` (0.5.0). M5 C implementation
waits for review and merge of these documents under R14 and root dispatch
on that exact documentation merge under CLAUDE §11.
`PRODUCT_DESIGN.md` §7–9 governs the design under ruling 3.
`../MILESTONE_5_PLAN.md` defines criteria 14–20.

## Intent

Ship version 1.0.0 as an installable Windows 11 x64 application containing
M2 through M5, prove it on the clean machine the user makes available, upgrade
the real 0.2.0 installation while preserving its data, and complete the product
acceptance matrix with the two-hour run recorded as omitted under R5.

## Inherited evidence and dependencies

- The selected original M1 package is Windows run `37153737648`, artifact
  `11284653479`. Its downloaded archive SHA-256
  `db78554b5205ff2f147d4ad87726f7ea889c089a04a072ddd2599d38fe3770f2`
  matches GitHub's artifact digest. The extracted `here-0.2.0-windows-x64-setup.exe`
  SHA-256 `7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943`
  matches this archive's `SHA256SUMS.txt`. The embedded build provenance
  and job checkout log both name `81f749a7398ef4b2c10eaed4ec106563b1380bb4`
  (PR head `4097ef7`). The installer still awaits the clean Windows run.
  [Original M1 Windows artifact](https://github.com/srodriguez-lefebre/here/actions/runs/37153737648/artifacts/11284653479)
- The later 0.2.0 Windows run `42102224714`, artifact `13450512413`, has a
  verified archive SHA-256 matching GitHub's digest
  `ac09b665a0f3a25cba39f1e4d55197dc07822c975c3a8ea89a10181a7a73faf1`.
  Its setup SHA-256
  `774a8e1a66e39a2dd3add489c3067c3c74aa6d856d992b4b0011110b4ca7e006`
  matches its own manifest and the earlier local setup. The local checksum
  manifest and build provenance also match the hosted files by SHA-256.
  The embedded provenance and job checkout both name
  `d3c4f921d1664c42152212609e7e7792a4c80bb7` (PR head `2f25a0d`).
  [Later 0.2.0 Windows artifact](https://github.com/srodriguez-lefebre/here/actions/runs/42102224714/artifacts/13450512413)
- M4 B merged in #34 at `ad110cc`, with reviewed package source
  `d852d967c1ea18a9f901751b55329181a2691b29`. Windows package run `46476864901`,
  artifact `15405767152`, passed audited Qt Multimedia inventory, shipped
  SQLite v2 with native and canonical fallback checks, and the automated
  stable-AppId installer lifecycle on the hosted runner. This is level 2
  for 0.5.0. Clean Windows 11 hardware and the real upgrade remain pending.
  [0.5.0 Windows artifact](https://github.com/srodriguez-lefebre/here/actions/runs/46476864901/artifacts/15405767152)
- M5 A merged in #36 at `a417059`. Its hosted Windows package and stable-AppId
  lifecycle passed at level 2, including synthetic data preservation. Carry
  forward the fixed user settings and active root (R86), dotenv selection
  (R87/R94/R96) and verified selected-meeting deletion (R88/R91/R95).
  [M5 A package](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210)
- M5 B's contract merged in #37 at `9f0cfd8`. Product PR #38 merged at
  `2026-12-01T17:14:44Z` in `b4f07a531ba01068c4e7bececd5f87b4d18060a4`.
  Its second parent, the reviewed build checkout, is
  `05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f`. Both have tree
  `da6d3fbda9e3e49776654bf01f3e1146de73ae42`.
  `m5_b_group_independent_sol` gave GO on that head. R64 applied.
  The focused level-2 predecessor `064f528` recorded 27 passes and one skip.
  Final Windows CI `46697090181`, job `142819974905`, passed 2,340 cases
  and skipped 106 in 1,052.83 seconds, including both volumes, portable
  history and all four startup scenarios. R101 and R102 adjust the
  automated fixtures. Keep the installed R99 smoke and the clean-machine
  visual and first-run checks.
  [M5 B handoff contract](https://github.com/srodriguez-lefebre/here/pull/37)
  [M5 B product merge](https://github.com/srodriguez-lefebre/here/pull/38)
  [Exact Windows CI](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- The exact-head Windows package passed in run `46697090102`, job
  `142819974447`. Artifact `15514663107` has archive SHA-256
  `ddc05eb163afc3d78e78ec5fa048798b3c73146c330795e993319294e390d17a`.
  The 0.5.0 setup SHA-256 is
  `3d52edd305ac24fc18154e7e71c068f78f489133f39ec1268f6e458588569cf1`,
  and the onedir ZIP SHA-256 is
  `a1906e11eb284d827a033e2adb4c5b5970f838f261c5b3d5e633f4ecaea2ee2f`.
  This is level-2 package evidence for the merged A/B comparison. M5 C
  still needs its exact 1.0.0 candidate and observed clean-machine results.
  R89 keeps an imported answer's original question, citations and
  dependencies together and outside query-cache reuse.
  [Exact Windows package job](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/job/142819974447)
  [Verified package artifact](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)

## Decisions

### Build pipeline

Keep PyInstaller onedir (`packaging/windows.spec`), per-user Inno Setup
(`packaging/installer.iss`), `scripts/build_windows.ps1`,
`scripts/smoke_windows.ps1` and `.github/workflows/windows-package.yml`.

- The frozen bundle already retains `PySide6.QtMultimedia` and the playback
  plugin set. Keep the audit and justification for those binaries. Verify
  actual QtMultimedia loadability in the packaged smoke and seek separately
  on the installed clean-machine app.
- The current frozen `--smoke-check` proves native search v2 on a disposable
  database. Add the explicit FTS5 and QtMultimedia probes
  (`checks.fts5_available`, `checks.multimedia_loadable`) while keeping native
  v2 and its fallback coverage. The probes use isolated synthetic inputs and
  leave devices, recordings, provider connections and user sessions unopened.
- Derive build-time version from `pyproject.toml` for wheel selection,
  installed version assertions, Inno AppVersion, notice and ZIP names, and
  the workflow's installer path and artifact name. The 0.5.0 inputs still
  contain version literals, and `installer.iss` still defaults to 0.4.0 while
  the build passes 0.5.0. Historical baseline filenames retain their version.
- Keep the stable AppId, current-user program root and Start entries,
  `PrivilegesRequired=lowest`, `AppMutex`, `CloseApplications=no` and
  `RestartApplications=no`. The installer keeps startup unchanged and
  refuses to replace an active instance. The user exits through `Salir`.
- Keep the locked wheel and build groups, verified Inno compiler, isolated
  DLL lookup, audited notices, native inventory, native toolchain and build
  provenance, and external `SHA256SUMS.txt`. The release authority serializes
  version, lockfile, native toolchain and packaging edits after A/B, and
  verifies the exact candidate. The application remains unsigned without a
  publication certificate.

### About screen and update procedure

`Acerca de` shows version and build provenance from the bundle, including source
commit, build date and tool versions. Resolve the official channel from
`[project.urls]` as part of release preparation. If the channel lacks a verified
published installer, describe the manual install procedure in the UI. Application
startup and About do not fetch, download or execute an update.

### Upgrade and data preservation

Install 1.0.0 over the original 0.2.0 stable-AppId installation under the same
disposable Windows account. Preserve the default `%LOCALAPPDATA%\here` and any
configured data root, including the real M1-format synthetic session artifacts.
Record the observed pre-upgrade catalog state. Legacy files alone do not provide
a SQLite database to back up. Show the supported legacy opening or import path
on 1.0.0 and record actual migration and managed backup evidence when a prior
catalog exists. The PLAN covers the separate backup control and how to record
an evidence gap against criterion 17.

Uninstall must retain user data and has its own acceptance receipt. For selected
meeting deletion under R88/R91/R95, move a synthetic library A → B → C and cold
restart on C. Confirm **Eliminar reunión** in Settings. Verify cleanup of the
selected meeting and its managed derivatives in active C and retained B and A.
R95 includes the original audio and transcript that Here created in
`sessions` wherever both the managed root and the material's ownership are
verified. Verify preservation of original imported material, the three roots,
an unrelated meeting, external controls and the R87 dotenv source. Identify
each copy awaiting ownership proof or verified cleanup in the sanitized
receipt. Keep the result pending and the selected meeting suppressed in C
while any registered copy remains pending.

Under R93, confirmed **Borrar mis datos** deletes the active library and all
its verified managed copies. Credentials and unrelated or external files
survive. Use a separate disposable A → B → C run for Task 5 and record
ownership and cleanup for each root. Unverified ownership gives no permission
to delete. The clean-machine result remains open. Rebind both deletion
actions after A/B and before the clean-machine run.

### Acceptance matrix and accessibility

`ACCEPTANCE.md` names each run, its exact source/artifacts and the level actually
observed. The local full suite supplies level 1. Focused synthetic probes and
hosted automated checks supply level 2 at their exact heads. Clean Windows 11
installation, short real-device capture and playback, upgrade and data lifecycle
can supply level 3 with a clean-machine receipt for each observed result.
Under R99 the hosted idle-close smoke starts with synthetic R86 preferences
already initialized in an isolated profile, with tray and login startup
disabled. The clean-machine first-run receipt must show launch from Inicio
with no seeded preferences, confirmation of the first-run settings and
subsequent safe exit.

For portable citations after R92 reconstruction in a moved library, R100
binds the active directory to the verified move destination. If SQLite
identity changed and the former portable publication journal is absent,
read-only playback requires the complete sealed import group, exact restored
catalog source, exact audio-link receipt and verified move history for the
cited meeting. If a native revision reuses portable audio, verify the
exact link in that cited revision's own receipt as well as the portable
owner's receipt and asset registration. Open the WAV in the active root
and keep the former origin outside file operations. R95/R97 custody and
deletion rules still apply.

Use a separate level-2 control on the exact installed Windows build for
R94 and R96. If the verified repository fallback was the only implicit
development source (R94), or a historical dotenv path has no verifiable
provenance (R96), installed startup uses the fixed user
`%LOCALAPPDATA%\here\.env`. With that file
absent and no process credential, the credential is absent. An explicit
`HERE_ENV_FILE` can select the former synthetic dotenv and keeps priority.
A verified prior user source keeps R87 continuity. In the historical
settings case, verify startup leaves `settings.json` byte-identical and
does not inspect the former library. Use synthetic settings and files in
an isolated profile and record source selection and credential presence
without recording values. Clean-machine level 3 has its own receipt.

Run first launch, Library search, WAV seek and an explicit local-mode question
with credentials unset. The default recording path reviewed at `b5e95da` requires
a provider key before opening capture and submits audio for live transcription
after the explicit **Nueva grabación** action. Use the named installed capture
run in the PLAN for both default sources and synthetic audio. If the candidate
changes that guard, verify its actual behavior on the exact installed candidate.

When the credential is required, mark the installed synthetic-audio harness as
an R19 opt-in provider smoke. Only that harness may read `HERE_PROVIDER_SMOKE_KEY`
for the audio run and supply it in memory to the dedicated installed process.
Run it separately from the credential-free product flow and the R19 synthetic-text
Responses smoke. Give each provider run its own receipt with the run date and
evidence level. Record model, usage and cost only as reported by the provider.
Leave unreported fields absent or null. Keep the key out of persistent storage
and evidence. Level 3 for installed capture requires an observed clean-machine
result. The text smoke certifies its own provider path. R5's two-hour capture
and resource measurement remain omitted.

Test keyboard traversal, accessible names, visible focus and token contrast for
first run, settings, library, detail, ask and about using Qt offscreen. Capture
sanitized light and dark screenshots of those screens on the clean machine.

## Acceptance

- The locked build produces the 1.0.0 installer, onedir ZIP, noneditable wheel,
  inventory, provenance and `SHA256SUMS.txt` with version derived from the project.
- Packaged `--smoke-check` proves FTS5 and QtMultimedia, with no devices opened,
  recording, provider calls or reads of existing sessions. Audited multimedia
  binaries have a justification and inherited native v2 and fallback checks pass.
- The delivered stable-AppId installer passes the lifecycle smoke. Install,
  launch from Start, compare payload hashes, refuse active replacement, close
  idle, reinstall and uninstall while retaining synthetic data.
- On clean Windows 11, the installed app records both default sources, supports
  search and WAV seek, and answers a question in local mode. Export and import
  exercise the accepted M5 B composition.
- Upgrade the real 0.2.0 installer and its synthetic data to 1.0.0, verify
  preservation, backup/migration evidence, startup, search and playback. A
  separate uninstall observation verifies preservation. Separate deletion runs
  verify selected-meeting cleanup (R88/R91/R95) and the full library cleanup
  authorized by **Borrar mis datos** (R93).
- About shows exact version and provenance and a verified channel link or manual
  instructions. Accessibility and visual inspections have receipts.
- The complete Windows CI and package workflows pass at the release head.
  `ACCEPTANCE.md` names the source and run for every row and records R5 as omitted.

## Boundaries

The release keeps manual updates, per-user installation and the existing privacy
and data ownership rules. Public release publication belongs to the user. The
clean machine is requested at the gate described in the PLAN. This preparation
does not execute installation, capture, test, build, smoke or provider operations.

## Technical references

- [Windows delivery pipeline](WINDOWS_DISTRIBUTION.md)
- [M1 distribution audit](M1_DISTRIBUTION_EVIDENCE.json)
- [Acceptance evidence and limits](ACCEPTANCE.md)
