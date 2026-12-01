# M5 release and acceptance implementation plan

> Read `CLAUDE.md` first. Work task by task with RED/GREEN, self-review and
> independent review. Root owns submission, exact-head Windows gates and
> guarded merge. Apply R64 to pending PRs.
> This R14 handoff records the accepted A/B product and exact receipts.
> Root submits the documents for review and merge under R14, then pins
> the documentation merge as the base for dispatching M5 C.

**Goal** Deliver an installable 1.0.0 candidate with audited multimedia and FTS5,
About, the real 0.2.0 upgrade path and the Windows acceptance matrix.

**Inputs** [Release spec](M5_RELEASE_SPEC.md) ·
[Milestone criteria 14–20](../MILESTONE_5_PLAN.md) ·
[Windows packaging](WINDOWS_DISTRIBUTION.md)

## Gates and inherited checks

- M5 A #36 merged at `a417059`. B's contract #37 merged at `9f0cfd8` and
  B product #38 at `b4f07a5`. The reviewed head `05ed02b` and the merge
  share the same tree. Use the hosted CI and package receipts in the
  [SPEC](M5_RELEASE_SPEC.md#inherited-evidence-and-dependencies) as the A/B
  baseline. Carry forward Settings, data-root, dotenv and deletion behavior
  (R88/R91/R95, R93), verified portability and preservation, and citation
  authority (R89/R100). Preserve the installed smoke and visual inspection
  alongside the four startup and portable-history fixture controls under
  R101 and R102. Root serializes schema, version, lockfile and toolchain work.
- Retain the exact M4 B package as an earlier 0.5.0 comparison. Its hosted run
  `46476864901` at `d852d96` passed native SQLite v2 and fallback, Qt Multimedia
  inventory and automated installer lifecycle checks at level 2. Installed
  playback and real hardware capture on clean Windows 11 remain separate.
- Current source still hardcodes version in the build, notice/ZIP and workflow
  inputs. The installer default still differs from its build override. The
  current smoke report covers native v2, with the dedicated FTS5 and loadable
  QtMultimedia checks planned here. These are static observations rather than
  results of a 1.0.0 build.
- Keep the same stable AppId and active replacement refusal. Preserve
  `PrivilegesRequired=lowest`, per-user Start registration and no installer
  automatic startup. Test variants use a separate AppId and Start group.
- Use synthetic data only. Keep paths, credentials and logs with personal
  content outside shared evidence. Retain R5's two-hour row as omitted.

## Ownership for dispatch

Assign a RED author, GREEN author, independent exact-head reviewer and
evidence owner for each front. Root records one writer per file and confirms
the exact base and Windows window at dispatch.

| Front | Proposed branch | File handoff |
| --- | --- | --- |
| T4 distribution and About, release chat C | `codex/m5-release-t4` | Build, notices, Inno, PyInstaller, distribution and smoke files below, plus `src/ui/about.py` and `src/ui/main_window.py`. Hand the pinned candidate and delivery receipts to T5. |
| T5 R93 and accessibility, Settings chat A | `codex/m5-release-t5-settings` | `src/ui/settings.py`, `src/ui/contract.py`, `src/ui/app.py`, the guarded path in `src/application/migration.py` and focused Qt/application tests. Reuse the verified A/B authorities and inventory. |
| T5 upgrade, portability chat B | `codex/m5-release-t5-upgrade` | `scripts/upgrade_windows.ps1` and its dedicated RED. Reuse the verified 0.2.0 inputs and keep the existing fresh-install collision guard. |
| Delivery evidence, chat D | `codex/m5-release-evidence` | `ACCEPTANCE.md`, `DELIVERY.md` and `M5_RELEASE_EVIDENCE.json`. Root assigns the shared release documentation after the measured handoffs. |

Root retains `pyproject.toml`, `uv.lock`, `.github/workflows/windows-package.yml`,
the 1.0.0 bump, toolchain and PR gates, `STATUS.md` and merge annotations.
Shared changes outside a front's ownership require a serialized handoff.

## Review focus

- Derivation of the same version through the noneditable wheel, installer,
  archive, notices, workflow, smoke report and About. Locks and checksums must
  describe the actual artifact.
- QtMultimedia load from the frozen app and real seek on Windows 11. Preserve
  the audited native-search and canonical fallback proofs.
- Original 0.2.0 provenance, pre-upgrade state, integrity, legacy data
  preservation and valid migration backup evidence.
- Separate execution and receipts for uninstall preservation, R88/R91/R95
  selected-meeting deletion and R93 whole-library deletion.

### Task 4 — Build, installer, probes and About

Files include `packaging/windows.spec`, `packaging/installer.iss`,
`scripts/build_windows.ps1`, `scripts/smoke_windows.ps1`,
`scripts/windows_notices.py`, `.github/workflows/windows-package.yml`,
`src/distribution.py`, `src/ui/about.py`, `src/ui/main_window.py` and the
distribution, version propagation and About tests. Root owns the workflow
and version inputs. The Windows distribution guide follows the evidence handoff.

- [ ] Write a version-propagation RED using a synthetic project version different
  from the baseline release, in an isolated test fixture. Derive it from
  `[project].version` in `pyproject.toml` and exercise the same inputs used
  to select exactly one wheel and check its installed metadata
  (`$taskWheels` and the isolated Python assertion in `build_windows.ps1`),
  pass Inno `/DAppVersion` and resolve `AppVersion` and
  `OutputBaseFilename` in `installer.iss`. Check the notice heading and ZIP
  name (`prepare()` and `checksums()` in `windows_notices.py`), and the
  installer path and upload name in the Windows package workflow. The smoke
  report must agree with that version. The baseline repeats `0.5.0` at these
  build and naming boundaries and Inno defaults to `0.4.0`. Preserve intentional
  references to 0.2.0 in upgrade fixtures and provenance.
- [ ] Add frozen `--smoke-check` coverage for `checks.fts5_available` and
  `checks.multimedia_loadable` and assert the reported package version for
  both GUI and CLI. `packaging/windows.spec` already copies distribution
  metadata and retains the Qt Multimedia module and playback plugins.
  `smoke_check()` already reports the metadata version and proves native v2.
  `Check-Bundle()` already checks the frozen no-key, no-device and native v2
  outcomes off-repo, installed and reinstalled. Extend those checks to require
  the expected version and the new probes. Retain the hosted DLL provenance,
  native v2 parity and canonical fallback tests, and the existing Qt Multimedia
  inventory test. The latter checks file presence and the inventory. Measure
  loadability in the frozen executables, audit any new binary and keep installed
  seek for Task 5.
- [ ] Test and implement `Acerca de` using the installed package version and
  the bundled build provenance. Verify source commit, build date and tool
  versions in the display. The baseline has no About entry, no build-date
  field in `audit()` and no `[project.urls]`. Verify the published channel
  during release prep or show the manual install route. Keep automatic
  update, application signing and publication out of the release work unless
  separately authorized.
- [ ] Under root's serial version/toolchain handoff, set 1.0.0 and build from a
  fresh locked environment. Record managed CPython 3.13.15, uv, locked
  PyInstaller 6.22.3, verified Inno Setup 6.7.0 and pinned native compiler
  inputs. Verify that isolated Python imports the sole installed wheel via
  `site-packages`, reports the expected distribution version and has no
  editable finder. Set `HERE_WHEEL_PYTHON` to that interpreter for both
  parametrizations of
  `tests/test_distribution_smoke.py::test_wheel_smoke_opens_isolated_desktop_and_reaps_helper`.
  The current package workflow does not run that node. Keep its actual
  outcome separate from the frozen smoke receipts.
- [ ] Verify delivery provenance and checksums. Bind `source_commit` to
  `git rev-parse HEAD` at build time. The current package workflow explicitly
  checks out the PR head SHA on pull requests and `github.sha` otherwise.
  Record the checkout SHA alongside the run and artifact IDs. Compare the
  external and bundled `build-provenance.json`, including release version,
  wheel filename/hash and lock hash. Check the inventory against the onedir
  payload and shipped provenance, and verify `compiler-provenance.json`
  against the compiler used. Include `THIRD_PARTY_NOTICES.md` as a directly
  accessible file in the uploaded artifact. Check it byte-for-byte against
  the notice shipped at `_internal/notices/THIRD_PARTY_NOTICES.md` in the
  onedir bundle. Include that external copy in `SHA256SUMS.txt` and verify
  it, the wheel, ZIP, installer, inventory and both provenance files against
  the manifest. After the build, record the SHA-256 of each of those files
  and of `SHA256SUMS.txt` itself in the delivery evidence under
  `docs/development/`. Keep the manifest's own hash in the evidence only.
  Record the hosted artifact digest separately. Run the owned test-variant
  smoke before the delivered stable-AppId lifecycle on an isolated host/profile.
- [ ] Measure installed dotenv selection (R94/R96) in a separate level-2
  run on the exact Windows package. Use a disposable current-user profile
  or checkpoint and synthetic fixed `settings.json`, an owned active
  library and distinct synthetic user and development dotenv files. Clear
  inherited `OPENAI_API_KEY`, `HERE_DATA_DIR` and `TRANSCRIPTIONS_DIR`.
  Keep `HERE_ENV_FILE` unset
  for the implicit cases. Exercise both a verified development-only
  repository fallback and a historical path-only setting without verifiable
  provenance. With the fixed user `.env` present, verify its selection. With
  it absent, verify the credential is absent. For the explicit case, restore
  the distinct fixed user `.env`, set `HERE_ENV_FILE` to the former synthetic
  dotenv and verify it wins with both files present.
  Keep a verified prior implicit user source as the R87 control.
  Guard or monitor access to the disposable former library and require no
  inspection for the history cases. Compare the fixed `settings.json`
  bytes before and after startup. Record candidate and package identifiers,
  case outcomes and credential presence without values, file contents or
  personal paths. Observe the installed launch locally without a provider
  call. The frozen `--smoke-check` uses its own isolated settings. Keep this receipt
  separate from the level-3 clean-machine protocol below.
- [ ] Run the focused and full Windows suite, collect evidence and submit
  the independently reviewed task commit.

### Task 5 — Upgrade, clean-machine acceptance, accessibility and evidence

Files include the planned `scripts/upgrade_windows.ps1`,
`docs/development/ACCEPTANCE.md`, `docs/development/M5_RELEASE_EVIDENCE.json`,
`docs/MILESTONE_5_PLAN.md`, `docs/development/WINDOWS_DISTRIBUTION.md`, the
accepted Settings deletion surface and the Qt accessibility tests.

- [ ] Implement `upgrade_windows.ps1 -OldInstaller PATH -NewInstaller PATH
  -EvidenceDirectory PATH` with owned-profile preflight and separate
  preservation checks. Reuse the lifecycle smoke's refusal, registration
  and canary practices. The smoke's initial collision refusal is for fresh
  install and must not be disabled to test the intentional over-install.
  Keep ownership checks around both installers.
- [ ] RED for the explicit **Borrar mis datos** action (R93) through the Qt
  Settings entry and its application boundary. On disposable roots, cover
  dismissal or cancellation before confirmation, with no deletion call or
  inventory change. Confirm cleanup in active C and verified retained B
  and A after two moves.
  Check the pre/post managed inventory per root. Verify that credentials,
  imported originals, unrelated files and external paths survive. Include
  a registered copy or material whose ownership cannot be proved and
  verify it is retained. Where accepted cleanup is interrupted or pending,
  exercise a retry with revalidation and verify that the receipt reflects
  the actual outcome per root.
- [ ] GREEN for **Borrar mis datos** through Settings, the accepted Qt
  application adapter and the guarded application deletion path.
  Verify the entry points and inventory on the dispatched base before
  implementing. Reuse A's positive ownership,
  root coordination and deletion/replay authorities and B's registered
  managed roles and inventory. Require explicit confirmation and apply
  cleanup only to positively verified managed material. Keep the product
  action and its installed receipt separate from both uninstall
  preservation and selected-meeting deletion (R88/R91/R95).
- [ ] Write and run Qt offscreen tests for keyboard order, accessible names,
  visible focus and theme token contrast on first run, Settings, Library,
  detail, Preguntar and About. Correct the failures they expose.
- [ ] Bind the protocol below to the exact reviewed candidate, then use
  CLAUDE §9 to request the clean machine when the level-3 rows can run.
- [ ] Record each run in `M5_RELEASE_EVIDENCE.json` and map it to
  `ACCEPTANCE.md`. Close only rows with their required evidence. Run full
  Windows CI and package on the release head and obtain independent review.

## Written protocol for the future clean-machine request

Stage the existing synthetic kit `m5-release-synthetic-kit-0d1b022` with the
protocol. Its manifest binds the original 0.2.0 run, artifact, checkout and
archive/setup hashes to the legacy session and preservation canary. Verify
the kit's `SHA256SUMS.txt` before use. The kit also supplies timed local
evidence, the seek WAV and two distinct capture stimuli. Keep it separate
from the reviewed 1.0.0 artifacts and from all execution receipts.

**Ask only when ready.** Before scheduling the clean-machine runs, pin the
reviewed 1.0.0 product checkout and its immutable Windows artifact as
described in Closing the group. Give the user that checkout SHA, CI and package
run/artifact IDs, and the installer and ZIP SHA-256 values. Use that exact
installer for fresh installation and as the 1.0.0 side of the upgrade.
Include the original 0.2.0 identity below, the intended Windows 11 x64
build, a disposable current-user account or isolated VM checkpoints, a working
microphone and active playback endpoint, an evidence destination, and the
planned short session. Explain that only disposable data is used and that
upgrade, uninstall, selected-meeting deletion and whole-library deletion
have separate receipts. Keep the installed-product path free of a repository,
Python, uv and development tools in `PATH`. A separate harness may use
PowerShell 7 where needed.

**Stage and verify.** Record source SHA, artifact ID, `build-provenance.json`,
`compiler-provenance.json`, bundle inventory and `SHA256SUMS.txt`. Verify individual
hashes for installer, ZIP, wheel and inventory, and keep the artifact upload
digest separate from the installer hash. Reject mismatched inputs, conflicting
install registrations/Start group, real user data or unexpected configuration.
Record the actual OS build, architecture, Qt/runtime versions, normalized
device labels, run ID and timestamps. Use independently owned profiles or
checkpoints for the phases below to prevent AppId or data collisions.

1. **Fresh install and Inicio.** Run the delivered stable-AppId lifecycle
   using `smoke_windows.ps1 -BundlePath ... -InstallerPath ... -EvidenceDirectory
   ...`. Supply the script and artifacts out of repo. R99 uses initialized
   synthetic R86 preferences under isolated LOCALAPPDATA for the hosted
   idle-close check, with tray and login startup disabled. Preserve the
   level-2 receipts for frozen GUI/CLI, installed payload, Inicio launch,
   active replacement refusal, idle exit, reinstall and data preservation.
   In a separate fresh clean-machine profile with no seeded preferences,
   install to the normal per-user path and open `here` from Inicio.
   Confirm the normal first-run settings with credentials unset, inspect
   Settings and About with normal Windows display, then exit via **Salir**.
   Record first-run confirmation and actual exit in the level-3 receipt.
   Record stable-AppId and Start checks as booleans without user paths.
2. **Local product flow and installed capture.** Give each run its own ID
   and fixture identity.
   - **Credential-free Library and playback.** With credentials unset, use a
     deterministic synthetic session with transcript and timed passages.
     Open Library, search, seek to an exact WAV offset and ask an explicit
     local-mode question with a literal citation.
   - **Installed synthetic capture and transcription.** In a separate
     disposable instance, select both default sources and start **Nueva
     grabación** explicitly. The reviewed default path checks
     `require_provider_key()` before capture and sends recorded audio for
     live transcription. If the final candidate changes this guard, verify
     the actual behavior once on that installed build and bind this run to it.
     When the key is required, explicitly mark the installed audio harness
     as an R19 opt-in provider smoke. Only that opt-in harness may read
     `HERE_PROVIDER_SMOKE_KEY` for this audio run. Supply it as
     `OPENAI_API_KEY` only in the dedicated installed process's environment.
     Keep the key in memory and out of files, command arguments, application
     settings, logs and receipts. If the required key is unavailable through
     the harness, record the run as skipped and keep the capture criterion open.
     Feed a short prepared playback signal to the system endpoint and a
     distinct synthetic signal to the microphone. Verify both saved sources
     by timing and signal checks. Record capture and transcription outcomes
     separately, including recoverable audio if processing fails. Keep the
     run short under R5.
3. **Portability.** Export and import disposable meetings through the installed
   A/B composition into a fresh managed root. Use an audio-inclusive package
   for seek and hash comparison. Check source identity, revisions, timestamps
   and citations after import. For R89, include all dependencies for the
   synthetic saved question/answer and inspect the imported record without
   counting it as a cache hit. Record the package hash and sanitized integrity
   results. Keep the export outside any deletion scope.

   For the level-2 R100 control, use a separate disposable moved-library
   checkpoint and the accepted R92 reconstruction path. With a changed
   SQLite file identity and no former portable publication journal, verify
   the active directory matches the verified move destination. Check the
   complete sealed group, exact restored catalog source, exact audio-link
   receipt and verified move history for the cited meeting before checking
   playback of the WAV in the active root. For a native revision sharing
   portable audio, require the exact link in the cited native revision's
   own receipt and the portable owner's receipt and asset registration.
   Confirm the former origin stays
   outside file operations and remains unchanged. If required proof is
   unavailable, expect no WAV access through that citation. Preserve R95/R97
   custody and deletion and record this synthetic control separately from
   observed clean-machine results.
4. **Real N→N+1 upgrade.** Use the receipted original
   `here-0.2.0-windows-x64-setup.exe` from run `37153737648`, artifact
   `11284653479`, source_commit `81f749a7398ef4b2c10eaed4ec106563b1380bb4`.
   The downloaded archive matches GitHub's artifact digest
   `db78554b5205ff2f147d4ad87726f7ea889c089a04a072ddd2599d38fe3770f2`.
   Compare the setup under test with that archive's `SHA256SUMS.txt` and
   the verified setup SHA-256
   `7474cb69e2584dc6c04cb7c1926e89a8835754f7c107240339f0808952df4943`.
   The previously retained `d3c4f921` setup matches the later package from
   run `42102224714`, artifact `13450512413`.
   Install N under its stable AppId and start it from Inicio. Seed a compatible
   synthetic M1 session and a preservation canary in the default data root,
   then record pre-upgrade file hashes and any actual catalog/schema.
   Exit through `Salir`.
   Install the exact 1.0.0 candidate over N under the same account, without
   uninstalling N or switching data roots. Start from Inicio. Compare retained
   files, prove the supported legacy opening/import path, and verify search,
   seek and integrity. If a prior catalog exists, verify the managed backup
   against the pre-upgrade catalog and record the resulting schema. A file-only
   baseline may initialize a new catalog. Record that result honestly and use
   a separate supported prior-schema synthetic migration control to exercise
   backup creation. Keep any unmet backup evidence for criterion 17 open.
   If the original cannot be obtained or validated, record the exact-upgrade
   row as blocked. The historical reconstruction fallback from `beeedac` has
   its own provenance and hash, and no claim to the original binary.
5. **Uninstall preserves data.** After the upgrade and installed checks, record
   the synthetic data inventory. Exit, uninstall through the owned Windows
   entry, and verify removal of program files and registration and retention
   of `%LOCALAPPDATA%\here` and configured synthetic data by hashes. Keep a
   preservation receipt before running any destructive test.
6. **Selected-meeting deletion after A → B → C (R88/R91/R95).** Use a
   separate disposable installation. Use a synthetic meeting created by Here
   with original audio and a transcript in `sessions`. Seed a known canary
   for that meeting in the in-scope surfaces checked below. Include original
   imported material, an unrelated meeting and external controls, including
   an export outside the managed roots. Move the library through both
   successful cutovers and cold restart on C. Before deletion, inventory the
   selected meeting's original audio and transcript separately for active C
   and retained B and A. Use sanitized root and copy identifiers. Record
   the available proof that Here manages each root and that each inventoried
   original belongs to the selected Here-created recording. Record the
   canary's presence at each root in each in-scope surface where it was
   seeded. Verify that dismissing the Settings confirmation preserves the
   data, then explicitly confirm **Eliminar reunión**.
   After restart, record the ownership and cleanup outcome per copy. Where
   both the root and the material are verified, check that the original audio
   and transcript are gone. In each verified location, check canary absence in
   the catalog, search index, dependent answers and caches, and managed
   export temporaries and backups in the accepted ownership inventory.
   Verify that original imported material, the roots, unrelated meeting,
   external controls and original R87 dotenv source survive. Where proof
   is missing, verify preservation of the unverified original and record
   the copy as pending with its sanitized identifier and reason. Keep the
   global result pending and the selected meeting suppressed in C while any
   registered copy awaits ownership verification or cleanup. Record
   completion only when C, B and A and every other registered copy have
   verified cleanup.
7. **Borrar mis datos after A → B → C (R93).** Use a separate disposable
   installation. Seed distinguishable synthetic library canaries for per-root
   checks, synthetic credential controls and unrelated and external files,
   including an export outside the managed roots. Move the library through
   both successful cutovers and cold restart on C. Record the pre-action
   inventory at active C and retained B and A using sanitized identifiers.
   Dismiss the confirmation once and verify preservation, then explicitly
   confirm **Borrar mis datos**. After restart, record the ownership and cleanup
   outcome at each root. Verify that the library is cleared from C and all
   verified managed copies, checking B and A individually against the
   pre-action inventory. Where ownership cannot be verified, record the
   limit and what was observed without claiming cleanup there. Verify that
   credentials and unrelated and external controls survive. Keep a separate
   Task 5 receipt for the confirmed action in the installed app.
   File deletion from the shell supplies no product acceptance evidence.

**Separate R19 synthetic-text Responses smoke.** Use the approved opt-in
synthetic Responses harness (see `tests/test_intelligence_provider_smoke.py`)
on the exact candidate source, or a separately bound installed harness if
available. Give this smoke its own run ID apart from installed capture, the
installer lifecycle and the credential-free local flow. Read
`HERE_PROVIDER_SMOKE_KEY` only through the R19 mechanism. Without it, record
a skip. Record citation verification for the text smoke.

**R19 receipts.** Record separate run dates, source/artifact identities,
outcomes and evidence levels for installed synthetic audio and synthetic text.
Record the model, usage and cost only when the provider reports them. Leave
unreported fields absent or null. Keep the key, dotenv, raw payload and private
material out of the evidence. Assign level 3 to installed-device capture
only for the actual clean-machine result. The text smoke's evidence level
applies to its own provider path.

**Photos and receipts.** Capture first run, Settings, Library, detail,
Preguntar and About in light and dark. Crop personal desktop elements, paths,
usernames, device identifiers where needed and notifications. Use synthetic
screen content. Keep original local diagnostic logs restricted and share
sanitized receipts and hashes. Each result cites exact source/artifact IDs,
actual run outcome and limits. Record hosted/package checks at level 2 and
clean-machine checks at level 3 only when observed. Keep the two-hour
capture/resource row omitted by R5.

## Closing the group

**Pin the product artifact.** Before clean-machine acceptance, record the
reviewed product checkout SHA from `build-provenance.json` and the build
checkout log, its CI result, and the Windows package run and artifact IDs.
After the build, retain a copy of the uploaded artifact with its archive
digest and original `SHA256SUMS.txt`. Verify and record the SHA-256 values
of the installer and onedir ZIP from those bytes, along with the delivery hashes
listed in Task 4. Use the pinned artifact throughout acceptance and deliver
the same installer and ZIP with those same hashes.

**Close the record.** The binaries embed the build checkout SHA. Record that
SHA and the accepted hashes separately from the product merge and from any
documentation head. Once acceptance is observed, update the release README,
architecture, Windows distribution guide, milestone status, acceptance matrix,
What's New and `STATUS.md` with the exact receipts and outstanding limits.
When evidence or the merge annotation arrives after the product commit,
include it in a documentation-only PR. Root opens and gates each PR under
CLAUDE §7. Any artifact built by those gates on a documentation head has its
own provenance. Keep the pinned product artifact as the delivery for the
accepted build. If product inputs change, pin a new candidate and verify the
affected acceptance checks on it.

**Recheck the release channel.** The preparation receipt
`release-channel-20261201-002212.json` found the MVP tag with no release assets.
Check the channel again during 1.0.0 preparation before presenting it as a
download source. Use the manual route when a verified published installer is
unavailable. The user decides whether to publish a new public release.
