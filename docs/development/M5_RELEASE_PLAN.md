# M5 release and acceptance implementation plan

> Read `CLAUDE.md` first. Work task by task with RED/GREEN, self-review and
> independent review. Root owns submission, exact-head Windows gates and
> guarded merge. Apply R64 to pending PRs.
> This document is provisional preparation on M4 0.5.0. M5 C starts after
> the accepted M5 A/B implementations, contract reconciliation and root dispatch.

**Goal** Deliver an installable 1.0.0 candidate with audited multimedia and FTS5,
About, the real 0.2.0 upgrade path and the Windows acceptance matrix.

**Inputs** [Release spec](M5_RELEASE_SPEC.md) ·
[Milestone criteria 14–20](../MILESTONE_5_PLAN.md) ·
[Windows packaging](WINDOWS_DISTRIBUTION.md)

## Gates and inherited checks

- Rebind to the actual merged A/B revisions after PR #35 and their implementation
  gates. Verify the final Settings/data-root/dotenv/R88 composition and the
  R89 portable question, answer and citations on that root. Root serializes
  schema, `pyproject.toml`, the version bump, lockfile and toolchain work.
- Use the exact M4 B package only as the 0.5.0 comparison. Its hosted run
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

## Review focus

- Derivation of the same version through the noneditable wheel, installer,
  archive, notices, workflow, smoke report and About. Locks and checksums must
  describe the actual artifact.
- QtMultimedia load from the frozen app and real seek on Windows 11. Preserve
  the audited native-search and canonical fallback proofs.
- Original 0.2.0 provenance, pre-upgrade state, integrity, legacy data
  preservation and valid migration backup evidence.
- Separate execution and receipts for uninstall preservation and confirmed
  deletion. Keep R88's selected-meeting ownership distinct from any broader
  release deletion contract.

### Task 4 — Build, installer, probes and About

Files include `packaging/windows.spec`, `packaging/installer.iss`,
`scripts/build_windows.ps1`, `scripts/smoke_windows.ps1`,
`scripts/windows_notices.py`, `.github/workflows/windows-package.yml`,
`src/distribution.py`, `src/ui/about.py`, `src/ui/main_window.py`,
`pyproject.toml`, `docs/development/WINDOWS_DISTRIBUTION.md` and the distribution,
version propagation and About tests.

- [ ] Test deriving the release version from the project for wheel selection,
  packaged checks, Inno, notices and the workflow. Preserve intentional
  references to 0.2.0 in upgrade fixtures and provenance.
- [ ] Add the FTS5 and QtMultimedia load checks to frozen `--smoke-check`.
  Retain its native v2, no-key and no-device contract. Keep the already shipped
  playback plugin set and audit any new binary.
- [ ] Test and implement `Acerca de` using package version and build provenance.
  Verify the published channel during release prep or show the manual install
  route. Keep automatic update, application signing and publication out of
  the release work unless separately authorized.
- [ ] Under root's serial version/toolchain handoff, set 1.0.0 and build from a
  fresh locked environment. Record managed CPython 3.13.15, uv, locked
  PyInstaller 6.22.3, verified Inno Setup 6.7.0 and pinned native compiler
  inputs. Verify the exact noneditable wheel, bundle, installer, inventory,
  provenance and `SHA256SUMS.txt`. Run the owned test-variant smoke before
  the delivered stable-AppId lifecycle on an isolated host/profile.
- [ ] Run the focused and full Windows suite, collect evidence and submit
  the independently reviewed task commit.

### Task 5 — Upgrade, clean-machine acceptance, accessibility and evidence

Files include the planned `scripts/upgrade_windows.ps1`,
`docs/development/ACCEPTANCE.md`, `docs/development/M5_RELEASE_EVIDENCE.json`,
`docs/MILESTONE_5_PLAN.md`, `docs/development/WINDOWS_DISTRIBUTION.md`, the
accepted Settings deletion surface and the Qt accessibility tests.

- [ ] Implement `upgrade_windows.ps1 -OldInstaller PATH -NewInstaller PATH
  -EvidenceDirectory PATH` with owned-profile preflight and separate
  preservation and confirmed deletion operation. Reuse the lifecycle
  smoke's refusal, registration and canary practices. The smoke's initial
  collision refusal is for fresh install and must not be disabled to test
  the intentional over-install. Keep ownership checks around both installers.
- [ ] Write and run Qt offscreen tests for keyboard order, accessible names,
  visible focus and theme token contrast on first run, Settings, Library,
  detail, Preguntar and About. Correct the failures they expose.
- [ ] Bind the protocol below to the exact reviewed candidate, then use
  CLAUDE §9 to request the clean machine when the level-3 rows can run.
- [ ] Record each run in `M5_RELEASE_EVIDENCE.json` and map it to
  `ACCEPTANCE.md`. Close only rows with their required evidence. Run full
  Windows CI and package on the release head and obtain independent review.

## Written protocol for the future clean-machine request

**Ask only when ready.** Give the user the exact reviewed 1.0.0 candidate SHA,
CI and package run/artifact IDs, and the checksums of the binaries they will
use. Include the original 0.2.0 identity below, the intended Windows 11 x64
build, a disposable current-user account or isolated VM checkpoints, a working
microphone and active playback endpoint, an evidence destination, and the
planned short session. Explain that only disposable data is used and that
upgrade, uninstall and confirmed deletion have separate receipts. Keep the
installed-product path free of a repository, Python, uv and development tools
in `PATH`. A separate harness may use PowerShell 7 where needed.

**Stage and verify.** Record source SHA, artifact ID, `build-provenance.json`,
`compiler-provenance.json`, bundle inventory and `SHA256SUMS.txt`. Verify individual
hashes for installer, ZIP, wheel and inventory, and keep the artifact upload
digest separate from the installer hash. Reject mismatched inputs, conflicting
install registrations/Start group, real user data or unexpected configuration.
Record the actual OS build, architecture, Qt/runtime versions, normalized
device labels, run ID and timestamps. Use independently owned profiles or
checkpoints for the phases below to prevent AppId or data collisions.

1. **Fresh install and Inicio.** Run the delivered stable-AppId lifecycle in
   its own clean profile using `smoke_windows.ps1 -BundlePath ... -InstallerPath
   ... -EvidenceDirectory ...`. Supply the script and artifacts out of repo.
   Preserve the frozen GUI/CLI reports, installed-payload checks, Start
   launch, active replacement refusal, reinstall and synthetic-data
   preservation receipts. For the manual product pass, install to the normal
   per-user path in a fresh profile, open `here` from Inicio and inspect first
   run, Settings and About with credentials unset and normal Windows display.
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
6. **Confirmed deletion in a separate run.** Start from a separate disposable
   installation and data root. Use the explicit confirmed action in the
   accepted Settings/release contract. Verify that dismissal preserves data.
   After confirmation and restart, search only managed synthetic stores for
   the applicable canaries. For R88, verify canary absence in the active root
   and the retained root whose ownership the app proves. Keep the global result
   pending while any verified managed copy remains uncleared. Verify preservation
   of unrelated controls, exports outside the root and dotenv. The separate
   C check for explicit deletion of only the managed root needs its own receipt
   after the deletion surface is bound to the accepted release contract.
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

Update the release README, architecture, Windows distribution guide, milestone
status, acceptance matrix, What's New and `STATUS.md` with observed evidence
and outstanding limits. Root opens and gates the release PR under CLAUDE §7.
The user decides whether to publish a release.
