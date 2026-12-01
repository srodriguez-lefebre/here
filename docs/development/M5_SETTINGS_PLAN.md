# M5 settings and Windows runtime implementation plan

> **For agentic workers** — Use superpowers:subagent-driven-development or
> superpowers:executing-plans once authorized. Read `CLAUDE.md` and the updated
> `STATUS.md`. Use separate worktrees and authors for causal RED, GREEN,
> independent review and evidence. Steps use checkboxes for tracking.

**Status.** Pinned to `main` at `ad110ccf8424bce9fceca25b518ab3388c738999`,
the 2026-11-30 merge of [PR #34](https://github.com/srodriguez-lefebre/here/pull/34)
that closed M4. Its tree is identical to the independently reviewed
`d852d967c1ea18a9f901751b55329181a2691b29`. Windows CI and the `0.5.0`
package gates passed. See the [handoff evidence](../MILESTONE_5_PLAN.md#qué-dejan-m1-a-m4-y-qué-falta).
Implementation began after the contract merged in PR #35 under R14.
R20 replaced R15's historical implementation pause. Root owns the
shared-file handoff and runtime lease. T1 handed the reviewed baseline
to T2 at `d351f98`. A integrated T1, T2 and the cross-review fixes at
`76bcb04`, with independent slice reviews and local synthetic focuses
recorded at that checkpoint. [PR #36](https://github.com/srodriguez-lefebre/here/pull/36)
merged the independently reviewed `4565d62` after its exact Windows CI
and package gates passed. See [group gates](#handoff-and-group-gates).

**Goal.** Versioned non-secret preferences, keyless first run, verified root
cutover with rollback before activation, redacted diagnostics and opt-in
Windows runtime integration.

**Architecture.** Read R86's fixed per-user settings before choosing the
library root and composing application services. Share one catalog owner and
the actual sessions root across the
controller, processor, recovery, search, playback, and the accepted M4 B
intelligence boundary. Keep settings, migration and leases Qt-free. Use Qt for
presentation, lifecycle and GUI instance restore, preserving the packaged entry
dispatch and installer exclusion.

**Tech stack.** CPython 3.13.15 managed by `uv`, Pydantic Settings, PySide6,
Loguru, existing Windows file locks and `winreg`, pytest and pytest-qt.
Existing dependencies suffice for this plan.

**Spec.** [M5 settings and runtime](M5_SETTINGS_SPEC.md).
**Milestone.** [Criteria 1–9 and 13](../MILESTONE_5_PLAN.md).

## Global constraints

- Read `%LOCALAPPDATA%\here\settings.json` at the fixed R86 location before
  composing anything root-bound. A nonempty `HERE_DATA_DIR` retains its
  runtime priority. Otherwise use a valid stored `data_dir` or its platform
  default. An unreadable file stays byte-identical and reports a clear error.
  Start root-dependent I/O only with a valid explicit override or authorized
  root in that case. Preserve the split between the catalog root and
  explicit session output overrides, the provider-operation snapshot, R80 local
  defaults and explicit provider consent. Retain existing process and dotenv
  precedence within the operation snapshot. Under R87, preserve the prior
  effective implicit dotenv source, including the development repository
  fallback, independently of the chosen library. Keep currently explicit
  `HERE_ENV_FILE`, process-variable precedence and frozen behavior.
  Keep the existing `HERE_SETTINGS_FILE` INI seam. Use R86's placement for
  criterion 2. If the process override prevents the requested activation,
  stop before copying or updating preferences. Keep explicit external
  roots and destinations with their existing owners and retain the
  managed source after activation. Reject writable roots at or inside the
  installed application directory before staging, copying or activating.
  Handle UNC and synchronized-location warnings separately. Drain conflicting
  work cooperatively or report the move blocked. Keep rollback within the
  pre-activation phase. Retained copies stay available only for purposes
  authorized by the existing ownership rules and R88/R91.
- Keep the accepted R42/R50/R51/R52 owners and suppression, M3 SQLite v2
  generation and Python fallback, and the M3 playback/delete acknowledgement.
  A root change cannot invent ownership, run a second purge, or change a cache
  or cursor contract. Preserve exact provider and cache semantics confirmed in
  M4 B.
- Use temporary roots and only synthetic dotenv values, with absence asserted
  where appropriate, plus a test registry backend or isolated hive. No
  production HKCU changes, user libraries, real provider calls or hardware
  access in automatic checks. R19 is the separately authorized opt-in smoke,
  with its own scope and evidence. No new dependency, SQLite schema
  migration or version bump is part of this group at this handoff.
- Changes to shared source wait for the explicit ownership handoff.
  When T1 and T2 both list a file, finish T1 review and assert the clean T1
  commit before handing the file to T2. Root is the sole integrator across
  M5 A/B/C and allocates serial Windows execution. Negotiate any additional
  shared file before a writer claims it.
- Preserve normal wheel/frozen imports, `--smoke-check`, package inventory and
  native fallback. Distinguish synthetic offscreen evidence, packaged evidence
  and any clean-machine or hardware certification. Keep R5's two-hour
  recording omission explicit.

## Merged M4 B handoff

| Boundary | Required regression coverage at the M5 A handoff |
| --- | --- |
| Configuration and composition | `ProductIntelligence` in `src/intelligence/store.py`, `ApplicationUiAdapter` in `src/ui/contract.py`, and CLI ask/extract must consume the composed `MemoryService` and current session-root context where applicable. Preserve local default, explicit provider mode and credential check, operation-scoped settings, the prepared evidence snapshot, and fresh R50 cache, pre-egress and publication checks. |
| Store and deletion | Carry the M4 B SQLite schema and canonical R85 inventory across the R86 cutover, including uncited admitted sources. Keep R83's ordered evidence/coverage cache digest intact. Use the existing R51 purger and revision invalidation. Test historical visibility, pending suppression and eventual deletion with active, historical and cached results across the verified R88/R91 locations. Preserve R82 and R84 semantics. |
| UI and CLI lifecycle | Use `src/ui/{app,contract,intelligence,main_window}.py` as the baseline for `BackgroundJobs`, scope cancellation, the pre-commit arbiter in `ProductCancellation`, guarded presentation and delete ACK. Drain old-root work before switching. Keep the provider notice acknowledgement in memory. Preserve CLI result JSON and error/privacy boundaries without feeding result output into diagnostics. |
| Package | Use the merged `0.5.0` version path in `pyproject.toml`, `uv.lock`, `scripts/{build_windows.ps1,windows_notices.py}` and `.github/workflows/windows-package.yml` as the M4 B comparison baseline. Carry forward the green exact-head hosted package receipt for the setup and portable artifacts. T2 preserves QtMultimedia/native v2 smoke, trusted helper dispatch and the installer no-autorun contract. |

## Review focus and ownership

| Boundary | Expected review and test owner |
| --- | --- |
| Cold start and concurrent fixed-file writes around cutover, dotenv continuity, explicit env/INI overrides, invalid/future JSON, and changed CWD/frozen states | T1 checks the fixed R86 anchor, an ordinary settings writer racing activation, R87 prior dotenv source and the next process's verified roots without first-run repetition. |
| Source churn between preflight and cutover, parallel starts/writers in another process, stale locks, pending deletion and distinct session roots | T1 tests failure and rollback against the approved cross-process fence. T2 proves the device-lease boundary and reruns the cross-task contention case. R42/R50/R51/R52 retain their own code and ownership. |
| Settings and redacted payloads leaking through exception causes, structured fields, captured stdout or diagnostics, including M4 B result/usage edges | T1 configures the sink and artifact writer, exercises nested exceptions and all required synthetic canary surfaces, and validates the exact ZIP inventory. |
| Tray-enabled or hidden process exiting before worker/playback closure, an IPC race at launch, and a failed/no-tray or minimized login | T2 exercises the accepted lifecycle, per-user instance namespace and startup placement/quoting, and coordinates a package regression check with the installer owner. |
| Multiple capture entrypoints, cross-root aliases, cancellation, child timeouts, dead owner, and harmless concurrent queries | T2 exercises the GUI, CLI and standalone `record` production paths using shared application ownership. T1 verifies location and tests root-migration exclusion independently of device ownership. |

| File owner | Files and transfer |
| --- | --- |
| T1 exclusive | `src/config/{paths,settings,preferences}.py`, `src/application/{composition,migration,diagnostics_export}.py`, `src/logging_setup.py`, `src/ui/{preferences,first_run,settings,contract}.py`. New paths are proposals. Audit application/UI error emission with each file's owner. |
| T1 then T2, serial | `src/entrypoints.py`, `src/cli.py`, `src/ui/{app,gui,main_window}.py`. T1 owns bootstrap, non-secret configuration and log initialization. T2 owns instance, tray, login and safe exit wiring after T1 hands over the exact commit. |
| T2 exclusive after baseline | `src/ui/tray.py`, `src/application/{controller,capture_lock}.py`, `src/windows_startup.py`, representative existing `src/recording/service.py` only if the actual shared native capture seam requires an end-to-end change. These additions are prospective. |
| Shared dependencies and package | Use `src/output/{paths,ownership}.py`, `src/memory/{service,database,search}.py`, recording journals and the reviewed M4 B store/worker boundaries without changing their ownership. Confirm package integration with Root before edits to `packaging/windows.spec`, `src/distribution.py`, scripts, CI, `pyproject.toml` or locks. M5 B owns portability writers and store-specific derivative cleanup. |

## Task 1 — Preferences, first run, migration, logs and diagnostics

**Current evidence.** The named local focus at `88255ce` passed 241
tests with one directory symlink skip, level 2. The
[acceptance notes](ACCEPTANCE.md#checkpoint-de-m5-a-t1--arranque-y-preferencias--2026-11-30)
cover the R86 anchor and keyless Qt first run, verified cutover and R87
dotenv continuity, redacted logging and explicit diagnostic export under
R90, and local R88/R91 deletion across verified roots. Criteria 3, 5
and 13 remain partial until the integrated canaries exercise M5 B's
portable export and managed backup inventory.

The follow-up `t1-atomic-cutover-and-qt-green-4b43349` passed 94 cases
in 47.868 s (JUnit), with one directory-symlink privilege skip on
`test_unsafe_destination_is_rejected_before_staging[alias]`. On
`4b43349aa40c3976c9b97b4d14c6ffbfd4b4573c` it covered cancellation
during preferences commit, concurrent preferences reads, migration,
first run, Settings actions, playback admission, tray, and effective
intelligence mode. Its receipt includes the external Qt method lookup
control. This is a level 2 focus.

**Proposed interfaces.** `PreferencesService.load() -> Preferences`,
`PreferencesService.save(Preferences) -> None`, typed `SettingsUnreadable`,
`MigrateDataRoot.run(new_root: Path, progress, cancellation) -> MigrationReport`,
`redact(exc: BaseException) -> str`, `configure_logging(data_dir, level)`,
and `DiagnosticsExport.describe() -> list[str]` / `.write(destination) -> Path`.
Treat these as planning interfaces. Bind fixed-file discovery to R86 and
preserve the SPEC's override, failure and cutover rules when finalizing
signatures. T1 returns
one composed root/owner for T2, with agreed quiescence and operation-drain
signals, plus explicit preferences and an isolated registry/INI seam for tests.

**Tests.** Extend `tests/test_config_paths.py` and add planned
`tests/test_config_preferences.py`, `tests/test_application_migration.py`,
`tests/test_logging_redaction.py`, `tests/test_diagnostics_export.py`,
`tests/test_ui_first_run.py` and `tests/test_ui_settings.py`. Include current
groups from `tests/test_intelligence_store.py`, `tests/test_ui_intelligence.py`
and `tests/test_cli.py` in the regression brief. Use the merged M4 B
baseline for node names and record opt-in evidence separately.

- [x] Pin the R86–R88, R91, R94, R95 and R96 contracts in the brief. Record the non-secret implicit
  dotenv reference, per-user writer coordination and lock order, managed
  transfer inventory and cooperative drain against the merged source.
  Prepare synthetic root, credential and log canaries and a competing
  subprocess owner after authorization.
- [x] Record local bootstrap and preference RED evidence.
  `t1-bootstrap-causal-red-c487341` reported seven causal failures and
  four passing controls. `t1-bootstrap-review-green-1f5ab27` passed 35.
- [x] Audit filesystem and preference coverage. Pin current
  `test_effective_file_precedence_and_refresh`,
  `test_frozen_does_not_fall_back_to_project_env` and
  `test_production_gui_opens_without_key_or_provider`. Use an isolated
  per-user anchor, an absent or synthetic `HERE_ENV_FILE`, changed CWD,
  development/frozen flags, and nonempty or empty selectors. Cover explicit
  process/dotenv precedence. Add fixed-file missing/first-run, first save,
  malformed/future/inaccessible JSON left byte-identical with a clear error
  and zero root-dependent I/O without an authorized root. Verify valid
  explicit override startup with the unreadable file intact. Cover failure
  before replace, one-time QSettings import and restart without fallback.
- [x] GREEN for preferences and keyless bootstrap. Resolve the fixed R86 file
  with the established per-user path conventions. Populate one immutable
  root context before constructing the controller and its dependent
  services. Update isolated/frozen smokes so the fixed file also sits under
  their temporary per-user anchor, independently of the test library and
  QSettings INI seam.
  Route first run and settings through Qt adapters and store only the
  Boolean credential availability in their view state. Verify default local
  mode, the R80 model, explicit overrides, and no provider call from bootstrap.
- [x] Record migration, admission and cutover RED/GREEN evidence.
  See `t1-relocation-red-2e92108`, `t1-activation-red-d18020f`,
  `t1-activation-green-89c919a`,
  `t1-root-admission-review-green-9a21dd8` and the follow-up on
  `4b43349`.
- [x] Record the destination-alias correction. Hosted CI
  `46552462176` on `8387ea7` failed the alias case: migration
  classified the rejected reparse point as `failed` instead of
  `blocked`. The independently reviewed `58d9bf6` classifies this
  rejection consistently at validation and revalidation. Its short
  temporary-prefix rerun passed 22 cases with one symlink privilege
  skip in 31.85 s of pytest. The failed longer-prefix run remains in
  [ACCEPTANCE.md](ACCEPTANCE.md).
- [x] Audit A-owned migration coverage. Test content-hash or inventory drift, nested or
  aliased target, injected copy/hash/activation failure and cancellation,
  active capture/processing/recovery/delete, and a separate
  process racing to start work. Pin a successful cold restart from a changed
  CWD with the same fixed settings path, no JSON at the destination, and a
  new root selected without first run. Assert the old JSON bytes and root
  remain current after a fault before fixed-file replacement. Race an
  ordinary preference save across activation and assert the committed root
  and unrelated edits survive the next cold start. With a conflicting
  `HERE_DATA_DIR`, assert zero writes to the destination and unchanged
  fixed-file bytes. Assert explicit external session and CLI paths are
  preserved and the managed source is retained at cutover and after
  failure. Test rollback before activation and a busy owner that continues
  running after the move is blocked. Assert that a destination equal to
  or under the installed application directory, including an alias to
  it, triggers rejection before staging, copy or fixed-file replacement.
  For R87, separately seed a synthetic prior library `.env` and a
  development repository fallback. Put different synthetic values in a
  pre-existing destination `.env` in both cases. Verify the prior source
  after restart from a new CWD, the priority of a currently explicit
  `HERE_ENV_FILE`, process-variable precedence over selected-file values,
  and frozen absence of the repository fallback. Verify no dotenv copy
  and no canary credentials in settings. Exercise R42 suppression and
  R51 pending behavior across the moved catalog including M4 B's
  accepted inventory.
- [ ] Verify migration fencing for active portable import/export and
  portable-owned roots when A and B are integrated.
- [x] Local RED/GREEN for R94 at the development-to-installed boundary. Move a
  synthetic development library whose only implicit dotenv source is the
  repository, then cold start frozen with and without the user `.env`.
  Verify that frozen selects the user file or reports the implicit
  credential absent, and reads the repository file only with explicit
  selection. Keep `HERE_ENV_FILE` and process-variable precedence, and
  preserve the prior implicit user source in the ordinary R87 move.
- [x] Local RED/GREEN for R96 using simulated frozen startup. Start installed with a historical dotenv path
  without verifiable provenance and check user `.env` selection and an
  explicit `HERE_ENV_FILE` pointing to the old file. Contrast the case
  with a path-only preference backed by trustworthy relocation receipts,
  where R87/R94 apply according to source provenance. Assert no old-library
  inspection and byte-identical settings after startup.
- [x] GREEN for the accepted root change under the real shared owners.
  Verify one generation of SQLite, managed artifacts and required recovery
  evidence before updating `data_dir` by atomic replacement of the same
  fixed per-user file under the per-user write owner or equivalent
  revalidation. Exclude fixed settings and dotenv/credentials from the copy,
  while keeping the R87 credential lookup source stable. Compute disk usage
  from the accepted managed inventory and route explicit selected-meeting
  deletion through the composed `MemoryService`. Preserve pending replay and
  delete acknowledgement. Acquire the cross-process quiescence fence
  and invalidate and drain old-root work before exposing the new root.
  Preserve the migration chain and its retained copies for R88/R91. Keep
  Settings from repointing to a retained copy as post-activation rollback.
- [x] Record local R88/R91/R95 coverage. The R95 focus on `e4f4e83`
  passed 54 cases with one directory-symlink privilege skip. It covered
  deletion of verified native originals and retention of imported originals.
  The joined recovery focus at `793ddb2` passed 45 with one such skip.
  At `e395b30`, all 18 cases passed for the early device failure with
  saved samples before the controller receives its handle.
- [ ] **Full criterion 13 awaits B.** RED/GREEN for criterion 13 with the M5 B portability and managed
  backup inventory. Invoke Settings deletion through the real composed
  owner, restart, and assert
  the transcript canary is absent from the catalog, FTS, persisted M4 B
  answers and caches, managed export temporaries and backups. Pin pending
  and complete suppression, R51 rollback on purger failure and the
  accepted inventory for the eventual purge. Exercise R88 and R91 with
  a synthetic library moved A → B → C and cold restarted on C. Confirm
  one meeting deletion through Settings, prove ownership of each retained
  root and the selected meeting's material, and assert the canary is absent
  in C, B and A, including dependents that used uncited R85 context. Keep
  A → B with cleanup in B and A as a single-move control. Keep another
  meeting, external paths and the retained R87 dotenv source as controls.
  Under R95, verify physical deletion of the original audio and transcript
  Here recorded in `sessions` across C, B and A when each belongs to the
  selected meeting. Keep imported and unrelated originals intact. Report
  a native copy with missing proof as pending and preserve its files.
  Reject source mutation when a marker is the only ownership evidence.
  Simulate an ordinary failure cleaning a registered copy. Check the
  pending result, continued active suppression and prevention of
  unintended old-root reactivation. Retry through the existing ownership
  and cleanup path and record the canary as passed only after cleanup is
  verified in the active library and every registered copy. M5 B supplies evidence for portable temporaries and managed
  backups. Keep that evidence separate until the final accepted merge.
- [x] Record local redaction and diagnostic ZIP evidence for R90.
  The T1 focus at `88255ce` covers logging and diagnostics; the sink
  follow-up on `43e6da9` passed 9/9 and the CLI diagnostic focus on
  `2328acc` passed 23/23. The integrated privacy canaries remain open.
- [ ] **Integrated privacy canaries pending.** RED for the log and diagnostics path. Seed keys and canaries in
  transcript, titles, participant names, questions and nested exceptions.
  Assert bounded rotations (10 MiB per file, three-file limit), no duplicate
  sinks through startup or an accepted root change, and exact ZIP listing
  and action. Exercise installed-like helper/smoke dispatch where it exists
  and the standalone `record_main` helper path before logging initializes.
  Keep CLI output separately covered.
- [x] GREEN for the product log boundary and diagnostic ZIP export. Use
  classified errors and bounded structured fields. Audit existing CLI,
  application and UI loggers and the actual M4 B entrypoints. Verify that
  explicit actions and Qt jobs use the current root context. Keep ZIP and
  selected deletion wired to existing privacy authorities.
- [x] Run named local focused and regression checks at the exact T1 commit.
  Future focus starts with
  `uv run --no-sync pytest -vv tests/test_config_paths.py tests/test_config_preferences.py tests/test_application_migration.py tests/test_logging_redaction.py tests/test_diagnostics_export.py tests/test_ui_first_run.py tests/test_ui_settings.py`.
  Log original RED causes, GREEN counts and the independent review of T1.
  Return the shared files and exact owner/root interface to T2. Record
  separate unresolved fixtures or M4 B contracts.
- [x] Record the scoped T1 lint and type-check deltas (`t1-static-quality-88255ce`).

## Task 2 — Tray, GUI instance, capture lock, startup and safe exit

**Current evidence.** Local synthetic RED/GREEN and scoped independent
review are recorded below and in [acceptance](ACCEPTANCE.md#t2--seguimiento-de-revisión-y-focos-integrados).
The opt-in login behavior is covered with a simulated registry. An
actual Windows login with opt-in enabled was outside the package smoke.

**Proposed interfaces.** `SingleInstance.try_claim() -> bool` and
`.on_restore(callback)`; `CaptureLock.acquire(timeout) -> CaptureLock` and
`.release()` over a validated canonical root; and
`StartupRegistration.enable(executable: Path)`, `.disable()`,
`.is_enabled()` with typed `NotFrozen`. Consume T1's approved paths/locks
handoff. Existing application commands own recording and safe exit.
`HereDesktop.request_exit()` and the controller `worker_complete` boundary
remain the authoritative teardown contract.

**Tests.** Planned `tests/test_ui_tray.py`, `tests/test_ui_single_instance.py`,
`tests/test_capture_lock.py`, `tests/test_windows_startup.py`, plus existing
`tests/test_ui_lifecycle.py`, `tests/test_application_controller.py`,
`tests/test_config_paths.py` and `tests/test_distribution_smoke.py`.

- [x] Record local tray and lifecycle RED/GREEN. See
  `t2-tray-red-6f0b4ac`, `t2-tray-error-red-5a50b6f` and
  the 59-pass `t2-tray-instance-integrated-83cedc9` focus.
- [x] RED coverage audit for default close, hide during active work, terminal indicator and
  safe `Salir`; tray opt-in for Open, New recording and Exit, including exit
  during capture/processing and a drained worker with queued callbacks. Cover
  normal startup visibility when first run needs attention or tray
  residence is off or unavailable. Use fake recording/network
  seams and check overlay and playback shutdown ordering, late Qt job
  results, delete ACK and cancellation around the answer commit boundary.
- [x] GREEN for tray and safe exit using T1 preferences and the existing
  application shutdown path. Account for active workers and tray availability
  under the existing default close and startup behavior. Preserve Qt
  signals/threads and the same root through explicit commands, restore and quit.
- [x] Record local instance and drain RED/GREEN. See
  `t2-single-instance-red-194bec8`, `t2-instance-exit-red-b2fa8c4`
  and `t2-instance-exit-ipc-green-61571b9`.
- [x] Instance and drain coverage audit. RED for two simultaneous GUI launches, stale owner/endpoint, and CLI
  coexistence. Verify only a restore intent goes through the IPC and
  secondary launch exits cleanly. GREEN using a per-user namespace
  and race handling, after internal helper/smoke dispatch and before duplicate
  root-bound startup work. Retain the Inno lifetime mutex.
- [x] Record local capture, contention and helper RED/GREEN. See
  `t2-capture-red-14d259c`, `t2-capture-helper-red-fc3f924`
  and `t2-capture-startup-integrated-e8c7c86` (85 passes,
  three opt-in skips).
- [x] Capture and helper coverage audit. RED for CLI/GUI/standalone record contention and the shared root alias,
  inherited capture and helper startup errors, stop/cancellation and owner
  process death, and query commands alongside a live holder. Assert exclusion
  before devices open and release only after the actual owned native handles
  close. Verify the approved root-cutover fence against the same racing starts.
  GREEN at the common application capture seam. Keep native session and
  catalog ownership and the existing processing tail.
- [x] Record local simulated startup coverage. The helper focus
  `t2-windows-startup-green-a4614fc` passed 2/2 with simulated
  `winreg`. Settings call-site REDs `aed3859` and `ac30651`
  and the integrated focus at `c3417bc` cover the application side.
- [x] Verify the startup contract with a simulated registry and the
  installer default with the hosted package smoke. RED for frozen per-user startup with a path containing spaces,
  `--minimized`, exactly one Run value, idempotent unset and dev refusal.
  Use an isolated registry API or hive. GREEN for the documented opt-in only.
  Preserve installer absence-of-autorun smoke and explicit no-capture/no-provider
  behavior at login. Verify `QtNetwork`/tray packaging resources without
  relaxing QtMultimedia or native SQLite checks.
- [x] Record the scoped T2 focus and independent review on `c3417bc`.
  `t2-integrated-focus-c3417bc` passed 121 in 70.53 s with three
  opt-in skips (two wheel smokes and one onedir smoke).
- [x] Record the installed idle-close smoke correction. Hosted package
  `46552462154` on `8387ea7` failed the installed idle-close check.
  The hosted combined check leaves the failing operand undetermined.
  In the portable reproduction, the visible first-run modal disabled
  the main `here` window, and `CloseMainWindow()` returned false.
  Independently reviewed `8276dcc` initializes preferences under an
  isolated profile and verifies the actual main window before closing.
  Its focus passed 38 cases with three opt-in skips in 17.62 s of pytest. The
  corrected portable smoke passed against the verified binary from
  `8387ea7`. The installed package gate subsequently passed on
  `4565d62`.
- [x] Record focused, regression and full offscreen Windows evidence.
  The local focus command starts with
  `uv run --no-sync pytest -vv tests/test_ui_tray.py tests/test_ui_single_instance.py tests/test_capture_lock.py tests/test_windows_startup.py tests/test_ui_lifecycle.py tests/test_application_controller.py tests/test_distribution_smoke.py`.
  The exact hosted suite supplies the completed integrated run.
  See the local interruption, wheel results and package scope below.

## Handoff and group gates

[PR #36](https://github.com/srodriguez-lefebre/here/pull/36) merged as
`a417059dcd5075536da431df76a8d9f3d6b03e9a`.
The historical Windows suite on `8387ea7` passed 2,123 cases with
121 skips. Both non-editable wheel entrypoint smokes passed.
The hosted CI and package failures on that head are recorded above.
Independent review gave GO on the exact integrated
`4565d628779f0d7ac879de2314087e0931ffb2a5` (tree
`a976ab8b006ecbff29e783e86a76f74ea4b1b458`), which includes both
corrections and is the second parent of the merge with the same tree.
Copilot was omitted under R64.

- **Level 1.** The exact hosted offscreen Windows suite passed 2,140
  cases with 106 skips in 666.30 s.
  [CI 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965)
- **Level 2.** The exact Windows package passed synthetic stable-AppId
  checks, including installed Start-menu launch, idle close, reinstall
  and uninstall. The installer no-autorun check passed. Clean-machine
  certification and upgrade remain with M5 C.
  [Package 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024) ·
  [Artifact 15498586210](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210)
- **Local receipts on the exact head.** `m5-a-full-4565d62-01` was
  interrupted at 39% (exit 1073807364, no JUnit). Separately,
  `m5-a-wheel-4565d62-01` passed the non-editable wheel smokes for
  `cli_main` and `gui_main` (2/2, 18.794 s JUnit).

- [x] Pin the M4 B merge and confirm its tree matches the reviewed #34 head.
  Record the exact hosted Windows CI and package receipts in the milestone
  plan, with local and R19 evidence tied to their own source pins.
- [x] Confirm A's shared-file handoff, accepted schema and registered purge.
- [ ] Use M5 B's import/export jobs, temporary ownership, managed
  backup and pending-work handoff to complete the R88/R91 deletion canary.
- [x] Update A's group documentation and record scoped evidence in
  `ACCEPTANCE.md` as §10 and the milestone require.
- [x] Record the group PR, exact-head independent review, named
  evidence, Windows CI and applicable Windows package check, protected merge
  and DELIVERY entry per §7. R64 supersedes the Copilot step in R17/R20 for
  pending PRs, preserving the remaining gates. M5 B's §11 early work stays
  separate until its approved integration. M5 C owns installer/update evidence
  and the milestone's 1.0.0 version.
