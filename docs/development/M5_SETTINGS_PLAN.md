# M5 settings and Windows runtime implementation plan

> **For agentic workers** — Use superpowers:subagent-driven-development or
> superpowers:executing-plans once authorized. Read `CLAUDE.md` and the updated
> `STATUS.md`. Use separate worktrees and authors for causal RED, GREEN,
> independent review and evidence. Steps use checkboxes for tracking.

**Status.** Provisional preparation only, pinned to `298cc4b7ee88fc32573a26a87924dabbe40813cf`.
PR #32 delivered M4 A and PR #33 merged the contract for M4 B. At this checkpoint
M4 B product and M4 closeout are pending. CLAUDE §11 permits this plan in parallel.
Wait for M4 closeout, review against its exact merged head, resolution of blocking
decisions in the SPEC, and merge of the M5 A documentation adjustment under R14.
R20 replaced R15's historical implementation pause. Root owns the handoff and
runtime lease.

**Goal.** Versioned non-secret preferences, keyless first run, root cutover with
rollback, redacted diagnostics and opt-in Windows runtime integration.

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
  runtime priority. Its absence leaves the stored `data_dir` or the platform
  default. Preserve the current split between the catalog root and explicit
  session output overrides, the provider-operation snapshot, R80 local
  defaults and explicit provider consent. Under R87, keep prior dotenv
  resolution independent of the chosen library and preserve
  `HERE_ENV_FILE`, process precedence and development/frozen fallbacks.
  Keep the existing `HERE_SETTINGS_FILE` INI seam. Use R86's placement for
  criterion 2.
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
- Changes to shared source wait for M4 B and the explicit ownership handoff.
  When T1 and T2 both list a file, finish T1 review and assert the clean T1
  commit before handing the file to T2. Root is the sole integrator across
  M5 A/B/C and allocates serial Windows execution. Negotiate any additional
  shared file before a writer claims it.
- Preserve normal wheel/frozen imports, `--smoke-check`, package inventory and
  native fallback. Distinguish synthetic offscreen evidence, packaged evidence
  and any clean-machine or hardware certification. Keep R5's two-hour
  recording omission explicit.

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
| Shared dependencies and package | Use `src/output/{paths,ownership}.py`, `src/memory/{service,database,search}.py`, recording journals and M4 B's shipped boundaries without changing their ownership. Confirm package integration with Root before edits to `packaging/windows.spec`, `src/distribution.py`, scripts, CI, `pyproject.toml` or locks. M5 B owns portability writers and store-specific derivative cleanup. |

## Task 1 — Preferences, first run, migration, logs and diagnostics

**Proposed interfaces.** `PreferencesService.load() -> Preferences`,
`PreferencesService.save(Preferences) -> None`, typed `SettingsUnreadable`,
`MigrateDataRoot.run(new_root: Path, progress, cancellation) -> MigrationReport`,
`redact(exc: BaseException) -> str`, `configure_logging(data_dir, level)`,
and `DiagnosticsExport.describe() -> list[str]` / `.write(destination) -> Path`.
Treat these as planning interfaces. Bind fixed-file discovery to R86 and
settle the remaining §3 override, failure and cutover interactions before
finalizing signatures. T1 returns
one composed root/owner for T2, with agreed quiescence and operation-drain
signals, plus explicit preferences and an isolated registry/INI seam for tests.

**Tests.** Extend `tests/test_config_paths.py` and add planned
`tests/test_config_preferences.py`, `tests/test_application_migration.py`,
`tests/test_logging_redaction.py`, `tests/test_diagnostics_export.py`,
`tests/test_ui_first_run.py` and `tests/test_ui_settings.py`. Once M4 B lands,
list its exact CLI/UI test files and opt-in gates in the execution brief.

- [ ] Pin the R86/87 bootstrap and dotenv contracts in the brief. Record the
  approved behavior with an explicit root override, the non-secret dotenv
  lookup handoff, transfer inventory and cutover/rollback authority in the
  SPEC. Record exact source files and lock order after the M4 B handoff.
  Prepare synthetic root, credential and log canaries and a competing
  subprocess owner. No test or fixture work is authorized by this document
  preparation alone.
- [ ] RED for original filesystem behavior and new preferences. Pin current
  `test_effective_file_precedence_and_refresh`,
  `test_frozen_does_not_fall_back_to_project_env` and
  `test_production_gui_opens_without_key_or_provider`. Use an isolated
  per-user anchor, an absent or synthetic `HERE_ENV_FILE`, changed CWD,
  development/frozen flags, and nonempty or empty selectors. Cover explicit
  process/dotenv precedence. Add fixed-file missing/first-run, first save,
  malformed/future/inaccessible JSON left byte-identical, failure before
  replace, one-time QSettings import and restart without fallback.
- [ ] GREEN for preferences and keyless bootstrap. Resolve the fixed R86 file
  with the established per-user path conventions. Populate one immutable
  root context before constructing the controller and its dependent
  services. Update isolated/frozen smokes so the fixed file also sits under
  their temporary per-user anchor, independently of the test library and
  QSettings INI seam.
  Route first run and settings through Qt adapters and store only the
  Boolean credential availability in their view state. Verify default local
  mode, the R80 model, explicit overrides, and no provider call from bootstrap.
- [ ] RED for migration. Test content-hash or inventory drift, nested or
  aliased target, injected copy/hash/activation failure and cancellation,
  active capture/processing/recovery/import/export/delete, and a separate
  process racing to start work. Pin a successful cold restart from a changed
  CWD with the same fixed settings path, no JSON at the destination, and a
  new root selected without first run. Assert the old JSON bytes and root
  remain current after a fault before fixed-file replacement. Race an
  ordinary preference save across activation and assert the committed root
  and unrelated edits survive the next cold start. Test `HERE_DATA_DIR`
  override precedence and rollback separately. For R87, put a synthetic
  dotenv only at the prior source, leave the destination without a dotenv,
  and assert the same configuration is selected after migration/restart.
  Exercise explicit `HERE_ENV_FILE`, process-variable precedence and
  frozen/development fallbacks with separate synthetic inputs. Exercise R42
  suppression and R51 pending behavior across the moved catalog including
  M4 B's accepted inventory.
- [ ] GREEN for the accepted root change under the real shared owners.
  Verify one generation of SQLite, managed artifacts and required recovery
  evidence before updating `data_dir` by atomic replacement of the same
  fixed per-user file under the per-user write owner or equivalent
  revalidation. Exclude fixed settings and dotenv/credentials from the copy,
  while keeping the R87 credential lookup source stable. Compute disk usage
  from the accepted managed inventory and route explicit selected-meeting
  deletion through the composed `MemoryService`. Preserve pending replay and
  delete acknowledgement. Coordinate consumer invalidation and reopening
  with the approved runtime handoff, retaining old-root rollback. Gate
  publication on a protected quiescence protocol rather than a GUI snapshot.
- [ ] RED/GREEN for criterion 13 after the M4 B/M5 B handoff. Invoke the
  Settings deletion through the real composed owner, restart, and assert
  the transcript canary is absent from the catalog, FTS, persisted M4 B
  answers and caches, managed export temporaries and backups. Pin pending
  and complete suppression, R51 rollback on purger failure and the
  accepted inventory for the eventual purge. Use separate test evidence
  for deferred cross-group surfaces until the final accepted merge.
- [ ] RED for the log and diagnostics path. Seed keys and canaries in
  transcript, titles, participant names, questions and nested exceptions.
  Assert bounded rotations (10 MiB per file, three-file limit), no duplicate
  sinks through startup or an accepted root change, and exact ZIP listing
  and action. Exercise installed-like helper/smoke dispatch where it exists
  and the standalone `record_main` helper path before logging initializes.
  Keep CLI output separately covered.
- [ ] GREEN for one product log boundary and diagnostics export. Use
  classified errors and bounded structured fields. Audit existing CLI,
  application and UI loggers and the actual M4 B entrypoints. Verify that
  explicit actions and Qt jobs use the current root context. Keep ZIP and
  selected deletion wired to existing privacy authorities.
- [ ] Run named local focused and regression checks at the exact T1 commit.
  Future focus starts with
  `uv run --no-sync pytest -vv tests/test_config_paths.py tests/test_config_preferences.py tests/test_application_migration.py tests/test_logging_redaction.py tests/test_diagnostics_export.py tests/test_ui_first_run.py tests/test_ui_settings.py`.
  Log original RED causes, GREEN counts, scoped lint/type deltas and the
  independent review of T1. Return the shared files and exact owner/root
  interface to T2. Record separate unresolved fixtures or M4 B contracts.

## Task 2 — Tray, GUI instance, capture lock, startup and safe exit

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

- [ ] RED for default close, hide during active work, terminal indicator and
  safe `Salir`; tray opt-in for Open, New recording and Exit, including exit
  during capture/processing and a drained worker with queued callbacks. Cover
  approved minimized/first-run interaction. Use fake recording/network
  seams and check overlay and playback shutdown ordering.
- [ ] GREEN for tray and safe exit using T1 preferences and the existing
  application shutdown path. Account for active workers and tray availability
  under the approved visibility policy. Preserve Qt signals/threads and the
  same root through explicit commands, restore and quit.
- [ ] RED for two simultaneous GUI launches, stale owner/endpoint, and CLI
  coexistence. Verify only a restore intent goes through the IPC and
  secondary launch exits cleanly. GREEN using the approved per-user namespace
  and race handling, after internal helper/smoke dispatch and before duplicate
  root-bound startup work. Retain the Inno lifetime mutex.
- [ ] RED for CLI/GUI/standalone record contention and the shared root alias,
  inherited capture and helper startup errors, stop/cancellation and owner
  process death, and query commands alongside a live holder. Assert exclusion
  before devices open and release only after the actual owned native handles
  close. Verify the approved root-cutover fence against the same racing starts.
  GREEN at the common application capture seam. Keep native session and
  catalog ownership and the existing processing tail.
- [ ] RED for frozen per-user startup with a path containing spaces,
  `--minimized`, exactly one Run value, idempotent unset and dev refusal.
  Use an isolated registry API or hive. GREEN for the documented opt-in only.
  Preserve installer absence-of-autorun smoke and explicit no-capture/no-provider
  behavior at login. Verify `QtNetwork`/tray packaging resources without
  relaxing QtMultimedia or native SQLite checks.
- [ ] Run named local focused and regression checks at the exact T2 commit.
  Future focus starts with
  `uv run --no-sync pytest -vv tests/test_ui_tray.py tests/test_ui_single_instance.py tests/test_capture_lock.py tests/test_windows_startup.py tests/test_ui_lifecycle.py tests/test_application_controller.py tests/test_distribution_smoke.py`.
  Run the complete offscreen Windows suite on the integrated head. Record
  causal RED, GREEN, stalls/skips and exact independent review. Report package
  checks separately from the M5 C clean-machine certification.

## Post-M4 B reconciliation and group gates

- [ ] Pin the merged M4 B commit. Compare packaged entrypoint/Qt and native v2
  evidence, actual config and OP-scoped settings, private ask/extract
  preparation and cache identity, actual GUI/CLI composition and workers,
  and answer publication/delete acknowledgement. Resolve any divergence from
  [M4 B's contract](M4_PRODUCT_SPEC.md) before edits. Preserve R48 dependency
  injection and all existing pre-egress/post-verification R50 views.
- [ ] Review actual persisted claims, dependency inventory including uncited
  sources, R51 SQL purger registration, R82 ephemeral abstentions, R83
  ordered-evidence cache equivalence and R84 usage attribution. Confirm the
  exact schema/artifact/backup and native owner inventory consumed by migration
  and the final deletion canary. Obtain the M5 B/portability handoff for
  import/export jobs, temporary ownership and pending work. Carry accepted
  deltas forward without duplicating a migration, parser, or purge path.
- [ ] After implementation is authorized, update the normal group documentation
  and `ACCEPTANCE.md` as §10 and the milestone require. This preparation edits
  only this PLAN and the companion SPEC. A successful draft or local focus
  does not satisfy a group gate.
- [ ] Root coordinates the group PR, exact-head independent review, named
  evidence, Windows CI and applicable Windows package check, protected merge
  and DELIVERY entry per §7. R64 supersedes the Copilot step in R17/R20 for
  pending PRs, preserving the remaining gates. M5 B's §11 early work stays
  separate until its approved integration. M5 C owns installer/update evidence
  and the milestone's 1.0.0 version.
