# M5 settings and Windows runtime specification

Based on `main` at `ad110ccf8424bce9fceca25b518ab3388c738999`, the
2026-11-30 merge of [PR #34](https://github.com/srodriguez-lefebre/here/pull/34)
that closed M4. The merged tree is identical to the independently reviewed
`d852d967c1ea18a9f901751b55329181a2691b29`. The
[handoff evidence](../MILESTONE_5_PLAN.md#qué-dejan-m1-a-m4-y-qué-falta)
records green Windows CI and packaging, and the separately scoped R19
smoke. M5 A implementation starts after this documentary adjustment
merges under R14. R20 superseded the planning-only pause in R15. See
[milestone criteria 1–9 and 13](../MILESTONE_5_PLAN.md) and
[the product design](PRODUCT_DESIGN.md#7-hito-5--producto-cotidiano).

## Intent and scope

Make local storage, network use and Windows background behavior visible and
controllable. The existing M5 design covers versioned non-secret preferences,
first run, a verified root change, disk usage and integral deletion, local logs
and opt-in diagnostics, and the Windows tray, instance, capture and startup
controls. Preserve the existing capture, overlay, recovery, search, playback and
grounded-intelligence contracts. M5 B owns the portable package and M5 C owns
release certification and the milestone version. This specification adds no
implementation or acceptance evidence.

## Verified baseline

| Surface | Behavior at the preparation base |
| --- | --- |
| Storage selection | `src/config/paths.py` chooses a nonempty process `HERE_DATA_DIR` with `expanduser()`, otherwise `%LOCALAPPDATA%\here` or the Windows home fallback if the environment value is empty. XDG and the home fallback remain available for non-product test environments. The normal Windows default is independent of CWD. Current explicit relative path overrides retain their path semantics. |
| Environment selection | One file from explicit `HERE_ENV_FILE` when present, including current empty and missing override behavior. Otherwise use the selected root's `.env` when present or when frozen. A development build may fall back to the repository-root `.env`, independent of CWD. `Settings` accepts process environment over that file. The default `TRANSCRIPTIONS_DIR` is `<data_dir>/sessions`; process or dotenv overrides and explicit CLI destinations may select another location. |
| Settings and secrets | `src/config/settings.py` reads `OPENAI_API_KEY` as optional `SecretStr` and requires it only at existing explicit provider boundaries. Operation-scoped `settings_operation` shares configuration across nested reads and refreshes for a new operation. The factory intelligence mode is `local`, the provider model is `gpt-6-luna` under R80, and the adapter sets effort `none` for that model. M4 A gates provider egress and result publication with fresh R50 validation. Changing a preference grants no provider consent. |
| Presentation preferences | `VisualPreferences` uses `QSettings("here", "here")`, key `visual/accent`, default `#6c63ff`. GUI `HERE_SETTINGS_FILE` selects the existing QSettings INI seam used by synthetic and packaged checks. Its presence currently says nothing about a JSON store, first-run completion or the library root. Overlay position remains ephemeral. |
| Shared catalog | `create_default_controller(memory_service=...)` and the default processor share the accepted memory owner. `ApplicationUiAdapter` obtains that owner or the explicitly injected backend. Search connections use its `data_dir`, and recovery receives the same memory owner together with the actual session root. CLI surfaces also compose memory and recovery from their configured paths. R48 protects injected roots and rejects opportunistic fallback to another catalog. |
| Desktop lifecycle | `MainWindow.closeEvent` hides active work and sends idle close to `HereDesktop.request_exit()`. Hidden terminal work exits after the overlay indicator. Explicit `Salir` invokes stop-and-process where applicable, drains tracked background jobs and waits for `worker_complete` before quit. The bridge, delete ACK and playback shutdown already own their teardown. |
| Windows packaging | `gui_main` and `cli_main` dispatch the trusted audio helper and `--smoke-check` before product bootstrap, then hold `ApplicationMutex` from `src/distribution.py` for Inno's lifetime exclusion. `record_main` dispatches the trusted helper and delegates to `record_app` directly. The installer lifetime guard permits concurrent launches. GUI instance IPC has a separate role. The PyInstaller onedir installer and portable bundle include QtMultimedia and validated WAV playback, Qt platform resources, audited inventory and native SQLite v2 acceleration from R75/R76. The canonical Python path remains available, including in the wheel. The frozen smoke and installer assert no install-created `here` Run value or Startup shortcut, and no hardware or provider activity in smoke. |

## Merged M4 B handoff

- **Composition and operation settings.** `ProductIntelligence` binds
  `SearchService` and `AnswerStore` to the same `MemoryService` catalog.
  `ApplicationUiAdapter` uses the injected or controller-owned memory
  service. CLI ask and extract share one memory owner for scope resolution,
  execution and presentation. Rebuild or restart catalog consumers together
  on the new root and pass the effective sessions path to recovery. Explicit
  external session paths retain their authority. Keep ask/extract local by
  default and retain explicit provider
  selection, operation-scoped settings and the provider credential check even
  on a cache hit. Preserve separate fresh R50 checks before each provider
  transmission, after verification and at guarded presentation. Provider
  network I/O stays outside the R50 read.
- **Durable answers and cache.** The existing `grounded_answers` migration
  stores answers, claims and passive citations. R85 atomically saves the
  canonical distinct `(meeting_id, revision_id, content_hash)` inventory
  in `answers.source_inventory_json`, including uncited context admitted to
  the answer. Revision activation uses SQLite `json_each` to mark affected
  answers `historical`. A historical answer remains subject to R50
  visibility checks and cannot satisfy a cache hit. Integral deletion uses
  the existing R51 SQL-only purge in the cleanup transaction for both
  inventoried and cited dependencies. R83's cache key separately hashes
  the canonical request, provider/model, prompt and schema versions, ordered
  evidence identity (including segment IDs and hashes) and coverage.
  Preserve the SQLite snapshot, active selections and both contracts at
  cutover. R82 abstentions stay transient. R84 usage remains nullable
  accepted-attempt metadata, including accepted repair, with zero preserved
  and cost absent without authoritative pricing.
- **Qt and CLI boundaries.** `HereDesktop` owns the `BackgroundJobs` queue
  and the delete acknowledgement. Its MainWindow invalidates affected
  intelligence, library and playback state before acknowledging release.
  Qt correlates results with the current request and cancels or discards
  stale work after a scope change. Cutover and safe exit must honor pending
  cancellation and the product's pre-commit arbitration, then drain jobs
  before disposing of owners or widgets. Provider notice acknowledgement
  remains session-only. CLI JSON exposes the existing result, coverage,
  cache and guarded citation fields, with null or zero timestamps unchanged.
  The public output omits private answer IDs, audio paths, usage internals,
  credentials and raw provider payloads. Preserve the redacted error path
  and keep questions, quotes and intentional result output out of logs and
  diagnostic ZIPs.
- **Windows package baseline.** PR #34 sets project and wheel version
  `0.5.0`. `scripts/build_windows.ps1` installs that wheel into the
  pinned CPython 3.13.15 AMD64 build and passes the version to Inno Setup.
  `scripts/windows_notices.py` emits versioned notices and the portable ZIP.
  The hosted workflow selects the setup executable for smoke and publishes
  the versioned artifact. Keep
  QtMultimedia, SQLite v2 DLL provenance and stock fallback, trusted
  helper dispatch and the no-automatic-startup assertion. Earlier local
  suite, type and R19 provider evidence retain their individual source
  pins. The `0.5.0` installer and portable bundle passed the exact-head
  hosted package check on #34.

## Preferences and first run

R86 fixes the Windows per-user preference location at
`%LOCALAPPDATA%\here\settings.json`. It remains there after a data-root change.
R86 supersedes the earlier placement clause in milestone criterion 2. Read
the fixed file before composing root-bound services. A nonempty process
`HERE_DATA_DIR` keeps its existing authority as the explicit runtime override.
Otherwise use the stored `data_dir`, with null selecting the current platform
default. The JSON location is independent of the active library and the
legacy INI selector. Keep implicit application paths independent of CWD.

The versioned file contains `schema_version`, `data_dir`, `accent`,
`close_to_tray=false`, `launch_at_login=false`, `intelligence_mode="local"`,
`intelligence_model`, `log_level="INFO"` and `retention="manual"`. A missing model
selection uses the R80 default. Store only non-secret preferences in this file.
Resolve non-secret preferences and provider configuration once per explicit
operation, including cache lookup, generation, repair and persistence. Keep
the existing precedence for explicit process and dotenv configuration.
Use non-secret preferences with the existing local default and the R80
`gpt-6-luna` default and request shape. Provider use still requires the
existing explicit selection and consent.

R87 preserves the effective dotenv source in use before an explicit library
move across restart and a change of CWD. For implicit lookup, this includes
the former library's `.env` and the development repository-root `.env` when
it was the effective fallback during development. Under R94, if the
repository fallback was the only implicit source at a development move,
the first installed or frozen launch uses the user `.env`. If that file
is absent, credentials from implicit dotenv lookup are absent. An installed
launch reads the repository `.env` only by explicit selection. A legitimate
prior implicit user source continues under R87, even if the destination
has a different `.env`.
Under R96, an installed launch uses the user `.env` when historical
development settings retain only a dotenv path without verifiable
provenance. Verifiable relocation receipts can establish the prior source
even when the preference itself contains only a path. Apply R87 and R94
when the provenance is verified. The operator may select the old path
explicitly via `HERE_ENV_FILE`. Installed startup resolves the source
without inspecting the old library or rewriting `settings.json`.
The `HERE_ENV_FILE` currently present in the process keeps priority,
including the existing behavior for empty or missing explicit choices.
R87 grants no authority to restore an explicit override that the operator
has deliberately removed. Individual process variables continue to
override values from the selected file. Reload values at the existing
operation boundary. The move copies no dotenv file or credentials, and
settings, logs and receipts contain no credential values.

Write an owned temporary sibling, flush and fsync it, and replace on the same
volume. All writers to the fixed file, including migration and ordinary accent
or settings saves, must coordinate across roots with a per-user write owner
or equivalent revalidation. A stale preference snapshot must never restore
the old `data_dir` or discard unrelated committed preference updates.
Use the existing path validation/staging conventions for managed writes.
`src/output/paths.py` supplies guards and staging, while an ordinary text write
through it supplies no fsync guarantee. `PreferencesService` stays Qt-free.
Invalid JSON, inaccessible settings and future schema versions surface a
clear `SettingsUnreadable` error and preserve the file byte-for-byte. Safe
session defaults can cover presentation. Until a valid explicit override
or an authorized root is available, withhold all root-dependent I/O,
including catalog, recovery and root-bound log initialization. First run is
driven by absence of the fixed file.
A successful root move does not repeat first run. On first
successful creation, import the valid legacy QSettings accent once in the Qt
adapter and persist the non-secret value in JSON. A failed save can be retried
without consuming the migration. A valid JSON accent takes precedence on restart
and subsequent changes save it in JSON. Keep the legacy INI selector for
the existing QSettings compatibility and isolation seam, separate from the
fixed JSON location.

The first-run page describes the effective library and session paths, local
recording and recovery, and the existing explicit operations that send audio
or text to OpenAI. Credential status is available/absent only. Dismissing first
run persists settings. The library, local intelligence, recovery and
diagnostics must start without credentials. Provider-bound transcription,
retry and intelligence retain their current explicit credential checks. No new
credential editor or automatic provider activity belongs to this group.

## Data-root migration, recovery and deletion

`MigrateDataRoot` is an explicit application operation with progress and
cancellation. First block new conflicting operations and prove quiescence
of capture, processing, recovery publication, import, export and deletion
through their existing owners across processes. If a conflicting owner
cannot drain cooperatively or quiescence cannot be proved, report the
move as blocked and leave the current root in use. Never terminate a
process to obtain migration ownership. Resolve source and destination
authority and aliases before accessing content. When a nonempty `HERE_DATA_DIR`
prevents activation of the requested root, return a blocked result before
copying anything or writing the fixed settings file. The current effective
root and override stay in force. Report an active relocation only after
verified activation. Reject a writable data root at or inside the installed
application directory before creating staging, copying or activating it,
including a target that resolves there through an alias. This is the
placement rule in [Product Design §7](PRODUCT_DESIGN.md#7-hito-5--producto-cotidiano).
Treat UNC and synchronized-location warnings separately from destination
validation and ownership proof. Preserve the accepted ordering for catalog
and native owners, Windows redirect and hardlink checks, and the existing
policy for unknown or externally owned material. Positive path validation
uses `src/output/paths.py` and accepted catalog/native boundaries.

Move the library as one verified generation. Use a coherent SQLite snapshot
under accepted catalog ownership that accounts for WAL or rollback journaling.
The managed inventory must preserve identities, revisions, active selections,
timestamps, participants, audio links, backups, the `.deletions` registry and
its exact-origin evidence, and recovery staging/markers required by the final
accepted ownership rules. Preserve relative managed references and known
external provenance. Explicit external session roots, CLI destinations and
import origins remain configured and in place under their existing ownership
rules. The migration inventory cannot follow an external tree merely because
the catalog references it. Leave material outside the managed inventory in
place and block the move if its exclusion prevents verification. Resolve
pending work through its current owner or block until it settles.
Revalidate the staged target and its hashes
before atomically replacing the fixed R86 file with the verified `data_dir`.
This write is the durable activation for launches without an explicit root
override. Exclude the fixed settings file from the copy even when it lies
inside the source root. The migrated library receives neither a settings
copy nor credentials. A failure or cancellation before activation rolls back
the move, keeping the original settings bytes and old root operational and
leaving the partial destination ineligible for automatic selection.
Invalidate and drain old-root work and dispose of its consumers before
the new root becomes available. A cold start reads the verified destination
from the same fixed file. Keep the old root intact after either outcome,
with no automatic cleanup. There is no post-activation rollback that
repoints Settings to the retained copy. A later confirmed meeting deletion
follows R88, R91 and R95 below.

R42 suppression must survive before visibility resumes. Reuse the canonical
R50 lock-before-BEGIN view, registry parser and alias resolution. Preserve
R51's SQL-only derived purge inside final cleanup and R52's root/native leases,
release acknowledgement and pending replay. Settings offers disk usage for
library, managed audio and backups and calls the same `MemoryService.delete_meeting`
for selected meetings. Retention remains indefinite with manual deletion.

### R88, R91 and R95 — Confirmed deletion of a selected meeting

Preserve the chain of successful library moves and their retained copies at
cutover. When the user confirms deletion of a selected meeting in Settings,
delete that meeting from the active library and every retained managed copy
whose ownership and relationship to the chain Here can verify. After
A → B → C, this includes C, B and A. The existing
integral deletion path owns the operation in each verified location. Apply
R42 suppression and the guarded R50 view, R51 cleanup and R52 leases and
replay, including R85 dependencies from both cited and uncited sources.

Prove that each retained root and the meeting's material in that root belong
to the migration chain before modifying that copy. A marker, path, filename
or missing SQL row alone supplies no proof. R95 also covers the original
audio and transcript of the recording Here created in `sessions`. Verify
ownership of the native originals in the active library and each retained
managed copy before deleting them. If proof is missing for an original
of a recording Here created, report that copy as pending. Preserve
imported and unrelated originals, the roots themselves, external paths
and the R87 dotenv source. R93 governs the separate whole-library action.

If ownership or cleanup of a registered copy cannot be confirmed, report
that copy as pending and retry under the existing authorities. The meeting
stays suppressed in the active library while cleanup is pending. Keep a
superseded generation unavailable for reactivation while ownership,
suppression or cleanup remains unverified. Report completion and certify
the criterion 13 canary only after cleanup is verified in the active library
and all registered copies, including the approved portability and backup
inventory.

## Logs and diagnostic export

Configure the product GUI and CLI log boundary once, including standalone
`record_main`, after the dispatch paths that each entry uses. The planned
sink is `<data_dir>/logs/here.log` with INFO default and the M5 limit of
10 MiB per file and three files. Use operation IDs, stage, error type and
bounded aggregates. Sanitize exception messages and causes, including captures
from existing CLI, application and UI logging paths. Transcript, questions,
prompt data, participant/title strings, headers, file paths from untrusted
errors and credentials must not reach the logs. Preserve intentional CLI
output contracts separately from the logging sink. Root changes must not
produce duplicate sinks or route new operation logs to an old root.

Diagnostic ZIP creation is an explicit action with a preview of the exact
contents. The existing scope is redacted logs, the data-root field only from
settings, versions and device names. Exclude sessions, provider data, `.env`
and credentials. Apply the same diagnostics and log policy to the reviewed
M4 B ask/extract paths. M5 B portable exports use a separate manifest and
archive.

## Windows runtime

- `close_to_tray=false` retains idle exit, hide during active work and hidden
  terminal exit after the overlay. `true` keeps the app available via Open,
  New recording and Exit in the tray. Work remains visible through the current
  overlay. Exit from any surface reuses `HereDesktop.request_exit()` and its
  worker-complete, background-job, playback and cancellation ordering.
- A GUI-only `QLocalServer`/`QLocalSocket` instance owner restores the existing
  window for a second launch, including launch contention, and the second GUI
  returns success. The current Inno mutex and trusted helper dispatch retain
  their separate roles. CLI queries continue to coexist. Restore IPC carries
  only restore intent and cannot start recording or provider work.
- The documented capture-lock default is `<data_dir>/.locks/capture.lock` with
  an OS file lease, using the current `src/output/ownership.py` primitives
  where compatible. The public GUI and CLI recording paths converge at
  controller `start`, including the standalone `record` entry. Hold the shared
  lease before opening devices and until capture resources close or the owned
  helper is reaped. File existence is insufficient to establish a live holder.
  Existing `.capture_owners/<capture_id>.lock` and catalog owners still protect
  individual recoverable content and publication. The recording exclusion
  has no authority over delete, import, migration or recovery. Queries take
  no capture lease.
- `launch_at_login` remains off by default and reversible. The planned opt-in
  is one current-user `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`
  value `here` containing the quoted frozen executable path and `--minimized`.
  Development builds refuse registration. Install and ordinary startup stay
  opt-in, the existing no-autorun smoke remains, and login never starts
  recording or contacts the provider. Preserve normal startup visibility
  when first run needs attention, tray residence is off or a tray is
  unavailable. Preserve QtMultimedia, R75/R76 native provenance/fallback
  and packaged helper/smoke ordering when introducing QtNetwork or tray
  support.

## Implementation boundaries and ownership

The implementation brief records the non-secret R87 source reference and
the coordination of writers and lock order across processes. Keep the
reference independent of the active root and keep the fixed R86 file
independent of the INI selector. Resolve the Windows per-user anchor using
the existing per-user resolver and isolate tests with a temporary anchor.
Preserve supplied root injection under R48 and the existing defaults under
T2. Follow CLAUDE §3 if implementation requires a change outside the
approved behavior.

M5 B supplies the verified inventory and evidence for portable temporaries
and managed backups. Use that handoff together with the existing R51 purge
and R88/R91 ownership rules when verifying criterion 13. M5 C owns final
installer and update certification.

## Acceptance

Use synthetic data, Qt offscreen and separate temporary settings/roots, registry
and subprocess fixtures. Verify legacy environment precedence, CWD/frozen
isolation, unreadable-file preservation and a clear error. Assert zero
root-dependent I/O without a valid override or authorized root, and check
that an authorized override works without replacing the unreadable file.
Verify one-time accent migration, keyless first run and explicit credential
status. Verify the fixed R86 file at the
same path before and after cutover from the default root, with no copy at the
destination. Restart in a new process and CWD. With a conflicting
`HERE_DATA_DIR`, assert the move is blocked before copying or saving and the
original root remains active. Verify external roots remain in place and the
managed source remains intact after success and failure. Inject failure
before fixed-file replacement. Race a second settings writer across
cutover and verify that both the activated root and unrelated preference
edits survive. In separate synthetic R87 cases, start with the prior
library `.env` or, in development, the repository fallback. Put distinct
synthetic values in an already-present destination `.env`. Restart from a
different CWD and verify that the prior source still supplies its values.
Verify that a currently explicit `HERE_ENV_FILE` selects its own source,
and process variables override that file. For R94, migrate in development
with only the repository fallback, then launch frozen with the user `.env`
present and absent in separate cases. Assert user-file selection or absent
dotenv credential respectively, and verify explicit repository selection
through `HERE_ENV_FILE`. Keep a verified prior implicit user source as an
R87 control. Assert that files and settings gain no copied dotenv
contents or credentials. Exercise failure and cancellation before
activation, and verify a blocked migration leaves other processes running.
Reject redirect, collision, unresolved active-owner and installed-directory
destinations. For the installed directory or a child, assert zero staging
or copy writes and unchanged settings.

Select a meeting for deletion through Settings and restart. The controlled
transcript canary must be absent from the catalog and FTS, M4 B answers and
caches, managed export temporaries and backups under the accepted ownership
inventory. For R88 and R91, move a synthetic library A → B → C, cold
restart on C and confirm deletion of one meeting in Settings. Verify the
canary is absent in C, B and A after completion. Keep A → B as a
single-move control and verify cleanup in B and A. Check that an unrelated
meeting, external material and the original dotenv source remain intact.
For R95, check that the confirmed action removes the verified native
audio and transcript originals in C, B and A. Keep imported and unrelated
originals as controls. Exercise missing ownership proof for a native
recording copy and verify pending status and preservation of the file.
Failure to prove ownership or to complete cleanup of any registered copy
stays visible as pending, keeps the active meeting suppressed and blocks
reactivation of the affected superseded generation. Exercise an ordinary
cleanup failure followed by a retry and verify the canary only after
cleanup is verified in all registered copies.

Seed separate canaries across capture, search, ask, export and deletion
to verify the log limits and exact diagnostic ZIP member list without
leaking canaries. Exercise tray/default close, GUI restore
race, native device lease contention and safe handoff, and frozen-only per-user
startup. The Windows CI and package checks must run on the final exact head.

## Technical references

- [QLocalServer](https://doc.qt.io/qtforpython-6/PySide6/QtNetwork/QLocalServer.html)
  for the planned single-instance IPC.
- [Loguru file sinks](https://loguru.readthedocs.io/en/stable/api/logger.html#file)
  for size rotation and retention.
- [Windows Run registry keys](https://learn.microsoft.com/windows/win32/setupapi/run-and-runonce-registry-keys)
  for per-user startup.
