# M5 settings and Windows runtime specification

Provisional preparation against `main` at
`298cc4b7ee88fc32573a26a87924dabbe40813cf`. PR #32 delivered M4 A and PR #33
merged the M4 B documentary contract. This draft also reconciles the reviewed
M4 B candidate `d852d967c1ea18a9f901751b55329181a2691b29` from
[PR #34](https://github.com/srodriguez-lefebre/here/pull/34), still open with
hosted Windows CI and merge pending at this checkpoint. The hosted Windows
package check passed for the exact reviewed candidate. CLAUDE §11 permits
this documentation work in parallel.
Implementation waits for M4 closeout, reconciliation against its merged source,
and merge of the M5 A documentary adjustment under R14. R20 superseded the
planning-only pause in R15. See [milestone criteria 1–9 and 13](../MILESTONE_5_PLAN.md)
and [the product design](PRODUCT_DESIGN.md#7-hito-5--producto-cotidiano).

## Intent and scope

Make local storage, network use and Windows background behavior visible and
controllable. The existing M5 design covers versioned non-secret preferences,
first run, a verified root change, disk usage and integral deletion, local logs
and opt-in diagnostics, and the Windows tray, instance, capture and startup
controls. Preserve the existing capture, overlay, recovery, search, playback and
grounded-intelligence contracts. M5 B owns the portable package and M5 C owns
release certification and the milestone version. This preparation adds no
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

## Reviewed M4 B candidate handoff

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
- **Windows package candidate.** PR #34 sets project and wheel version
  `0.5.0`. `scripts/build_windows.ps1` installs that wheel into the
  pinned CPython 3.13.15 AMD64 build and passes the version to Inno Setup.
  `scripts/windows_notices.py` emits versioned notices and the portable ZIP.
  The hosted workflow selects the setup executable for smoke and publishes
  the versioned artifact. Keep
  QtMultimedia, SQLite v2 DLL provenance and stock fallback, trusted
  helper dispatch and the no-automatic-startup assertion. Earlier local
  suite, type and R19 provider evidence retain their individual source
  pins. The candidate installer and portable bundle passed the hosted
  package check on #34.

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
Configured non-secret preferences and legacy provider settings must resolve once
for each explicit operation, including lookup, generation, repair and persistence
where M4 B uses that operation. Existing explicit model overrides and the R80
request shape remain supported.

R87 preserves the effective dotenv source in use before an explicit library
move across restart and a change of CWD. For implicit lookup, this includes
the former library's `.env` and the development repository-root `.env` when
it was the effective fallback. Frozen builds keep their existing user-file
behavior without a repository fallback. A different `.env` already present
in the destination does not silently replace the prior implicit source.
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
Invalid JSON, inaccessible settings and future schema versions surface
`SettingsUnreadable`, retain the original bytes and use safe session defaults
for preferences. The startup outcome for an unreadable root selection remains
an explicit decision below. First run is driven by absence of the fixed file.
A successful root move does not repeat first run. On first
successful creation, import the valid legacy QSettings accent once in the Qt
adapter and persist the non-secret value in JSON. A failed save can be retried
without consuming the migration. A valid JSON accent takes precedence on restart
and subsequent changes save it in JSON. Keep the legacy INI isolation seam
pending the compatibility decision below. It remains distinct from R86.

The first-run page describes the effective library and session paths, local
recording and recovery, and the existing explicit operations that send audio
or text to OpenAI. Credential status is available/absent only. Dismissing first
run persists settings. The library, local intelligence, recovery and
diagnostics must start without credentials. Provider-bound transcription,
retry and intelligence retain their current explicit credential checks. No new
credential editor or automatic provider activity belongs to this group.

## Data-root migration, recovery and deletion

`MigrateDataRoot` is an explicit application operation with progress and
cancellation. Under the approved ownership protocol, it first blocks new
conflicting operations and proves quiescence of capture, processing, recovery
publication, import, export and deletion before the copy. A GUI busy snapshot
alone cannot establish that across CLI processes. Resolve source/destination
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
the catalog references it. Pending operations and unrecognized material need the
explicit migration contract below. Revalidate the staged target and its hashes
before atomically replacing the fixed R86 file with the verified `data_dir`.
This write is the durable activation for launches without an explicit root
override. Exclude the fixed settings file from the copy even when it lies
inside the source root. The migrated library receives neither a settings
copy nor credentials. A pre-cutover failure or cancellation keeps the original
settings bytes and old root operational, with the partial destination
ineligible for automatic selection. After the commit, a normal cold start
discovers the verified destination through the same fixed file. Keep the old
root intact at cutover and after a failed move, with no automatic cleanup.
A later confirmed meeting deletion follows R88 below.

R42 suppression must survive before visibility resumes. Reuse the canonical
R50 lock-before-BEGIN view, registry parser and alias resolution. Preserve
R51's SQL-only derived purge inside final cleanup and R52's root/native leases,
release acknowledgement and pending replay. Settings offers disk usage for
library, managed audio and backups and calls the same `MemoryService.delete_meeting`
for selected meetings. Retention remains indefinite with manual deletion.

### R88 — Deletion after a successful move

When the user confirms deletion of a selected meeting in Settings, delete
that meeting from the active library and from the retained migration source
whose managed ownership and relation to that move Here can verify. Preserve
the retained source at cutover and until this confirmed action. The existing
integral deletion path owns the operation in each verified location. Apply
R42 suppression and the guarded R50 view, R51 cleanup and R52 leases and
replay, including R85 dependencies from both cited and uncited sources.

Prove that the retained root and the meeting's material belong to the
migration before mutating the source. A marker, path, filename or missing
SQL row alone supplies no proof. Limit deletion to the selected meeting
and its managed derivatives. Leave the roots themselves, unrelated data,
external paths and the existing R87 dotenv source intact.

If ownership or cleanup of a registered copy cannot be confirmed, report
that copy as pending and retry under the existing authorities. The meeting
stays suppressed in the active library while cleanup is pending. Keep a
superseded generation unavailable for reactivation while ownership,
suppression or cleanup remains unverified. Report completion and certify the criterion 13
canary only after cleanup is verified in both managed locations. R88
authorizes this deletion scope. Post-cutover rollback remains a separate
open decision.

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
  recording or contacts the provider. Preserve QtMultimedia, R75/R76 native
  provenance/fallback and packaged helper/smoke ordering when introducing
  QtNetwork or tray support.

## Decisions to resolve before dependent implementation

These decisions affect placement, retention, privacy, visible behavior or
cross-process authority under CLAUDE §3. This draft leaves them open.

1. **Unreadable selection.** If there is no authoritative process override,
   decide between pausing root-bound startup for explicit resolution and
   opening a verified last-known library read-only with a visible error, if
   such a root can be established. Preserve the original settings bytes and
   prevent automatic writes to a guessed library. Confirm fixed-anchor
   behavior when Windows supplies an empty per-user environment value, using
   the existing per-user resolver as the baseline. Isolate frozen and automated
   checks with a temporary per-user anchor independently of the test data
   root or INI override.
2. **Configuration handoff on root change.** Confirm how to represent the
   non-secret reference needed for implicit R87 continuity through restart
   and rollback within the accepted format. Resolve how process/dotenv and
   JSON non-secret intelligence preferences interact and how the existing
   INI override participates in one-time accent migration. Preserve current
   override precedence, consent and operation pinning.
3. **Inventory and post-activation rollback.** Define the managed relative
   assets and recovery markers that must follow the snapshot. For unknown
   entries, decide whether to refuse the move or leave them at the source
   when completeness can still be proved. Resolve pending operations under
   their existing owner or block the move until they finish. Decide whether
   Settings can reactivate a retained source only before any new target
   writes or can also offer a separately authorized, verified recovery after
   new work or suppression at the target. Prevent accidental reactivation
   of a superseded generation and exposure of content suppressed at the
   active root.
4. **Concurrency and startup behavior.** Agree on the cross-process fence,
   enrollment of CLI/GUI and import/export owners, order relative to existing
   leases, and handling of already-running or older binaries that cannot
   honor the fence. Confirm how switching the loaded desktop to the new root
   invalidates old workers/playback and whether in-process reopening or a
   controlled restart is authorized. Confirm single-instance namespace and
   minimized-login behavior with tray disabled, pending first run, or unavailable
   tray support. Those choices must preserve default exit and visibility.

## Recheck after M4 B merges

Pin the merged M4 B commit and compare its source and packaging delta against
`d852d967c1ea18a9f901751b55329181a2691b29`. Confirm the exact hosted CI and Windows
package receipts, including QtMultimedia, SQLite v2 smoke and installer checks.
Review any changed settings, composition, worker/ACK, guarded publication,
storage or purge behavior before freezing the M5 A implementation brief.
Confirm the M5 B ownership handoff for backups and portable temporaries used
in the final deletion canary. M5 C owns final installer/update certification.

## Acceptance

Use synthetic data, Qt offscreen and separate temporary settings/roots, registry
and subprocess fixtures. Verify legacy environment precedence, CWD/frozen
isolation, unreadable-file preservation, one-time accent migration, keyless
first run and explicit credential status. Verify the fixed R86 file at the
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
process variables override that file, and frozen mode never uses the
repository fallback. Assert that files and settings gain no copied dotenv
contents or credentials. Exercise rollback and reject redirect, collision,
active-owner and installed-directory destinations. For the installed
directory or a child, assert zero staging or copy writes and unchanged
settings.

Select a meeting for deletion through Settings and restart. The controlled
transcript canary must be absent from the catalog and FTS, M4 B answers and
caches, managed export temporaries and backups under the accepted ownership
inventory. For R88, move a synthetic library from a verifiable managed
source, restart on the new root and confirm deletion of one meeting in
Settings. Verify the canary is absent in both locations after completion.
Check that an unrelated meeting, external material and the original dotenv
source remain intact. Failure to prove ownership or to complete cleanup of
a registered copy stays visible as pending, keeps the active meeting
suppressed and blocks reactivation of the old generation. Exercise an
ordinary cleanup failure followed by a retry and verify the canary only
after the retry succeeds.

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
