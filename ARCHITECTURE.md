# Architecture

## Overview

`here` records audio, transcribes it, and writes a structured session artifact
folder.

The interval transcription flow follows these steps.

1. An interface creates the application controller and starts a recording.
2. Recording backend captures microphone, system audio, or both.
3. Capture writes its primary WAV before offering blocks to live processing.
4. Live processing cuts chunks near silence, normalizes/mixes audio, and
   transcribes chunks in the background.
5. Once recording ends, output creates a recoverable session folder and
   materializes normalized/mixed `audio.wav`.
6. If live processing fails or exceeds its queue budget, the application layer
   can send the recoverable audio to OpenAI for full-session transcription.
7. Output writing creates completed or failed artifacts.

## Integrated Windows Preview

The desktop passes project settings to `StartRequest`.
The initial desktop choice is `audio_only`. Both `audio_only` and `local` keep
their network-free policy through journal recovery. Local transcription runs
the user-configured whisper.cpp child after stop. `deferred` sends the saved
audio after stop. `live` and `realtime` implement the same `LivePipeline`
contract.

En **Tiempo real**, `DualRealtimePipeline` entrega cada bloque primero a
`LiveTranscriptionController`. Sus intervalos configurables producen el texto
definitivo y los metadatos de hablantes con `gpt-4o-transcribe-diarize` por
defecto. En paralelo, `LiveDictationFeed` usa `gpt-live-transcribe` con
`language="es"` y una indicación de español rioplatense. Cada fuente tiene
su propio remuestreador continuo, conexión y límites de turno. Solo el
micrófono recibe ganancia automática. El cliente ordena los resultados
por turno dentro de cada canal y conserva los parciales del otro canal.
Si falla el dictado, la transcripción por intervalos puede continuar.

The [assistant](docs/development/HERE_ASSISTANT.md) receives new text from
`AssistantSession`, which removes the previously confirmed prefix. Only
confirmed text can trigger cards. Project recall excludes
meetings with any private mark. Optional online lookups use a detected query.
Here Dev has separate project permissions for task recall (up to eight
phrases of 160 characters each) and automatic live memory updates (up to
six unresolved sentences of 240 characters each). Both share the hourly
request budget and use only confirmed speech from the current recording.

The [project store](docs/development/HERE_PROJECTS.md) adds membership in catalog
migration 4 after the managed backup of an existing catalog. Unassigned
meetings appear in General. Highlights reference the original audio timeline.

## Main Modules

- `application/`: interface-independent lifecycle, commands, events, processing,
  recovery, and the production composition root.
- `cli.py`: secondary input adapter. It delegates recording lifecycle to the
  application controller.
- `recording/`: platform-specific capture and Windows diagnostics.
- `live_processing.py`: live chunk generation, transcription workers, and
  live chunk metadata.
- `audio/`: mixing, chunk planning, silence boundary selection, and text merge.
- `transcription/`: OpenAI client, offline transcription service, and segment
  timeline merge.
- `output/`: Pydantic metadata models, Markdown rendering, and session artifact
  writing.
- `memory/`: immutable catalog DTOs, operation-owned SQLite connections, numbered
  migrations with managed backups, an explicit transaction repository, validated
  artifact ingestion and local revision publication/reconciliation. Scoped fixes
  through round 3 and the combined group-fix wave are integrated at `7bfd0cb`.
  The final 26-case group/recovery focus passes; the earlier 940/seven-skip full
  belongs to `8087e25`. New full 3 has eight capture-recovery test-wrapper failures,
  945 passes/seven skips, now historical. Test-only correction `ef70f78` passes
  its 13-case focus and full 4: 953 passed/seven skips in 358.94s, both wheel
  smokes passing on unchanged source. Final technical review APPROVED source,
  fixture and docs `8845877` at that historical checkpoint. Final sourcec59ae33
  adds the accepted Copilot corrections; exact-head Windows980/2/package and
  received Copilot close those hosted gates in merge53712c5 (PR21).
- `intelligence/`: scoped retrieval, local extraction, an optional structured
  provider adapter, and citation verification.
- `ui/`: Qt Widgets presentation, the live-logo overlay, and the single adapter
  from visual actions to the application contract.

## Windows Presentation Layer

Windows distribution starts with the locked noneditable release wheel installed into
a dedicated CPython 3.13.15 AMD64 build environment. PyInstaller creates windowed
`here.exe` and console `here-cli.exe` sharing one inspectable `_internal` directory.
The fixed audio child dispatch runs before Qt/provider bootstrap and uses the
console sibling with bounded pipes and process ownership. The parent starts the
audio helper with an environment that excludes provider credential variables.
A Windows lifetime
mutex lets the per-user Inno Setup installer refuse replacement while here runs.

The [Here Dev shortcut](README.md#here-dev-on-windows) runs
`pythonw -I -B -X utf8 -m here.dev` from an editable checkout. Before
`gui_main()`, `prepare_profile()` checks for overlap with the installed
library and pins storage, settings and the single-instance anchor to
`%LOCALAPPDATA%\Here Dev`. Dev uses its own Windows mutex. If the process
has no API key and the Dev `.env` is absent, `Settings` inherits only the
key from the default user `.env`. Permissions stay in the active profile.

In Here Dev, `AssistantSession` routes the **Asistencia** toggle and the
preferences dialog through the same project settings update. The toggle
changes only `enabled`. A preference change clears queued fragments so
new permissions apply only to new speech. Live cards require `live` or
`realtime` capture.

In Here Dev, `AssistantSession` can load an explicitly linked project
task file. The local engine indexes it before replaying eligible active
revisions in chronological order. `Notes` keeps up to 40 earlier tasks
across both sources, separately from the live list. `memory_state.Memory`
applies task changes and tracks facts by kind and topic. `HaloAssistant`
batches unresolved changes for `memory_semantic.interpret` on a worker.
On save, `memory_review` scans the full active transcript locally and
stores revision-bound offsets for matching evidence in project metadata.
Invalid indexes trigger local reconstruction without AI hints.

Con `final_memory_ai`, una consulta al guardar la revisión final de una
reunión compartible propone cambios. El consolidador comprueba localmente
citas, fechas, identificadores y acciones antes de aceptar cierres.
`memory_review` v2 vincula el cierre con el título de la tarea previa.
`memory_consolidator` pide un título en español en esa misma llamada.
Descarta propuestas con patrones de DNI, CI o CUIT y conserva títulos manuales.

`HaloAssistant` invalidates stale requests when the list changes. `assistant_remote`
checks permissions and input bounds, then filters proposed additions
before merging them with local tasks. History omits the request excerpts.
The optional judge in `tests/halo_judge.py` runs only in tests.

In Here Dev, the local engine consolidates eligible sentences within a
turn while keeping wake-directed requests separate. Pending tasks and
commitments are recalled locally. `assistant_semantic.py` evaluates unresolved speech for
silence, a direct answer, local recall or authorized web search.
**Discreta** admits directed or urgent speech, **Equilibrada** adds
conversational cues and **Súper activa** also considers longer statements.
Por defecto, el evaluador recibe indicadores booleanos del proyecto.
Con `project_context` también recibe títulos de tareas abiertas y temas.
Antes de buscar en la web, Halo filtra términos exclusivos del resumen,
incluidos nombres cortos y códigos, tanto en la consulta como en el objetivo.

The evaluator receives public summaries in `recent_cards`. Opt-in `conversation_context`
adds a rolling 90 s of confirmed turns from this recording only. Without
it, Halo stitches incomplete questions, commands or calculations locally
and excludes stitched speech from semantic requests.

Halo envía el nivel de iniciativa al evaluador. En **Súper activa**, agrupa
turnos no urgentes hasta 7 s. Sin `conversation_context` solo retiene el
último elegible. Cada proyecto combina límites móviles con dos cubos de
fichas para dosificar consultas y tarjetas. La ráfaga de tarjetas admite
hasta tres. Con asistencia e IA activas y `requests > 0`, las invocaciones
`wake_directed` quedan fuera de ambos cupos, sujetos a los demás permisos.

Verified web answers are cached for ten minutes by category, query and
goal. A follow-up search on a miss costs a second query. Only a wake-directed
web request can surface a lookup failure. Halo announces
an exhausted positive request budget once until capacity returns.
`HaloLogDialog` keeps session metrics and the per-turn trace in memory only.
Rotating logs may contain controlled event fields and token counts.

Halo suppresses unanswered general questions and repeated question text.
The capsule scales the project's reading preset to the rendered text.
For web answers, `Card.url` and `source_spans` represent a direct citation.
Halo valida entre una y cuatro búsquedas completadas. Con varias citas
verificadas, `consulted_urls` reúne hasta ocho enlaces y `multiple_citations`
los distingue de páginas solo consultadas en temas generales no sensibles.
La orientación médica, laboral, legal o financiera requiere cita directa.
The capsule presents those pages in **Fuentes**. Missing valid pages or
invalid citations fail validation before compaction. Search preserves the
user's goal through weather extraction. Halo can match explicit Spanish
clock times to compatible dayparts. `assistant_remote.py` validates Spanish
calendar dates, keeps hidden domain citations on their source line and
can summarize a complete day of hourly Celsius readings.

Build DLL discovery uses owned Python and wheel paths and Windows system paths.
The onedir bundle contains the audited Qt Multimedia runtime and playback plugins
and the SQLite search v2 extension. The build uses the project version for the wheel,
installer, ZIP and provenance. The uploaded SHA-256 manifest covers the
installer, ZIP, wheel, inventory, notices and both provenance files.
The frozen smoke creates temporary settings, initializes the real desktop,
queries an FTS5 table and initializes a Qt media player. It checks child IPC
without opening devices, existing sessions or provider connections.

The Windows interface and live logo run in the same process as the application
controller. `ApplicationEventBridge` marshals application callbacks onto the UI
event loop and distributes immutable snapshots and the reduced combined audio
level. Widgets never open an audio device, parse logs, inspect session files,
or invoke the CLI.

`ApplicationUiAdapter.start_recording` forwards the selected source mode in
`StartRequest`. The window owns that choice, initially `SourceMode.BOTH`,
across starts from capture, library and tray. The preview drives the same
event bridge with a synthetic controller, devices and in-memory library.

`CaptureMonitor` draws up to 68 recent normalized levels. Its elapsed clock
counts time the UI observes in the recording state, excluding pauses.
Retries hide the clock and replace device names with **Audio guardado**.
The monitor stops its redraw timer while hidden.

The window and tray share the five-bar mark in `identity.py`. Halo is
a transparent, frameless, always-on-top 72 × 72 Qt tool window. Its default
position is 24 pixels from the bottom and right edges of the work area.
In Here Dev, `Bubble` compares Halo's center with the midpoint of its
screen's work area. It opens left on the right half and right otherwise.
The rating controls expand at the edge farthest from Halo. The capsule
never moves Halo or takes focus. The ring keeps responding to audio.
**Solo indicador** transfers focus for keyboard restore. Closing Halo
during active work restores the main window without changing session state.

- The ring responds to one combined peak. After 220 ms without samples,
  the level decays to zero and the animation timer stops.
- Pause shows a static pause symbol inside the ring.
- Preparation, stopping and processing use an indeterminate spiral.
- Success and failure show a green check or red cross for three seconds.
- Recoverable processing cancellation shows a neutral minus for 1.8 seconds.
  Destructive recording cancellation hides the indicator immediately.

**Captura** and Halo share `confirm_cancellation()`. The dialog defaults to
**Cancel** and checks the value of Qt's **Yes** response. Before dispatch,
the helper rechecks the operation's start time and whether the current
state still permits the type of cancellation the user confirmed.

The overlay and synthetic preview share `halo.py`. It composites each
frame at twice the display size before applying transparency. Terminal
symbols retain their fixed colors and opacity. `VisualPreferences` keeps
the migrated accent and updates the live display after both settings save.
The preferences file omits `indicator_transparency` at its 12% default
for compatibility with older readers that reject unknown keys.

First run imports the legacy `QSettings` accent into the fixed preferences
file. Overlay position is ephemeral.
Closing the main window while `snapshot.has_active_work` is true hides it while
the overlay keeps the process reachable. Closing while idle requests full process
exit. If work ends while the window is hidden, the process exits after the
terminal indicator finishes.

**Captura** keeps the immediate retry for the current recoverable session.
`LibraryView` owns the `RecoveryBar` for discovered sessions and recovery
errors. It retains the selected candidate on a failed retry and only emits
an explicit request for an eligible session while idle.

## Output Layer

The output layer owns persisted artifacts.

`session.json` stores global session metadata, including the recording window
and the concrete device names captured for each source when the backend exposes
them. `chunks.json` stores chunk-level metadata only, without audio, transcript
text, or duplicated global fields.

Failed sessions are still persisted. They include `audio.wav`, `session.json`,
`chunks.json`, and `errors.json`, so API/provider failures can be retried without
re-recording.

`CaptureFailed` exposes a partial `RecordingSession` and its original cause after
writers close. Application persistence records failed capture without claiming a
completed transcript. When normalization fails, local `source_*.wav` copies and
their provenance remain available for retry; recovery validates each filename
and resolved path within the session. Destructive recording cancellation takes
precedence over recovery and leaves no session.

Live checkpoints flush the WAV header before publishing the recovery
journal. If Windows blocks replacement with error 5, 32 or 33,
`LiveCheckpoint` defers publication without sleeping on the audio thread.
The next checkpoint writes the latest state. A crash can lose unpublished
events. Closing and saving use bounded retries for the file replacement
alone and report persistent failures.

Catch-up silence is offered to live processing in disk-write order so both paths
share the recording timeline. Capture completion and failure recovery atomically
leave destructive-cancellation states; any later accepted cancellation preserves
the session and publishes matching cancelled metadata and application state.

In `live` mode, the capture queue holds 256 blocks and the transcription
queue holds eight pending jobs.
Both producers use nonblocking handoff. Overflow disables live work and requires
offline transcription from complete saved audio, including after partial live
success. Completion events replace queue sentinels, so full queues cannot block
shutdown. Abort waits at most two seconds for workers; an already-issued provider
request may finish later, and workspace cleanup waits for worker completion.

Each source buffer is limited to the live chunk duration plus silence search and
overlap. A stalled or missing source that exceeds that skew budget disables live
work; an incomplete final source set also requires offline fallback.

En Here Dev, `switch_device` conserva el formato del WAV y de `LivePipeline`
al adaptar frecuencia y canales. Abre y retira dispositivos WASAPI fuera
del hilo lector, limita aperturas simultáneas y descarta resultados de
generaciones anteriores por fuente. `source_levels` entrega picos y RMS
recientes por ventana. `SilenceMonitor` mantiene contadores independientes
para `SilenceBanner` desde el minuto uno y `SilenceAlertOverlay` desde el dos.

Biblioteca distingue hablantes por bloque y permite plegar la lista.
Las capturas en vivo conservan hasta 100 aportaciones de Halo en metadatos
de reuniones sin marcas privadas. El reproductor usa el tiempo grabado
sin pausas para ubicar cada tarjeta.

Cada canal de dictado recibe hasta 128 bloques en cola. Si la cola se llena,
descarta el más antiguo de esa vía para evitar que el WebSocket bloquee la
captura. El WAV y los intervalos siguen su propio recorrido. Los
[diagnósticos](docs/development/HERE_RECORDING.md#realtime-diagnostics)
distinguen una reconexión de un error de turno.

`segments.json` has a versioned provider-evidence envelope. Segment text and
nullable timestamps/speakers survive optional display cleanup. Chunk segments
receive recording-time offsets once and carry request-local `chunk_index` and
`speaker_scope`; repeated labels across requests do not establish a human
identity. Original overlapping provider segments stay in order even when the
display timeline merges them. Invalid timestamps become missing; valid zero
timestamps remain zero. `session.json.capture_sources` separately retains original
device names and raw audio properties when `sources` describes a normalized mix.

`coerce_audio_transcription` retains nonempty text-only responses as untimed,
speakerless evidence without mutating the provider-owned DTO. Live and offline
merging still use the plain-text overlap path for unstructured evidence. The
additive nullable `timing_source` field accepts `provider`, `imported_explicit` and
`absent`; historical documents may omit it. Newly written provider segments use
`provider` when at least one valid bound remains, otherwise `absent`. Reversed
bounds become null before recording offsets are applied; one-sided finite
measurements retain their measured bound.

All five transcript completion paths carry `TranscriptionResult.raw_text` to
`raw_transcript.txt` independently of cleaned `final_text`. The optional
`SessionArtifactPaths.raw_transcript_path` and `session.json.output_files` expose
that artifact. The writer preflights its managed entry and stages raw and segment
evidence before publishing metadata. A handled metadata-replace failure restores
previous raw bytes or removes a fresh unpublished raw file. This I/O rollback is
not an atomic filesystem transaction against process termination or concurrent
writers; the immutable catalog publication/reconciliation path below handles durable revisions.

`events.json` is written when lifecycle events exist. Pause and resume events
contain both wall-clock time and the duration of material actually recorded.
`session.json.total_paused_seconds` records the accumulated wall-clock pause;
no silence is inserted into `audio.wav`.

This split keeps artifacts useful for debugging now and ready for a later local
search/RAG layer.

## Catalog foundation (M2 A task 1)

`open_library(data_dir)` owns one connection per worker or operation to
`<data_dir>/library.sqlite3`; the connection is never shared with the Qt thread.
Connections enable foreign keys, FULL synchronous writes and a 250 ms busy timeout.
Proven-local Windows volumes use WAL; remote/mapped or unproven-local volumes use
rollback journaling with a warning. Future schema versions are
refused before persistent pragmas are changed. Managed database, sidecar and backup
paths reuse the output path validators.

Numbered Python migrations create all twelve catalog tables, record names and
checksums, and validate foreign keys and integrity within a `BEGIN IMMEDIATE`
transaction. Before upgrading an existing populated database, a separate read
connection takes a SQLite backup API snapshot under the migrator's write
reservation. Backups live under `<data_dir>/backups/` and are enumerated as managed
data for later lifecycle purge. Failed migrations roll back DDL and their ledger.

`MemoryRepository` requires an explicit owned transaction for mutations and revision
activation. Database constraints enforce same-meeting active revisions, unique
revision numbers and segment ordinals, and valid durable states and timing bounds.
Frozen DTOs carry stored values without introducing global speaker identities.
SQLite busy/locked errors from migration reads, repository reads and writes become
the recoverable `Busy` error, including the rollback-journal exclusive-lock case.

M2 A publication/producer integration is merged in PR21/53712c5. Independent
reviews cover original F1–F7, NB1/NB2, GR1–GR3 and Copilot C1–C5. Exact-head8a498e2
Windows CI passes980/two wheel skips/307.46s with package success; separate fresh
installed-wheel checks pass4/7.51s. This is automatic synthetic verification, not
new hardware/provider/clean-install certification. M2 lifecycle/deletion remains B.

## Catalog publication and local recovery (M2 A task 3)

Merged sourcec59ae33 includes PR21 Copilot corrections R40/R43/R44. Ordinary
precommit `Exception` triggers evidence rollback before propagation;
`BaseException`/process termination is unchanged, and failed rollback retains
backups/causal diagnostics. The controller shares its actual MemoryService with
the default processor while preserving injected processors. Rejected completed
replay and malformed pending intents use the existing nonretryable RecoveryCandidate
warning before retry-audio inspection. An actual catalog ownership lookup failure
(LibraryError or ambiguous-origin ValueError) becomes a private metadata-only
warning; no marker/error/audio/native material is inspected and no identity or
parent is invented while ownership is unknown. Real OwnershipBusy/UnsafeSessionPath
guards remain strict, stale materialize fails closed, and the adapter rejects
nonretryable candidates before credentials/provider retry. No new process,
capture deadline, schema, dependency or UI flow is introduced by those corrections.

`MemoryService.ingest_session(session_dir, *, revision_of=None)` interprets v1
artifacts without modifying the origin. Known artifact roles and explicit WAV
references are validated before referenced files are opened, hashed or probed;
`session.json` is always included. A contained `.env` or unknown manifest entry is
not authorized input. Nested managed paths reuse the shared path helpers.

Publication holds `.memory.lock` with bounded acquisition while using short DB
transactions. It reserves `.staging/<operation-uuid>`, durably writes the planned
file/hash registration in `.publication.json`, copies and verifies recognized
artifacts, records a prepared operation, then renames to
`meetings/<meeting-uuid>/revisions/<revision-uuid>`. One DB transaction inserts the
entities/evidence, updates active-complete FTS and activates the revision. Copies,
hashing and provider work remain outside SQLite transactions.

After DB commit, `catalog.json` records the revision's IDs, hashes, assets and
origin mapping; append-only `states/<row_version>-<uuid>.json` preserves the latest
meeting status and active pointer. The operation becomes complete afterward.
Reconciliation can finish receipts for known committed entities or revert an
uncommitted owned publication. Cleanup validates all entries first; only registered
protocol names may be removed, and unknown files/subdirectories defer cleanup with
a warning. A UUID directory alone never establishes ownership of its contents.

With a missing catalog, managed receipts and state snapshots supply reconstruction
evidence without reopening external origins. Unreceipted material is uncertain and
is retained/reported. If DB commit knowledge and the receipt are both lost, recovery
does not infer that the material was committed. Receipt/pending metadata are
untrusted. Receipt envelope objects, nested mappings and arrays of objects are
validated before mapping methods or referenced reads. A malformed meeting tree is
retained with an identified warning; valid siblings can rebuild and maintenance
JSON remains usable. Artifact roles precede reads/hashes, and generated state
names precede state reads. Earlier missing-role-guard observations describe
superseded source.

Origin plus fingerprint makes ordinary import idempotent. Trusted explicit retry
supplies the expected active revision under `revision_of`. Each explicit producer
invocation has a new publication UUID. Operation payload and receipt 3 bind it to
the committed revision, expected parent, normalized origin, measured fingerprint
and source kind. Exact proof/content/committed-revision matching makes that
publication's replay unchanged, including after rebuild restores the proven
complete operation. Prepared-only state cannot prove commit. Fresh identical
retries still create new revisions; receipt 2 is accepted without invented proof.
Covered GUI legacy
retry and existing-session CLI preserve the source optional identity independently
of canonical catalog ownership. Trusted legacy preparation resolves/preimports its
lineage before mutation/provider, including None/opaque M1 IDs; ordinary imports
retain strict UUID validation. Aware
dates preserve their instants in UTC; naive source dates remain unspecified with
a warning. FTS5 indexes active complete revisions using accent-folding unicode61;
missing capability returns typed `FtsUnavailable` while preserving publication.

The service exposes `.owners/<meeting-uuid>.lock` handles for capture/provider-work
lifetimes. Catalog reconciliation probes OS ownership and preserves live rows;
residual lock filenames or PIDs do not prove liveness. Competing application
producer and recovery paths now acquire/recheck owners before mutation. Native
capture ownership starts before publishing the journal at
`<sessions_root>/.capture_owners/<capture_id>.lock`. The controller job scope retains
that OS lease through real helper closure and final persistence, even if the
constructor or catalog fails; no deadline/protocol changes. Abandoned
recording/processing rows become interrupted. Remote/mapped/unproven-local Windows
volumes use rollback journaling with a visible warning; proven local storage uses WAL.

`SessionProcessor` registers a version-2 intent before explicit producer work.
Every final artifact path supplies the output writer's internal
`before_metadata_commit` callback: after subordinate artifacts are published but
before the final `session.json` replace, it durably writes marker 3. This preserves
the original optional meeting ID, expected revision, ingest/status intent,
publication UUID and `source_kind` (`session`/`legacy_audio_only`), and adds `hashes`.
The seal contains the prospective `session.json` bytes and the exact recognized
artifact inventory, using validated roles and lowercase SHA-256 values. Hashing
remains outside SQLite transactions. Readers retain marker 1/2 compatibility
without inventing a seal or provenance.

`publish_memory` validates a sealed final manifest and the entire evidence map
before catalog work. A pending manifest, unmatched inventory or changed bytes
cannot authorize importing the previous result or removing uncertain intent.
The marker and source bytes remain with a warning; pending-manifest discovery
adds that warning to the existing `RecoveryCandidate.error_summary`. Matching
final evidence replays locally without a provider call. Failed/cancelled retries
with no new transcript update only durable state and preserve the previous complete
active revision, including during busy replay.

The real controller privately defers capture-failure catalog publication through
the existing cancellation cutover. Any accepted cancellation reseals its final
manifest and original error/audio evidence before the first catalog publication,
preserving one meeting and one partial revision for canonical or optional source
IDs. Direct `persist_capture_failure` and foreign injected processors keep their
existing contracts. The private directory/manifest-bound result is still consumed
once; injected processors retain a fallback. This handoff is separate from durable
replay proof, and catalog failure keeps the saved audio/text.

`MEMORY_INGESTED` follows `SESSION_PERSISTED` before terminal completion. Nonfatal
catalog issues populate `ApplicationSnapshot.memory_warning`; the existing window
detail displays it only when no real `last_error` has priority. New work or clean
publication clears the warning, without changing a completed recording into failure.
Maintenance CLI ingest/reconcile/show use the same service and expose JSON results
with typed error categories. Postcommit housekeeping now reports committed success
with a recoverable warning instead of precommit rejection.

Schema 2 adds `revision_audio_assets` (meeting/revision/asset, source file and
ordinal) without changing migration 1. Version-2/3 receipts, rebuild and `show` JSON
retain ordered links, including reused assets in A→B→A retries; cumulative assets
cannot substitute for those references. Ambiguous older evidence is retained with
a warning rather than assigned by guess. Scoped review marks original F1–F7 addressed.

WAV-only legacy retry reserves a canonical identity/actual lease with origin revision
NULL and no invented historical transcript before provider work. Durable
`source_kind=legacy_audio_only` keeps unknown capture dates NULL across retries and
rebuild. Metadata-only recovery inspection does not create lock files; actual
materialization upgrades and retains the leases before mutation. Missing-metadata
journal candidates require canonical UUID before constructing/probing the path;
existing manifests retain their optional/opaque source identity.

Scoped reviews address NB1, NB2 and the five prior integrated failures. Historical
full 2 at `8087e25` passes 940 tests/seven skips in 325.09s. Its final whole-group
source/docs verdict is changes requested for GR1–GR3; GD1/GD2 minor checkpoint
corrections were committed separately. The combined R38 fix at `7bfd0cb` matches
Green `ec55b95` source/tests exactly. Independent baseline RED reported 11 failures
and one passing control; the final group/recovery focus passes 26 in 34.46s. An
additional pre-final-replace control first failed only its missing uncertainty
warning, then passed with the recovery correction. The single scoped re-review
marks GR1–GR3/GD1/GD2 ADDRESSED and technically APPROVES source, fixture and
documentation supplement `8845877`. Fresh root wheel/sdist and noneditable 65-file probe
pass on `7bfd0cb`; full 3 reports eight failures/945 passes/seven skips in 364.23s,
both wheel smokes passing. Two existing capture-recovery monkeypatch wrappers
reject `before_metadata_commit`; their narrow optional-keyword forwarding fix
preserves all assertions and crash cutpoints. It is integrated at `ef70f78`:
13 cases pass in 24.82s and **full 4 passes 953/seven symlink skips in 358.94s**,
XML 960 cases/0 failures/0 errors/7 skips/internal 358.621s. Both wheel smokes pass.
The original `7bfd0cb` wheel remains exact for its unchanged 65-file product source;
only the test wrappers changed. Hosted gates were pending at that checkpoint;
final exact-head Windows CI/Copilot/merge now close A as recorded above. Earlier
failed fulls and the unexplained child timeout
retain their original results; no new certification or group acceptance is claimed.

## Lifecycle and deletion

The memory service owns title and notes edits, participant links and reversible
request-scoped speaker attribution. Optimistic writes compare the expected row
version and preserve immutable transcript revisions and their audio links.
Reconcile uses the existing operation journal to repair committed catalog state
and lifecycle event snapshots without repeating a transcription request.

The **Eliminar** action in the open **Biblioteca** detail targets that one
meeting, regardless of other rows selected in the list. The confirmation
defaults to **Cancelar**. The same single-meeting cleanup policy applies
from **Ajustes**, which also exposes pending retries. **Borrar mis datos…**
has a separate confirmation and whole-library scope under R93.

In Here Dev, the **Biblioteca** context menu targets meeting rows in list
order. **Eliminar selección…** confirms the full list once with **Cancelar**
as the default. The view rechecks the selection and list generation before
a worker calls `delete_selected_meeting` for each ID. A partial result
reports completed, pending and unconfirmed deletions.

Deletion separates durable acceptance from cleanup. The service records a minimal
suppression entry before destructive work. One bounded read view resolves the
meeting UUID and exact origin aliases before rows are returned. Accepted deletion
stays hidden while cleanup is pending. Cleanup uses the verified inventory for
managed data and derivatives, including FTS, WAL and backups. Unknown material
is retained and reported. The final tombstone has identity and origin suppression
metadata for reconstruction. External import sources stay under the user's control.

Destructive operations require explicit native session context and revalidate
ownership before proceeding. Native and catalog leases protect the relevant
cleanup boundary. A caller's release acknowledgement runs outside the
publication lock and SQLite transaction. Recovery can use the existing private
staging rules for a verified orphan with no journal reference. Journaled staging
requires its own validation and ownership. Pending recovery publication leaves
the read view before acquiring the writer lock and revalidates identity and
authority before opening material or replacing its marker. The independent
group review checked the integrated source and the 110-case run, including
destination collisions and SQLite Busy warnings. The follow-up restored typed
SQLite errors in the read view while preserving caller error identity for other
exceptions.

Reindex uses the existing `segments_fts` index and rebuilds it from active complete
revisions visible through suppression. It runs locally and preserves historical
revisions and partial transcripts. Lifecycle logic stays in the memory core,
which has no dependency on Qt or Typer.

## Preferences and library root changes

In Here Dev, **Guardar y cerrar** closes **Ajustes** after the preference
editor signals success. **Cancelar** discards unsaved preference edits.
Confirmed library operations have their own lifecycle.

R86 keeps `%LOCALAPPDATA%\here\settings.json` fixed across library moves.
`PreferencesService` validates the versioned non-secret preferences and serializes
writers at that per-user anchor. A first-run Qt dialog receives effective paths
and a Boolean credential status. Completing first run can import the prior
QSettings accent. A nonempty `HERE_DATA_DIR` takes precedence over the persisted
root. An unreadable file is preserved. A usable explicit root permits startup
with safe defaults and a diagnostic.

An operation resolves configuration once for nested consumers. Process values
override the selected dotenv values. Non-secret preferences provide defaults for
supported settings. R87 preserves an established implicit user dotenv source
across moves. Under R94, the first installed or frozen launch after a
development move that relied solely on the repository fallback looks for
the user `.env`. If it is absent, implicit dotenv lookup provides no
credential. Installed launches read the repository file only by explicit
selection. `HERE_ENV_FILE` retains precedence as a process selector.
The library copy excludes dotenv and
credentials. The source configuration remains available after a successful move.

Under R96, an installed launch uses the user `.env` if a historical
development preference records only the dotenv path without verifiable
provenance. Trustworthy relocation receipts can establish provenance for a
path-only preference under R87 and R94. An explicit
`HERE_ENV_FILE` can select that path. Startup preserves the settings bytes
and resolves the source without inspecting the previous library or migrating
the reference.

`RootAdmission` gates root-bound work, including playback while Qt owns the WAV.
`MigrateDataRoot` proves quiescence and stages an owned inventory and coherent
SQLite snapshot. It verifies the destination before atomically replacing the
fixed preference file. That replacement is the activation point. Failure or
cancellation before activation preserves the old selection and its data.
Successful activation retains the old root and the recorded move chain. The
desktop drains old-root work and exits, and a subsequent startup composes
services from the activated root. Explicit external session roots and import
origins retain their existing ownership.

R88, R91 and R95 route a confirmed Settings deletion through the integral memory
authority in each verified generation. Each retained copy must match the
recorded relocation and the selected meeting's ownership evidence. R95 covers
physical deletion of the original audio and transcript Here created in
`sessions` when their ownership is verified in each managed generation.

A fresh managed session directory can receive a catalog custody record from
the live capture owner or from journal recovery holding both the native and
catalog meeting leases. Deletion checks the directory identity and committed
publication against the local origin fingerprint for the selected meeting.
After a move, local custody must also match the verified relocation record.
Importing a session can establish catalog lineage. Imported and external
originals remain outside this deletion scope.

A failed or cancelled retry can publish an outcome without replacing the
active revision. For a verified native retry, the catalog commits the updated
originals fingerprint with that outcome, after checking the expected active
revision and sealed retry evidence. Recovery replays validated pending intents
under the session and meeting ownership checks.

If SQLite is busy, the capture path can retry the custody write while the
producer still holds its lease. If SQLite remains busy through shutdown, the
saved session files and pending publication intent stay available for recovery.
Replay can publish the meeting once SQLite is available. The private note on
the owner lock can flag missing custody for pending cleanup. Deletion still
requires the catalog and filesystem evidence described above. When custody
cannot be verified, the original files stay in place and cleanup remains
pending for that copy.

Pending cleanup suppresses the active meeting and blocks automatic reactivation
and reactivation through Settings for the affected retained generation. An
explicit `HERE_DATA_DIR` override retains precedence. The existing paths own
derivative purge and replay. Disk usage runs under current-root admission and
reports the active catalog, managed audio and backups. Retention remains
indefinite with manual deletion.

For R93 whole-library erasure, the application takes exclusive root admission
and revalidates the relocation chain, active root and each retained generation.
It uses the existing meeting deletion authority and records a restrictive
whole-library scope in the receipt before publishing acceptance, so recovery
applies the same bounds. It clears only managed material with positive
custody, preserves temporary exports outside the verified roots and removes
catalog backups with verified file and root identities. The Settings
result reports each root and leaves pending cleanup available for retry.

[Settings contract](docs/development/M5_SETTINGS_SPEC.md)

## Library search and desktop workers

`SearchService` reads the same catalog used by the
application controller. Its connection factory opens one fresh connection per
read and closes it after the R50 guarded view. That view resolves R42 suppression
by meeting UUID and exact origin/fingerprint aliases. SQL applies suppression
and date, status and participant filters before keyset paging. An unavailable
suppression registry fails the read with a typed catalog error.

Empty normalized search uses the meeting list, ordered by descending start date
with unknown dates last and meeting ID as the tie-breaker. Complete transcript
search binds a quoted token expression to FTS5 and uses BM25 ranking. The optional
active-partial branch uses literal title/segment matching and rank zero in the
same result page.
When FTS5 is unavailable, both branches use the literal route and the search page
carries a degraded flag. Search returns plain-text snippets and preserves
nullable dates and segment bounds. Maintenance delegates once to
`MemoryService.reindex()` on the same root.

The version 2 cursor binds a fixed-size digest of the normalized query and
filters. Ranked cursors also bind backend and corpus generation. Valid version
1 continuations remain readable. The FTS route selects each segment's best BM25
match before applying the cursor and limit. The generation includes every
logical FTS document and the eligibility data, including the coherent
suppression snapshot, in the same
transaction as the page. An obsolete ranked continuation raises
`InvalidInput(reason="corpus_changed")`. List continuations keep the date/ID
keyset.

`LibraryView` calls the application adapter through `BackgroundJobs`. A 200 ms
debounce coalesces search input. Request IDs and separate page, participant and
detail generations prevent older callbacks from changing the current view.
Closing the detail invalidates its outstanding reads. A corpus-change error on
continuation restarts the search at page one. Title edits send the displayed row version
to the memory service, which updates the catalog and indexed title together.

The reader keeps the selected rows and filters while switching between
split and full-width layouts. Qt delegates wrap literal segment text using
only available speaker and timing metadata. When a revision has no segments,
the reader uses its raw text. Copy reads the displayed revision. Historical
views disable Markdown export, questions and extraction for the meeting.

The desktop registers a deletion acknowledgement on the composed memory service.
A tracked worker sends a queued Qt ticket and waits for the view to invalidate
its reads. Replacement reads wait for the worker to settle, so a late result
cannot restore a row hidden by accepted deletion.

## Evidence navigation and playback

A list item, search hit or citation takes the same guarded resolution path.
`MemoryService.resolve_citation` checks the meeting, exact revision and
segment relationship and returns a typed `CitationTarget`. Its media path
comes from the validated audio links of that revision. Missing audio and
unknown timing stay explicit in the target. The desktop uses the target to
center the segment, show neighbors and label historical evidence.

The Qt playback adapter uses QMediaPlayer and QAudioOutput. It holds a seek
until the matching media is loaded and seekable, applying the stored
`start_ms`. Selection prepares the target and explicit Play starts output.
Switching meetings releases the previous source. The tracked deletion ACK
releases matching media before acknowledging and invalidates its pending
load and seek callbacks. Capture state gates the controls.

`here meetings` uses the same catalog, search and target contracts. JSON and
exit codes are formatted in the CLI. Playback uses the Qt adapter and
explicit retry delegates to the application controller after guarded
candidate resolution.

## Windows search acceleration (M3 A, ruling 75)

The R75 distribution contract adds a private SQLite extension to the frozen
Windows x64 installer and portable package. The published pure Python wheel
uses the canonical Python generation path. The Windows build checks the pinned
Zig 0.15.2 archive and compiler executable and the SQLite 3.53.1 archive and
interface headers before compilation. The extension uses the SQLite already
shipped with the packaged CPython runtime. The build records input and DLL
hashes, compiler flags, architecture, SQLite source ID and notices in the
distribution provenance and inventory.

The frozen memory package carries a generated private manifest and the fixed
adjacent `_native_search_v2.dll`. On the intended search connection, the loader
checks the exact runtime `sqlite_source_id()` against `SQLITE_SOURCE_ID` and
verifies the DLL SHA-256 against the manifest. It uses SQLite's normal extension
loading API with the fixed entrypoint and disables extension loading after the
attempt. Other connections retain their existing configuration. The canonical
Python path remains available when the extension is unavailable or incompatible.

Search still owns its query, rank, cursor and generation contracts. The
accelerator must preserve the exact ordered v2 bytes, including frame boundaries
and storage types, and keep v2 cursors interoperable with the Python path.
When native ordering or the input domain cannot be proved, search discards
the partial native section and replays it canonically within the same R50
read view. Generation and page fetch use that view through completion, with
its suppression snapshot and existing failure semantics. Packaging provenance,
installed-product smoke, exact-head Windows CI and the existing responsiveness
gates are verified through the [M3 search plan](docs/development/M3_SEARCH_PLAN.md).


## Grounded intelligence (M4 A)

The interface-independent `IntelligenceService` defaults to local mode and
requires selected meetings or an explicit whole-library scope. `Retriever`
delegates evidence reads to `memory.search.SearchService`. Ruling 79 applies the
R50 catalog read view to resolve scope and suppression before ranking or limiting
candidates. Literal matching uses global BM25 where indexed and bounded adjacent
context. Explicit summaries read bounded batches from the same revision. Defaults
are 6 segments per meeting, 24 total, 24,000 evidence characters and 2,000 output
tokens. Coverage counts the selected blocks and reports truncation and degraded
retrieval.

Local mode produces cited passages or conservative Spanish and English extraction
candidates without network access or credentials. It preserves direct deadlines
verbatim and leaves the deadline unset when a relative clause assigns the date to
the object of the task.

The provider boundary is optional and injectable. Explicit provider mode with
evidence uses
`IntelligenceProvider`, defaulting to the OpenAI Responses adapter and the existing
client factory. Missing provider configuration fails before transport. The adapter
sends the question or extraction request and the budgeted evidence text and IDs as
data separate from the fixed instructions. Audio, paths, file names, navigation
metadata and a full library dump stay local. The call uses strict structured
output, a timeout, disabled SDK retries and `store=False`. Retrieval releases its
catalog read view before provider I/O.

The verifier matches the sent blocks to the snapshot and checks every citation
against the sent IDs. It matches claim quotes after normalizing case, whitespace
and curly quotes, then reconstructs the exact substring in original Unicode
coordinates. It preserves literal extraction text and builds passive citations
from the verified blocks. It rejects any supplied extraction value with no
literal match in the cited evidence. An owner or due value mentioned only outside
a clause containing the extraction text is returned as null. The schema rejects
provider timestamps. Memory supplies navigation metadata and any measured timing.
Verification establishes source correspondence. Semantic correctness remains a
separate judgment.

A schema or citation rejection allows one repair with the same evidence and fixed
guidance derived from rejection codes. A second rejection returns
`VerificationFailed` with local mode as an option. The service revalidates the
snapshot in a fresh R50 catalog read view before every provider call, including
the repair, and before returning evidence in either mode. Each view closes
before transport. A stale or unavailable source blocks the pending provider
call or result with a verification failure. In local mode it yields abstention.
Cancellation takes precedence around revalidation and discards late results.
Group B owns answer persistence and the GUI and CLI entry points.

## Answer storage, reuse and presentation (M4 B)

`ProductIntelligence` composes the grounded service, search and `AnswerStore`
on the same memory root. The private `_Preparation` carries the typed request
and the budgeted retrieval, including ordered blocks, coverage and the R50
snapshot. Provider binding adds the exact grounded request, adapter identity,
model and explicit prompt/schema versions. Cache lookup and miss execution
share this preparation. The private `_Execution` hands the verified `Answer`,
its preparation and optional usage to the store. The grounded service still
returns `Answer` through its public API.

The cache key binds the request, including scope, filters, budget and mode, to
the bound configuration, the ordered block identities
`(meeting_id, revision_id, segment_id, content_hash)` and the delivered
coverage (R83). Reads use an R50 view. A hit requires a completed row, valid
inventory and resolvable citations, plus revalidation of the current
preparation in that view. Cancellation is checked after leaving the view and
immediately before returning a hit. Historical reads can resolve retained
revisions. They also validate inventory and citations under R50 suppression.

A successful miss enters the memory writer and revalidates the snapshot in the
transaction before inserting the answer, claims and citations. The answer
carries a canonical JSON inventory of distinct
`(meeting_id, revision_id, content_hash)` tuples, including uncited context
(R85). R82 keeps `insufficient_evidence` transient across local no-hits,
local guard abstentions and verified empty provider results. Those outcomes
have no stored request, dependencies, history or cache entry. For R84 the
store records input, output, total and cached input token counts reported for
the accepted provider attempt. Missing counts and costs without authoritative
billing data remain null. Provider payloads stay outside the catalog.

The repository invokes the request's `ProductCancellation` commit guard
immediately before SQLite commit. If cancellation wins, the transaction rolls
back and the caller receives a cancelled result. Once the writer claims
commit, `request_cancel()` returns false. The T5 caller must wait for the
actual durable result or the actual storage error before reporting an outcome.

Revision activation marks dependent completed answers historical in the writer
transaction. R51 cleanup uses SQLite JSON iteration over the source inventory
and the citation relationship to delete whole dependent answers. Foreign-key
cascades remove the claims and citations. The SQL covers current and historical
answers, including uncited sources. A meeting present only in the request scope
does not establish a dependency. Rollback and replay follow the existing
catalog deletion protocol.

### Qt and CLI adapters

`ApplicationUiAdapter` builds `ProductIntelligence` on the injected memory
service or the controller's memory service. This keeps question, extraction,
history, citation and deletion operations on the same catalog root, including
custom roots. The CLI similarly uses one memory service for scope resolution,
intelligence and citation projection.

`MainWindow` opens Preguntar from the library selection and Extraer from a
single meeting detail. The views share the desktop's `BackgroundJobs` for
service calls and citation preparation. A request carries its own identity,
`ProductCancellation` token and progress queue. Qt processes queued
completions only for the active request. Editing the query, changing scope
or closing a view invalidates the old identity. The provider notice acceptance
lives in the shared in-memory session preferences. When the writer has
claimed commit, the view keeps waiting and reports the actual result or
storage error.

Saved results and history are loaded through guarded reads. Before Qt or CLI
publishes a saved answer, a single fresh R50 view validates its entire source
inventory, including uncited context, and resolves all citation metadata from
that same catalog snapshot. The view closes before any provider I/O. On catalog
change, the view refreshes saved results and invalidates the history list.
For a pending result, publication must account for a catalog change while
the worker is active and revalidate saved status and citation data before
showing it. The existing bounded deletion ACK reaches the Qt thread through
the desktop bridge. It invalidates affected intelligence callbacks and
presentation alongside the library's playback cleanup before acknowledging.
New work waits for the tracked deletion to settle. Citation activation sends
the passive `Citation` through the existing library opener and preserves
explicit playback.

The CLI validates mode, arguments and scope before requiring a credential
for provider mode, then executes through the same product service. Both
commands use one explicit JSON projection and resolve citations through
memory. The projection preserves nullable fields, measured zero and Unicode
quote offsets. Its public fields describe the answer, coverage and citations.
Backend paths, internal snapshots, sent IDs and usage stay in process.
Human-readable answers go to stdout. Response content stays out of the logger,
and user-visible catalog I/O errors use a generic message without backend
paths or exception details.


## Portable meetings and answers

`PortabilityService` uses a `MemoryService` for the selected library. The
production CLI pins its configuration and holds root admission through command
teardown. The Qt Library adapter uses the composed memory owner and holds active
root admission through ZIP export, import and Markdown export, including
cancellation, handle closure and cleanup. A desktop using a stale selection
fails admission before root-dependent work. Qt schedules the transfers on
background workers with progress and cooperative cancellation. Markdown export
projects the active revision's raw transcript and metadata through the same
guarded snapshot and destination publication.
[Portability contract](docs/development/M5_PORTABILITY_SPEC.md)

Here Dev routes selection ZIPs through the existing optional-audio export.
`export_selection_markdown` checks sharing permissions for every meeting
and preserves list order. It stages a combined file or numbered documents
before publication, leaving existing files and source recordings intact.
Separate files already published can remain after a later failure.

ZIP version 1 uses a manifest of allowlisted JSON and optional revision-linked
WAV entries with sizes and SHA-256 digests. Local origins, paths, receipts,
staging and suppression records stay in the library. The export view takes the
catalog lock before opening its read transaction and resolves selected IDs,
aliases, row versions and the suppression fingerprint together. Streaming
uses the detached projection after the read transaction closes. An app-owned
temporary and local registration support cleanup and recovery. Publication
rechecks the snapshot and suppression under the catalog lock before making
the archive visible at the destination.

Import validates the bounded central directory, Windows-safe member names,
format and manifest before extraction. It checks exact member roles, sizes,
digests and entity links in locally registered, leased staging. Whole-batch
meeting preflight checks UUID ownership, content collisions and R42
suppression before the first meeting is committed. Unchanged meetings retain
their rows, files and provenance. New meetings publish through the existing
catalog operation journal, with a staged tree and one entity transaction per
meeting. The transaction preserves revision IDs, numbers, the active pointer
and exact revision-to-asset links. With audio omitted, missing assets retain
identity, digests and metadata without creating WAV files.

Locally registered import groups bind each member receipt to the complete
portable revision set. Reconciliation uses committed rows to finish durable
receipts or the prepared operation to roll back uncommitted work. Rebuild
requires matching local completion proof and the full group before restoring
a missing meeting. Partial or unproven groups remain for recovery. Ordinary
native revisions and portable group members keep distinct receipt roles,
including in mixed histories. Imported audio is a managed copy. Package files
and imported provenance convey no authority over a locally recorded original.

Export projects visible answers only after checking their complete R85
inventory, including uncited dependencies. R89 adds the recorded question to
eligible portable answers. An eligible answer with at least one selected source
and valid dependencies outside the selection can contribute only its ID to
`omitted`. Suppression or unavailable evidence excludes even that ID. Import
revalidates the full inventory and every citation against durable destination
evidence under the writer. It checks the revision hash, exact segment, quote
and character bounds. Citation timing comes from the referenced segment.
An identical answer is unchanged. An ID conflict preserves the local result.
Imported results are available to guarded history without entering the R83
cache. R51 deletes whole dependent answers through the existing SQL purge.
Under R92, receipt-based rebuild restores meetings subject to suppression.
The user can restore an eligible answer only by explicitly reimporting the
package and satisfying the same source and citation checks.

Relocation excludes work on both roots and recovers source export registrations
under the existing catalog lock before inventory or copy. Recovery touches only
proven temporaries. A target collision or unresolved source registration
blocks the move before cutover. The inventory carries legitimately missing
portable assets with their identifiers, metadata, hashes and revision links and
leaves their WAV bytes absent. Available audio requires a verified file.

For playback after a move, the citation resolver checks the active root against
the verified relocation chain. It verifies the complete local portable
receipt group and the exact meeting, revision, asset and ordinal relationship.
This also covers a native revision linked to a portable asset when both proofs
agree. The resolver verifies size and digest for the canonical WAV under the
active root before returning its path for playback. The retained origin is
provenance. Missing or unverifiable WAV
bytes leave verified text and timing available. Native-original deletion under
R95 and R97 uses independently verified custody in the producing library and its
verified relocation chain. Cleanup remains pending where that custody cannot
be proved.

## Existing Audio Transcription

`here trans {file}` builds the same recoverable session shape from an existing
audio file. When `{file}` is already `audio.wav` inside a failed session folder,
the command updates that session in place.

`SessionProcessor.transcribe_audio_path(...)` now owns file normalization, pending
publication, completion/failure artifacts and conservative postcommit cleanup.
CLI helpers inject their existing transcriber, normalizer and clock and delegate
to that application owner; no direct CLI artifact writer remains. Recording,
offline fallback, file transcription and retry therefore share application-owned
raw/segment persistence while retaining external input ownership and the existing
recoverable-audio filename and exception-cause guards.

## Diagnostics

Windows diagnostics are intentionally separate from transcription. They inspect
audio devices and measure signal without needing OpenAI credentials.

Development GUI and console entrypoints install a root-scoped log sink after
internal helper and smoke dispatch. The sink retains at most three files under
`<data_dir>/logs`, up to 10 MiB each, and only writes approved structured fields.
Console output for a result or safe failure remains at the CLI boundary.

`halo_log()` filters Halo metadata before binding it to Loguru. Only Here Dev
exposes the **Logs** panel. A worker calls `recent_halo_events()` to validate
the last 64 KiB of each log and returns up to 80 events to the Qt thread.
The panel refreshes every two seconds while visible.

The diagnostic exporter snapshots the allowlisted metadata and redacted log
members for preview. Saving explicitly publishes that same snapshot as a ZIP.
The Settings workers check current-root admission before taking the snapshot
and before writing it. The metadata carries the active root, versions and
available device names. Session payloads, other preference values and
credential sources remain outside the ZIP.

## Application contract

GUI and CLI code import `create_default_controller` from `here.application`.
The returned controller is asynchronous: `start()` returns after scheduling
preparation, state changes arrive through `subscribe()`, and capture or
processing never runs on the caller's UI thread.

The stable states are `idle`, `preparing`, `recording`, `paused`, `stopping`,
`processing`, `completed`, `failed`, and `cancelled`. Commands are `start`,
`pause`, `resume`, `stop`, `cancel`, and `retry`. Audio-level events expose only
bounded peak/RMS aggregates for the combined signal at no more than 15 updates
per second; raw audio never crosses the UI contract.

Cancellation semantics depend on the current state:

- cancelling while preparing, recording, or paused deletes raw temporary audio
  and produces no session;
- cancelling while stopping or processing preserves normalized `audio.wav`,
  writes a recoverable session with status `cancelled`, and permits `retry()`;
- an already-issued provider request may finish before the worker observes the
  cancellation flag, but no later retry or processing stage is started.

Only one job can be active in a controller. A fresh job can start from any
terminal state. Listener callbacks run on worker threads, so the Qt adapter must
bridge them to queued Qt signals before touching widgets.

## Programmatic Windows capture

`recording.start_recording()` opens selected or default Windows devices and
returns a controllable handle. Pausing drains device buffers without writing
frames, preventing both stale audio and synthetic silence on resume. Stopping
returns a `RecordingSession`; cancelling removes all temporary sources.

The first implementation remains a single process and supports Windows capture
only. Device and long-duration validation still require the real-hardware matrix
described in the milestone plan; unit tests use deterministic adapters and do
not claim hardware certification.

## Decisions made during implementation

- Application events are immutable values and listener failure is isolated so
  a UI subscriber cannot stop capture.
- Peak and RMS are combined using the maximum current source value. This favors
  an unmistakable recording indicator over a meter intended for mastering.
- Offline provider failures receive three total attempts with incremental waits
  of 0.5 and 1 second; the terminal failure is appended to recoverable metadata.
- Session metadata stays schema version 1 because all new fields are additive
  and have backward-compatible defaults. `events.json` has its own versioned
  envelope.
- Device identifiers are optional in `StartRequest`; absence means the current
  Windows default. Selection and remembered preferences remain interface and
  configuration concerns.
