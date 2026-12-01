# M5 portability specification

Status as of 2026-11-30. The permitted M5 B core and adapters reached checkpoint
`750e7bb1ff75dd368fb967c4a3ee1afef721c58a` on the historical
`codex/m5-b-post-m3-integration` branch, on the accepted M3 B foundation.
PR #34 supplied M4 B for the answers handoff. PR #35 merged at `b5e95da` on
2026-11-30, fulfilling the initial R14 documentation requirement before root
dispatched the claims RED tests and implementation. M5 A supplies the final
settings-root integration. The governing design is `PRODUCT_DESIGN.md` §7
("Exportación/importación portable", ruling 3). Criteria 10–12 in
`../MILESTONE_5_PLAN.md` define milestone acceptance.

## Intent

Let the user take selected meetings to another machine and bring them back without
losing identity, timing, participants, citations or audio integrity, and without ever
letting a package write outside the managed staging area or execute anything. The
package is the only portable form of the library; the raw SQLite file never leaves
the data root.

## Inherited contracts and pending handoffs

The accepted foundation is M2 A merge
`53712c5beedafc2d40e2abf10c13362a1c3c9f78` and contract-document merge
`73d3cb384bd422de6899d8c7b761f3f3159ea3f1`. M2 B merge
`b4b3d1beb9b05e33ae03ab8381e805aa6a23ffc8` contains the reviewed B5 source.
M3 B merged at `7239ba64e03e7e3230b36b5d8d952cefbbe54e47` and supplies search,
library, CLI and citation contracts. M4 B supplies storage and verification for
answers and claims. M5 A supplies the configured-root and migration handoff.

- Preserve the actual schema-2 catalog's immutable revision identity and number,
  active revision, segment timing and exact `revision_audio_assets` relationships.
  Audio belongs to the referenced revision, not whichever asset is newest.
  Unknown dates and unavailable timing remain null/unknown; do not infer them from
  paths, filesystem timestamps or export time. The manifest timestamp is only the
  export timestamp. Preserve participant IDs, nullable assignments and roles
  (R46/R48); speaker labels alone are not global participant identities.
- Receipt 3 and marker 3 are managed durability/recovery contracts, not permission
  to replay arbitrary package files. Package metadata is validated data; import
  uses the accepted M2 publication/reconciliation path. No parallel ingestion,
  receipt rebuild, FTS rebuild or provider transcription path is introduced.
  Pending operations, source markers and suppression records are not portable
  authority. Existing malformed-marker/unknown-owner warnings and native ownership
  and path guards remain fail-closed; import does not clear or bypass them.
- R42 suppression applies before export exposure and before import publication,
  including pending deletions and exact origin/fingerprint aliases. A surviving
  receipt or archive does not restore a deleted identity. Invalid/inaccessible
  suppression fails closed, without inferring purge authority. Final publication
  and cleanup must use B's accepted operation ownership and inventory.
- R50 specifies `memory.service.catalog_read_view(library)`: the caller opens and
  closes a fresh LibraryConnection without an active transaction; B owns the
  existing lock and the single read transaction. Its immutable
  `SuppressionSnapshot.suppressed_meeting_ids` and `fingerprint` include resolved
  aliases in that same view. Export reuses the guard's read internals under the
  same lock, without a second parser, nested transaction or writer migration.
- R51's private `_derived_row_purgers: list[Callable[[MemoryRepository, str], None]]`
  runs trusted SQL on the same connection at the start of the final delete
  transaction, before removing core relations and FTS rows. A purger owns no
  transaction, additional connection, file I/O or provider work. Failure rolls back
  core and derived SQL together and leaves deletion pending for idempotent replay.
  The hook applies to one catalog in its configured root. Under R88, M5 A
  owns coordination between the active root and the retained origin with
  proven ownership. Portable import and export confer no authority to purge
  or replay across roots.
- Search effects use the existing M3 R45 corpus generation/invalidation contract;
  ordinary listing remains insertion-stable. No new cursor, index or p95 allowance.

The seams below were checked against reviewed M2 B source `ec57204`.
`get_meeting` and `show` each open their own read scope. `_operation_locked`
is the existing migration-capable writer body. The export read uses the R50
internals and closes its SQLite transaction before streaming or publishing.
Where native ownership applies, preserve B's explicit registered roots and
bounded native-before-catalog owner acquisition under the publication lock.
`recovery_publication` and `_publisher_operation` implement R62 for native
session markers, parent/reservation and receipt proof. Portable import extends
the existing journal and repository without borrowing that native retry scope.

Compare the normalized local import origin and manifest fingerprint directly
with durable R42 pairs before inserting `ingest_sources`, even if the current
catalog has no row resolving that pair to an alias. Keep the UUID check as well.
Recognize the registered `import-*` role in startup staging cleanup and R54
deletion staging recovery after catalog loss. Extend the existing managed
inventory and receipt rebuild for the local group role while preserving ordinary
receipt 2/3, legacy audio-only lineage and trusted retry semantics. The exact
app-created export temporary is verified separately before R42 completes and
does not add filesystem work to the R51 SQL hook.

After M2 B's merge, the independent core comprises archive inspection/name and
size validation, manifest/hash handling, streamed export/extraction, and meeting,
revision, segment, participant and audio round-trip through M2's publication path.
It does not require settings UI or intelligence to implement those portions.
Claims and answers work starts after the R14 documentation merge and dispatch.
An answer-free synthetic core fixture proves only that subset. Empty
placeholders or omitted unfinished adapters cannot satisfy the answer/citation
acceptance below. The M3 handoff is incorporated in the core checkpoint.
The M5 A handoff gates final settings-root composition. After R14 and dispatch,
the claims adapter may proceed alongside M5 A work on disjoint files under
root's leases.
No temporary product flow or duplicate adapter is authorized to bypass a missing
dependency.

## Decisions

### Package format

A `.here.zip` archive (ZIP, deflate or stored) with:

- `manifest.json` with `format_version = 1`, exporter version, UTC timestamp,
  meeting IDs, each file's relative path, size and SHA-256, the `audio_included`
  flag, included participant and answer IDs, and `omitted` answer IDs.
- `meetings/<meeting-uuid>/meeting.json` (metadata, status, lifecycle events, legacy
  id), `revisions/<n>/revision.json` and `segments.json` for every revision,
  `audio/<asset-uuid>.wav` only when audio is included.
- `participants.json` and `speaker_assignments.json` for the included meetings.
- `answers/<answer-uuid>.json` with allowlisted answer data, ordered claims
  and citations for eligible answers. The export rules below define eligibility
  and when the manifest may list an answer ID in `omitted`.

Never included: the SQLite database, WAL or backups, absolute paths, `.env`,
credentials, logs, settings, pending operations or staging content.

Construct the manifest and entity documents from explicit field allowlists.
Portable content includes user-authored metadata and transcript evidence, entity IDs,
revision numbers, active and historical links, lifecycle events with their defined
payload fields, participant roles and assignments, and audio metadata and digests.
Represent revision audio links by their meeting, revision, asset and ordinal with
the validated source basename as a label. Resolve package audio through the asset
UUID and its package-relative entry, independent of that label.
Keep local revision origins, managed storage paths, warnings, local row versions,
operation markers, receipts and suppression evidence out of the archive. R95
ownership proof for native originals and pending cleanup state for retained
copies also stay local. Keep
hashes and sizes for all listed payloads and validate the projection on import.
Apply R68 before loading full JSON payloads on import and before publishing an
export. Cap the manifest at 8 MiB and all JSON at 32 MiB combined, including the
manifest and answer documents. The existing ceilings remain 10,000 entries,
20 GiB of uncompressed data and a 100:1 per-entry ratio.

### Answers and claims handoff

M4 B PR #34 merged at `ad110ccf8424bce9fceca25b518ab3388c738999` from reviewed
head `d852d967c1ea18a9f901751b55329181a2691b29`. Both have tree
`ac3d7812ee5eb4f993636a4d5543b04761ffbbdb`. Windows CI `46476864478` and
Windows package `46476864901` succeeded on the reviewed head. This satisfies
the source dependency. The M5 B documentation merge and dispatch remain
required before claims RED tests or implementation.

- Migration 3 (`grounded_answers` in `src/memory/database.py`) owns `answers`,
  ordered `claims` and ordered `claim_citations`. `answers.source_inventory_json`
  holds nonempty, sorted, unique `(meeting_id, revision_id, content_hash)` tuples
  for all admitted sources under R85, including uncited context. `Claim` and
  `Extraction` both occupy `claims`. Extractions carry the decision, task or
  blocker kind and nullable `owner_text` / `due_text`.
- In `src/intelligence/store.py`, `AnswerStore._read` enters R50.
  `_get_in_view` and `_load` load `ProductResult` (an `Answer` with identity,
  request, source IDs and history/cache flags), checking inventory provenance,
  suppression and citation membership. The `Answer` carries coverage, claims
  and extractions. For UI presentation, `present` reloads the result and resolves
  each `Citation` to its `CitationTarget` in its protected view. Export
  projects durable repository rows in the R50 view already open, including the
  R85 inventory, persisted answer and claim IDs and claim and citation
  ordinals. That view owns the lock and transaction. Keep `ProductResult` and
  `present` at their presentation boundary and avoid nested reads or locks.
  M3 owns exact meeting/revision/segment identity, Unicode quote and character
  bounds and the source's recorded or absent timing. Resolved playback paths
  stay local. Recheck the detached projection under R42/R50 before publication.
- `AnswerStore.save` uses `MemoryService._revalidate_answer_evidence` to
  check that prepared evidence is still active. `_insert` writes all three
  tables and the inventory through `MemoryService._operation()` in one
  repository transaction with a commit-time cancellation guard. Agree with
  M4 B on a verification seam for imported historical citations, whose source
  revisions can differ from the current active revisions.
- R82 keeps abstentions in the current query, outside durable storage, history,
  cache and the package. Under R83, local cache equivalence needs the request
  and configuration identity, the ordered admitted
  `(meeting_id, revision_id, segment_id, content_hash)` blocks, and coverage.
  Verified ZIP v1 membership establishes dependency closure. R83 equivalence
  requires local evaluation of those cache inputs. Imported answers can be
  consulted with citations and are ineligible for cache reuse. Exclude local
  `cache_key` values, usage and cost, provider prompts, payloads and
  configuration, and request-scope IDs outside verified sources.
- R51's `MemoryRepository.purge_derived_answers` deletes entire answers by
  inventory or citation in the final delete transaction. Foreign-key cascades
  remove claims and citations. On purge failure, rollback leaves deletion
  pending. R42 excludes suppressed or deleting sources from exposure,
  publication and recovery.

R92 governs total loss of the local catalog. Rebuild restores meetings from
complete, verified managed receipts after applying R42 suppression. A portable
answer can return only when the user explicitly selects a valid ZIP to import
again. Recheck current suppression, the full R85 inventory including uncited
dependencies, all citations, and answer and claim collision rules under the
destination writer, including when meetings are unchanged. R51 still purges
dependent answers on deletion. Restored answers stay outside the R83 cache.
The catalog remains the durable local store for questions and answers. Meeting
receipts carry no answer data, and rebuild does not import archives automatically.
In mixed histories, rebuild keeps portable and native revision roles distinct.
R95/R97 proof for a Here-created original is local to the producing library
and its verified relocation chain. A portable receipt, imported WAV or
reimported answer cannot supply that proof or extend cleanup to an external
archive or original. A native revision can rely on independently verified
local custody for its own original. Preserve pending cleanup when proof is
missing.

The decisions pending at the accepted handoff are in
[M5_PORTABILITY_PLAN.md](M5_PORTABILITY_PLAN.md#claims-and-answers-handoff).

### Export

`PortabilityService.export(ids, destination, include_audio, progress, cancellation)
-> ExportResult` uses the composed `MemoryService` and its configured root.
The memory-owned context `_portable_export_view(ids: tuple[str, ...]) ->
ContextManager[_PortableExportView]` validates canonical IDs, opens a fresh
connection and acquires the catalog lock. It reads all selected meetings and R50
suppression evidence in one read transaction. Suppressed or missing meetings are
unavailable through the existing typed errors. The detached view holds meeting
versions, the suppression fingerprint, all portable rows and relations, and
root-relative audio references held locally for streaming. It exposes neither
a connection nor a repository. Close the read transaction and connection. Under
the same catalog lock, use B5's bounded acquisition of existing per-meeting OS
owner leases and applicable native leases in stable order. Release the catalog
lock before returning the detached view. Keep the owner leases until export exits.
A live export excludes deletion of those meetings.

For answers, consider only R42/R50-visible records with at least one R85 source
in the selection. Resolve the full inventory, including uncited context, and
all citations. Any suppressed or pending-deletion source, missing dependency
or unresolvable source or citation excludes the answer entirely, including
its ID. When all dependencies resolve but one falls outside the selection,
record only the answer ID in `omitted`. When all sources and citations resolve
within the selection, include the answer. Audio is optional and its omission
alone leaves the verified textual evidence eligible.

The user set R89 in these terms.

> Incluir la pregunta original. El texto viaja junto con la respuesta y sus citas cuando todas las fuentes están incluidas.

Include the exact original question text with an eligible answer when a
question was recorded. Use the text only for display. A new query requires
an explicit user action through M4 B's query flow. Keep the question and all
other answer details out of `omitted`.

With audio, check space for the sum of asset sizes plus manifest and refuse early.
Use B5's managed path and role checks before opening each asset. Stream and verify
its recorded size and digest without holding a SQLite transaction. Missing or
invalid bytes prevent publication of an audio-included package.

Within the export view, `_open_export_destination(destination: Path) ->
ContextManager[_OwnedExportTemporary]` exclusively creates a temporary sibling of
the requested destination. Before writing the first package byte, durably register
the locally allocated operation ID, selected meeting IDs, exact transient sibling
and strong file and parent identities in the configured library. Keep only the
metadata needed to recover that operation. Bind the open output, rename and cleanup
to this scoped ownership proof. The Windows binding for checking file and parent
identity at use remains an implementation check. A name, path, operation
ID or successful check separated from the mutation is insufficient on its own.

Write to the owned output and finish and close the ZIP stream before publication.
The view's `publish(temporary: _OwnedExportTemporary, *,
cancelled: Callable[[], bool]) -> None` is a one-shot call within its context.
It reuses the existing catalog lock and R50 read internals with a fresh connection.
Recheck the suppression fingerprint, each meeting's `row_version`, and
the full ordered detached state used by the export, including participant,
assignment, event and audio relationships and managed references. A mismatch
raises `Conflict`. Close the read transaction and perform only the final atomic
rename of the proven sibling while retaining that same lock and the owner leases.
Keep the public R50 lifetime unchanged and use shared internals to avoid recursive
locks or BEGIN. Check cancellation immediately before the rename. Retire the local
registration after verified publication or cleanup of the owned temporary. If the
process dies after rename but before retiring the registration, verify the parent
and absence of that sibling without opening or removing the published archive.

On cancellation, failure or startup after a process kill, the scoped operation
cleans up only its proven transient sibling. Startup and deletion coordinate with
the existing catalog lock and meeting leases before retrying cleanup. Live exports
remain busy. If a registration, file or parent cannot be verified, retain it,
report a bounded recovery warning and leave cleanup pending. Deletion can complete
only after its required temporary cleanup is verified, with existing R42/R51
pre-acceptance and pending behavior. This proof is specific to the app-created
transient sibling. The existing managed-root purge still handles its own inventory,
and neither mechanism follows an external source path or claims authority over a
published ZIP, the destination directory or unrelated files. Keep registration
discoverable by startup if SQLite has to be rebuilt.

Text or Markdown export of one meeting from detail reuses `src/output/markdown.py`
and includes transcript and metadata only.

### Import

`PortabilityService.import_archive(source, progress, cancellation) -> ImportReport`:

1. Inspect the central directory without extracting: refuse more than 10,000 entries,
   more than 20 GiB declared uncompressed or a manifest `format_version` newer than
   supported. For each entry refuse an uncompressed size greater than 100 times
   its compressed size. A nonempty entry with zero compressed bytes is rejected.
   An empty entry does not exceed the ratio limit.
2. Validate every entry name: reject absolute paths, `..` components, UNC prefixes,
   drive prefixes, alternate data streams (`:`), Windows device names, names that
   normalize (NFC, case, trailing dots and spaces) to a duplicate, symlink entries,
   and anything outside the manifest.
3. Extract into `<data_dir>/.staging/import-<uuid>/` with bounded streaming,
   verifying each file's size and SHA-256 against the manifest as it is written.
4. Validate relations in staging: every revision and audio asset belongs to a
   listed meeting. Every answer inventory tuple must match an included meeting,
   revision and content hash. Every citation must resolve to its exact included
   revision and segment and match that answer's inventory and text evidence.
5. Publish through M2's recoverable operations (`pending_operations`, rename into
   `meetings/<uuid>/`, one transaction per meeting). The private
   `MemoryService._publish_portable_import(batch: _ValidatedPortableImport, *,
   cancelled: Callable[[], bool])
   -> tuple[_PortableMeetingOutcome, ...]` accepts detached, fully validated
   meeting bundles, a locally registered staging handle and the cancellation
   predicate. Preflight all meetings against the destination under the existing
   catalog lock before any meeting is published. Check UUID ownership, R42
   suppression, path and asset roles, and the complete portable projection.
   A shared participant UUID may be reused only for an exact display-name match.
   Equal names with different
   UUIDs retain their distinct identities. Cross-entity collisions and any
   differing content for an existing meeting UUID yield `conflict`, with no
   meeting published from that batch. An exact match yields `unchanged`, with
   no changes to local rows, files or provenance. Compare all portable fields
   and digests, excluding archive- and installation-local metadata. A no-audio
   package compares the same no-audio projection of the existing meeting and
   leaves existing audio intact, with local byte availability excluded from
   that comparison. Unsafe or suppressed input yields `rejected`. A batch
   stopped by a conflict reports `rejected` for otherwise insertable meetings.
   Each newly committed UUID yields `inserted`.
6. Before writing an answer, revalidate its inventory tuples and citations
   against durable local evidence within the destination writer transaction.
   This includes dependencies whose meetings reported `unchanged`. Apply R42
   and verify exact meeting, revision, hash, segment, Unicode quote and offsets.
   An existing answer with identical portable content is `unchanged` and
   causes no writes. The same ID with different content is a `conflict`
   and preserves the local answer.
7. Remove the staging directory on success or failure; a crash mid-publication is
   reconciled by M2 at next startup.

Before extracting any entry, open the memory-owned
`_portable_import_stage(inventory: _PortableImportInventory) ->
ContextManager[_PortableImportStage]`. Extend M2's private pre-journal
registration to bind `.staging/import-<uuid>` and its exact inventory to a
locally allocated operation ID. Under the existing lock, create the directory
exclusively and flush the local registration before releasing that lock or
extracting payloads. Keep its real OS operation lease in staging through
publication and ordinary cleanup. Only validated format-1 roles and
application-generated working paths enter the local inventory. This phase
writes only inside `.staging/`, including its registration and lease, and
reuses the existing catalog lock on the configured library.
Validate every child against that inventory and the existing path/ownership
guards before cleanup, including partial files in registered roles left by an
interrupted extraction. Unknown or ambiguous material is retained with a recovery
warning. Archive metadata never authorizes deletion, and a live import lease
prevents startup reconciliation from removing its staging. Remove owned payload
files before the local proof. Release and unlink the stage lease under the
catalog lock after payload cleanup, so Windows can remove the lock file without
an ownership gap. An interruption before registration can leave only the empty
stage and recognized registration or lease metadata.

Build each meeting's complete managed tree inside import staging before the
locked publication phase. Derive canonical local audio paths from asset UUIDs
under their first referencing revision, using the existing `audio_<uuidhex>.wav`
role and explicit links for reuse across revisions. Validate source labels with
the shared path policy and keep them as labels. Hold the same catalog lock and
applicable meeting owner leases from whole-batch preflight through the last
commit to keep the preflight valid. Use the existing publisher and reconciler to
register each new meeting's prepared operation in `pending_operations` before
atomically renaming the staged tree to its absent `meetings/<uuid>` destination.
The entity transaction inserts all revisions and exact IDs, numbers, active
pointer, timestamps and nullable values, segments, lifecycle events, participants,
assignments, assets, audio links, source evidence and active FTS through the
existing repository rules. It performs no file I/O.
Finish with local publication receipts and lifecycle state derived from committed
rows. Before the first member receipt can be observed, durably register the
import group and its exact member revision IDs against the meeting and local
operation. Every imported receipt is written in a group-bound role and identifies
its group from first publication. Use the portable role and binding to reject a
missing or malformed group reference without falling back to a legacy receipt or
trusted retry. Ordinary M2 receipts and retries keep their existing semantics.

The reconciler rolls back a prepared meeting when the local journal and catalog
prove its entity transaction did not commit. It completes durable evidence when
they prove the full commit. Emit local completion proof in the existing lifecycle
state only after verifying the full committed entity set and the exact registered
revision set with all matching local receipts and artifact identities. Keep group
registration and completion proof in managed local artifacts that survive catalog
loss. When restoring an absent catalog meeting, the existing rebuild accepts the
group as a unit after verifying that proof and every member. It retains a partial,
mixed, or unproven group for recovery without restoring a subset. Preserve that
requirement even when the meeting has later ordinary revisions. Extend the existing
delete inventory to cover the same registered managed roles.
Check cancellation before each meeting publication. A later kill or cancellation
preserves earlier committed meetings and leaves remaining meetings absent. Startup
reconciles meeting operations before removing their package staging and clears the
transient stage registration after verified cleanup.

Record the SHA-256 of the validated manifest bytes as the package fingerprint in
`ingest_sources` as one meeting-level source per inserted meeting. Its origin
is the normalized absolute local managed meeting directory, providing a per-meeting
key for the same package. Use that local origin on the imported revisions and derive
their managed storage paths from validated local IDs.
Treat package fingerprints as local import provenance and use the existing UUID
and exact normalized origin/fingerprint pairs for suppression. Never accept a
package-provided origin, tombstone, receipt or state as local authority.
An imported meeting retains its imported provenance after catalog rebuild.
Neither the package nor the managed import group establishes R95 ownership or
deletion authority over original native sessions, even when the import copied WAV
bytes into the library.

For `audio_included=false`, preserve asset IDs, sizes, hashes, recorded metadata
and exact revision links, using the existing `missing` state and a locally derived
managed path. No WAV is created and playback remains unavailable. Textual
evidence and its timing remain unchanged. With audio included, require the
declared WAV bytes and their verified sizes and digests. Apply the same complete
projection to playback-relevant availability so a no-audio copy cannot count as
unchanged for a package with audio bytes.

Nothing in a package is executed, opened as code, or followed as a path outside
staging. Imported audio becomes a managed copy; deleting the meeting later deletes the
copy, not the package.

### Configured root and relocation handoff

The composed application uses M5 A's [root admission and relocation contract](M5_SETTINGS_SPEC.md)
from [PR #36](https://github.com/srodriguez-lefebre/here/pull/36), merge
`a417059dcd5075536da431df76a8d9f3d6b03e9a`, reviewed head
`4565d628779f0d7ac879de2314087e0931ffb2a5`. The reviewed tree defines
`RootAdmission.active_work(root)` for ordinary jobs,
`RootAdmission.relocation(source, target)` for cutover, and `MigrateDataRoot`
for verified transfer and settings activation. Relocation excludes new work on both roots and drains admitted jobs
cooperatively. ZIP export, import and Markdown export acquire admission before
root-dependent I/O and hold it through snapshot or staging, streaming,
publication, cancellation, handle closure and cleanup. Use one admitted root
for the job even if UI state changes or the worker reports cancellation.
Keep the CLI bootstrap's pinned configuration through command teardown.
Qt workers use the controller's injected memory owner and retain its active
root admission until the service call and cleanup return. A stale desktop
selection fails before root I/O. Keep root admission outside the existing
catalog lock and connection lifecycle. Standalone central-directory
inspection that does no root I/O retains its existing contract.

Transfer a legitimate portable audio asset marked `missing` with its ID,
metadata, size, digest and exact revision links intact. Preserve the transcript,
recorded or absent timing and absence of WAV bytes. Available assets still
require verified bytes. The move neither promotes missing audio nor infers
timing from files or paths.

After excluding and draining work, and before the relocation takes its meeting
leases, inventories, copies or activates the destination, run B's narrow export
recovery under the publication lock held by A's `catalog_read_view`.
For each registration, use B's bounded native-before-catalog meeting lease order.
Invoke the dedicated export recovery through the composed memory owner while the
source view is open. Keep general reconciliation at its existing startup boundary.
The export recovery opens no additional connection or nested read view. It may
retire the registration after removing a proven temporary or verifying its
absence under the proven parent. It never follows or copies the final export
destination.

Check target collisions before publication, including entries under `.exports`,
without adopting target registrations as source authority. Verify remaining
source registrations under the same catalog lock. Startup recovery can return
without resolving a busy registration. If any operation remains
pending or its authority cannot be checked, return a generic blocked result
without exposing paths or archive details. Leave the active root, configuration,
published ZIP and unresolved material intact. Retry the move after the owner
resolves the pending operation.

For an imported citation after relocation, bind the historical root to the current
library through A's verified `retained_moves` chain and active directory and
catalog identities. Under the active root, use the complete managed import group
and its durable receipt. Verify exact meeting, revision, audio asset and ordinal
membership. The group's canonical relative WAV entry supplies
the bytes for size and digest verification without opening the retained origin.
Preserve the identity of active and historical revisions and
the existing behavior of native citations, R42 suppression and missing audio.
For a native revision that reuses a portable audio asset, verify the cited
revision's exact link and the portable owner's receipt and asset registration.
A moved absolute origin can identify historical provenance only after the
relocation proof binds it to the current group. It cannot supply a playback path.
An unavailable or unverifiable WAV leaves the guarded text and timing available
under the existing citation contract.
External ZIPs supply portable metadata and payloads during import. Playback
authority comes from the verified active import group alone. R98 protects the fixed
settings publication boundary. Portable identity and format retain their contract.

### UI and CLI

Library view gains Export selected (with audio checkbox) and Import package, both on
background workers with progress and cancel. CLI: `here meetings export ID... --out
PATH [--no-audio]` and `here meetings import PATH [--json]`, exit codes 0/2/3/4 as in
`PRODUCT_DESIGN.md` §5.

## Acceptance

- Export of three synthetic meetings with and without audio yields a manifest whose
  hashes match the files; the archive appears only after completion; cancellation
  leaves no partial file.
- Export refuses when free space is insufficient and when a meeting changed between
  snapshot and publish.
- Import into a fresh root reproduces meeting ids, legacy ids, revisions and their
  numbers, segments with times and speakers, participants, assignments, answers with
  citations and audio hashes; searching and seeking the imported meeting works.
- Reimport of the identical package reports `unchanged` for every meeting; a package
  with one modified revision reports `conflict` and leaves the library untouched.
- A hostile corpus (absolute path, `..`, UNC, drive prefix, ADS, `CON`, NFC and case
  duplicates, symlink entry, future manifest, 1:100,000 ratio entry, 10,001 entries,
  a file missing from the manifest, a hash mismatch) is rejected before publication,
  with nothing written outside `.staging/` and the staging directory removed.
- Process kill after extraction and before publication leaves the library unchanged
  after M2 reconciliation; kill after one meeting's commit leaves that meeting
  complete and the rest absent.
- Visible answers with selected sources and a valid dependency outside the
  selection contribute only their IDs to `omitted`. Unavailable dependencies
  exclude the answer and ID. Full closure permits export of the answer and
  its recorded question. Verify these rules with uncited sources and packages
  that omit audio.
- Import revalidates every source and citation against durable local evidence,
  including unchanged meetings. An identical answer reimports unchanged and
  an ID conflict preserves local content. Imported citations are consultable
  after verification. Imported answers remain outside the R83 cache.
- Full Windows CI suite passes with temporary roots and synthetic packages only.

## Boundaries

No cloud transfer, no sharing links, no merging of two libraries beyond import, no
encryption of packages, no import of formats other than `.here.zip` and the M1
session folders already handled by M2 ingestion.

## Technical references

- [zipfile](https://docs.python.org/3/library/zipfile.html): central directory
  inspection, `ZipInfo.file_size` and `compress_size` for ratio checks.
- [Windows naming conventions](https://learn.microsoft.com/windows/win32/fileio/naming-a-file):
  reserved device names, trailing dots and spaces, alternate data streams.
