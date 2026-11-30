# M4 answers persistence, UI and CLI specification

Status: contract preparation on M3 0.4.0 (`7239ba6`, PR #30). Ruling 20 authorizes
M4. Root confirms the actual A handoff and lands the required contract PR before
dispatch. Under CLAUDE §11, B may start on the reviewed A branch with its PR open
and rebase after A merges. Governing design:
`PRODUCT_DESIGN.md` §3, §5, §6 and §8, a taken decision (ruling 3). Spanish plan and
acceptance criteria: `../MILESTONE_4_PLAN.md`.

## Intent

Keep every verified answer and extraction as durable, citable records that are
invalidated honestly when the underlying revisions change or a meeting is deleted,
and expose the grounded core to the user through a Qt "Preguntar" view, an
extraction view and two CLI commands. Nothing persisted can reproduce a deleted
meeting; nothing shown can hide which claims are synthesis.

## Decisions

### Inherited contracts and A handoff

M3 0.4.0 supplies the R42 durable suppression registry, R50 `catalog_read_view`,
phase-aware R51 deletion and the R52 same-service ownership boundary. M3's
`LibraryView.open_target` accepts a passive `Citation` and resolves it against
memory, including historical revisions. A missing or unvalidated WAV can leave
verified segment text available. Seek uses original timing and playback stays
user-initiated.

**Provisional A handoff.** T1 candidate `429c88b` exposes
`Retriever.retrieve(request, *, after_ordinal=None, revision_id=None) -> RetrievalResult`
with `blocks`, `coverage` and `snapshot`. `Coverage` carries segment and meeting counts
plus `truncated` and `degraded`. The R79 memory `EvidenceSnapshot` carries the query,
exact source blocks, truncation/degradation and continuation fields. Every block
has meeting, revision and segment IDs and the revision content hash.
`Retriever.revalidate(snapshot)` delegates to `SearchService.revalidate_evidence`
against active evidence. M3 resolves historical citations independently.

T2 candidate `981fb04` supplied the initial map. The coordinated checkpoint
`a06ce01` has independent review and a passing focus (68/68), with full-suite
verification still pending in the coordinated status.
`IntelligenceService.ask(QuestionRequest, cancellation: Event, *, progress=None)`
and `extract(ExtractionRequest, cancellation: Event, *, progress=None)` both return
`Answer`. Progress is an optional `Callable[[Coverage], None]`. The local match
path retrieves once. The summary/extraction path pins the revision across batches,
renumbers evidence IDs across the collected blocks and revalidates the combined
snapshot. Both methods return the answer alone.

**Provisional T3 map.** These observations refer to candidate
`46d740be60ac964ac4c342c4ec54a531ca422de0`. T3 review and verification are pending.

- `models.py:117–149` and `verifier.py:20–45,118–185`: `Answer` contains
  `mode`, nullable `model`, `coverage`, `claims`, `extractions`, nullable `message`
  and execution `status`. A verified question yields claims with a boolean
  `uncertainty` and passive citations with exact original quotes and Unicode
  offsets. A verified extraction yields extractions with literal nullable
  `owner_text` and `due_text` and passive citations that may carry identity alone.
  `Verified` is internal. Persist and present the service's verified DTOs.
- `retrieval.py:40–44,82–113`, `service.py:138–181,192–241` and
  `verifier.py:31–45,110–115`: the candidate verifies against
  `GroundedRequest.blocks` and the matching `EvidenceSnapshot.blocks` in order.
  Sent IDs are unique request-local `E1`, `E2`, …, including across collection
  batches, and repair reuses the same blocks. The verifier resolves cited sent
  IDs to source identity. Carry the exact in-memory snapshot and its sent-ID/source
  correspondence through the internal publication seam. Derive the durable
  inventory from all consumed or sent blocks, including uncited context. The
  public `Answer` currently carries neither the snapshot nor the sent-ID mapping.
  `providers.py:103–118` projects each sent block to `id`, `meeting_id`,
  `revision_id`, `segment_id` and `text` for the provider. The CLI and durable
  store have their own projections.
- `service.py:50–94,104–118,145–190`: a cancelled request yields
  `status="cancelled"` at the service's event checks. Local stale evidence yields
  abstention. Provider `corpus_changed`, snapshot mismatch or failed source
  revalidation can yield `VerificationFailed`. The provider gets at most one
  repair for a rejected result. Configuration, refusal and transport failures
  can yield a redacted `ProviderUnavailable`. Successful verification proceeds
  through independent memory revalidation and a cancellation check before
  return. A verified empty payload can return `insufficient_evidence` with model
  and coverage. Early no-evidence abstention can return without contacting a
  provider or resolving a model. The durable commit and cancellation
  arbitration belong to B.
- `providers.py:82–100,158–208`, `service.py:131,182–190` and
  `tests/test_intelligence_provider_smoke.py:34–46,77–80`: the production adapter
  returns the parsed `ProviderResult` and the service reports the configured
  model. R80 selects `gpt-6-luna` by default. The smoke separately observes
  reported input, output and total tokens.
  Production has no handoff for usage, cost, provider cache metadata or prompt
  and schema versions. B's cache key and hit indication describe reuse of a
  stored answer. Provider-reported cache usage, if wired, describes a provider call.

At A PR opening, confirm the reviewed interface for the internal publication seam
and the exact cancellation and typed error behavior. Settle which production
metadata A provides, including nullable usage/cost, any reported cache usage,
provider identity and prompt/schema version provenance. Keep unavailable reported
values null. Bind the representation and replay of abstention, cache identity
for the supported request variants, and the final CLI projection before freezing
T4/T5. Keep the public result types. Land the documentary contract PR before B
starts. This map records static observations.

### Persistence

A migration adds `answers`, `claims` and `claim_citations` to the M2 catalog.
`answers`: UUID, question, mode, provider, model, prompt and schema version, scope
(selected meeting ids or whole-library flag), coverage, status
(`completed`, `cancelled`, `failed`, `historical`), created_at, cache_key, usage
fields nullable. `claims`: UUID, answer FK, kind (`evidence`, `fact`, `synthesis`,
`uncertainty`, `decision`, `task`, `blocker`), text, owner_text and due_text nullable,
ordinal. `claim_citations`: claim FK, meeting FK, revision FK, segment FK, quote,
offsets nullable. Use FKs for integrity and dependent claim/citation cleanup.

Preserve local evidence, user-facing claim and extraction kinds, claim uncertainty
and literal owner/due text. Map the execution status (`ok`, `insufficient_evidence`,
`cancelled`) separately from the durable lifecycle. A published `ok` result begins
as `completed`. A retry can mark it `historical`. Bind abstention representation
and replay to the reviewed A result semantics before freezing the storage contract.

Deleting a meeting removes the entire answer, including claims and citations for
other meetings, through R51's private SQL purger. Register it on the same composed
`MemoryService`. The purger identifies affected answer IDs before core relationships
are removed, using the union of citation sources and all recorded evidence
dependencies. It deletes them in the existing final cleanup transaction on the
supplied repository connection. It runs no transaction control, other connection,
I/O or provider call. Failure rolls core and derived rows back together and keeps
the deletion pending and hidden for replay. Preserve the R52 roots and leases and
the existing cleanup of DB/WAL and managed backups before durable completion.

Save the answer and its durable evidence dependency inventory atomically. Record
distinct `(meeting_id, revision_id, content_hash)` tuples for every source used to
produce the answer or supplied as context, including sources with no visible citation.
Requested scope and visible citations do not substitute for this inventory. Keep
the inventory within the three planned tables. An association field in `answers`
is a candidate; bind the representation at the A/B handoff. The inventory stores
source metadata. Keep the full snapshot in memory for revalidation. Keep transcript
copies beyond the intended result, raw provider payloads, evidence-bearing prompts,
headers and secrets out of storage and logs.
Store usage and cost only when supplied by the provider.

### Cache and invalidation

`cache_key` is a hash of question, mode, provider, model, prompt and schema version,
budget, scope and the `content_hash` of every revision used. A repeated question with
the same key returns the stored answer marked as cached. When a retry activates a new
revision for any source meeting in the inventory, affected answers become `historical`;
the UI shows them as such and offers explicit regeneration. Before saving and
publishing a fresh result, use A's active-source validation and guard the save
against a revision switch or deletion between validation and write. Bind the
writer-side validation with the memory owner under `MemoryService._operation` and
`MemoryRepository.transaction()`. Use the operation's loaded deletion records
and shared alias resolution. Keep this validation and persistence in the same
serialized write boundary. R50 uses a separate fresh read connection and lease;
release it before provider calls or writes.

Check cancellation at the durable publication boundary after writer-side source
validation. If cancellation is accepted before commit wins, stop publication,
discard the in-flight result and leave no persisted answer, cache entry or completed
status from that request. If commit wins, report the committed result honestly.

Read cached and historical records under R50. Suppress the entire record if any
source meeting in its source inventory or citations is pending/complete suppressed,
deleting or absent, before cache
reuse or presentation. Historical display requires guarded, still-resolvable source
identity; it does not satisfy active-evidence publication or a fresh cache lookup.
An invalid guard fails closed. A deletion invalidates affected in-flight requests
and clears the corresponding displayed text; the UI callback does not own purge.

### Qt "Preguntar" view

`src/ui/intelligence.py` adds a view reachable from the M3 library: a scope control
showing the selected meetings or an explicit "toda la biblioteca" switch (never on by
default), the question field, the mode selector defaulting to local, a one-time per
application session notice of what provider mode sends, progress with cancellation,
and the result as answer cards. Each card shows the claim kind as a visible label,
the text, and citations rendered as buttons with real title, real date and timestamp
only when the segment has one. A citation button opens the M3 detail and player at
that segment by passing the passive `Citation` to M3; without a timestamp it opens the
text with "Sin marca de tiempo". Coverage reads "Se consultaron N fragmentos de M
reuniones" and marks truncation. Historical answers carry a badge and a regenerate
action. Errors from the provider show their state and a button to switch to local
mode; nothing is relabeled as AI output silently.

### Extraction view

From a meeting detail: "Extraer" produces decisions, tasks and blockers with the same
cards and citations, batched with progress and cancellation for the whole meeting;
local mode labels items "Candidato detectado".

### Threads and request identity

All service calls run in `BackgroundJobs` workers from `src/ui/bridge.py`; the Qt
thread never blocks. Each request has an identity; results for a superseded request
or a closed view are dropped. Extend the existing deletion acknowledgement path for
affected view/request invalidation. Keep the worker-side bounded ACK and Qt-thread
ownership. After an accepted deletion, callbacks may not restore suppressed text.

### CLI

`here ask "pregunta" [--meeting ID ...] [--all] [--mode local|provider] [--json]`
and `here extract ID [--mode local|provider] [--json]` under a new `ask`/`extract`
pair in `src/cli.py`, calling the same `IntelligenceService`. Omitting both
`--meeting` and `--all` is exit 2. Exit codes: 0 success, 2 invalid input, 3 not
found or conflict, 4 integrity or IO, 5 provider unavailable or verification failed.
Bind the JSON allowlist at the A handoff. The candidate fields below map to
`src/intelligence/models.py:116–149` and `src/memory/models.py:286–309` on the
provisional T3 head. Confirm the exact output keys, null handling and any
B-owned status or cache fields before freezing the CLI tests.

| Value | Candidate allowlist |
| --- | --- |
| Result | `mode`, `model`, `status`, `message`, `coverage`, `claims`, `extractions` |
| Coverage | `segments`, `meetings`, `truncated`, `degraded` |
| Claim | `kind`, `text`, `uncertainty`, `citations` |
| Extraction | `kind`, `text`, `owner_text`, `due_text`, `citations` |
| Citation | Full `meeting_id`, `revision_id`, `segment_id`, optional `quote`, `start_char`, `end_char` from the passive reference, and `title`, `started_at`, `start_ms`, `end_ms`, `timing_source`, `status` from guarded memory resolution |

Preserve missing timestamps and measured zero. Project fields explicitly before
passing the result to the CLI emitter. Keep the full `CitationTarget` in-process
for navigation. Keep backend paths, full resolved segment text, internal
snapshots, sent IDs, raw provider payloads and secrets out of CLI JSON.

## Acceptance

- Migration adds the three tables with FKs; `foreign_key_check` and `integrity_check`
  pass; the M2 future-schema rejection still works.
- Deleting a meeting removes every answer citing it, its claims and citations; after
  restart no text from that meeting exists in `answers`, `claims`, FTS, managed
  backups or caches (canary phrase search). Include an answer with an uncited
  context dependency and a meeting selected only in scope as the control.
  Deletion of the scope-only meeting does not purge the answer. Deletion of the
  uncited source purges the entire answer and its derivatives.
- Deletion during an in-flight request discards the result; the UI shows no text from
  that meeting afterwards.
- The cache key changes when the `content_hash` of any evidence dependency changes,
  including a source supplied as context without a citation. A retry of a dependency
  marks affected answers `historical`. A retry of a meeting selected only in scope
  leaves the cache key and historical status unchanged. The UI shows the badge and
  regenerates only on explicit action.
- A synthetic canary key and canary prompt phrase are absent from the database, logs
  and artifacts after a provider-mode run with mock transport.
- Qt tests: scope control never defaults to whole library; provider notice shown once
  per session; cancellation ends in `cancelled`; synthesis label visible; citation
  button opens detail and requests the exact seek when a timestamp exists and shows
  "Sin marca de tiempo" otherwise; provider error offers local mode.
- Stale result from a superseded request or a closed view is dropped.
- CLI: missing scope exits 2; `--mode provider` without key exits 5 with a
  configuration hint; JSON schema stable across both commands; exit codes as listed.
- Full Windows CI suite passes offscreen with a synthetic key and temporary roots.

## Boundaries

No embeddings, no automatic extraction after recording, no editing of claims, no
provider settings UI (M5), or export of answers (M5). B consumes the grounded core.
The sole exception is its internal publication seam for the result and ephemeral
snapshot. Bind that seam to the reviewed A handoff before B starts. Preserve A's
public API, request and result behavior, and grounding and
verification rules.

## Technical references

- [SQLite foreign key actions](https://www.sqlite.org/foreignkeys.html): cascade
  semantics used for answer removal.
- `src/ui/bridge.py` (`BackgroundJobs`) and `src/ui/contract.py`
  (`ApplicationUiAdapter`): the existing worker and adapter pattern the view follows.
