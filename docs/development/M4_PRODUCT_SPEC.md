# M4 answers persistence, UI and CLI specification

Status: contract preparation on M3 0.4.0 (`7239ba6`, PR #30). Ruling 20 authorizes
M4. The A handoff is pinned to the approved head of
[PR #32](https://github.com/srodriguez-lefebre/here/pull/32).
T4/T5 await the documentary contract merge and root dispatch. Under CLAUDE §11,
B may start on the reviewed A branch with its PR open and rebase after A merges.
`PRODUCT_DESIGN.md` §3, §5, §6 and §8 govern the design under ruling 3.
`../MILESTONE_4_PLAN.md` sets the Spanish plan and acceptance criteria.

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

**Reviewed A handoff.** T1 at `429c88b` introduced
`Retriever.retrieve(request, *, after_ordinal=None, revision_id=None) -> RetrievalResult`
with `blocks`, `coverage` and `snapshot`. `Coverage` carries segment and meeting counts
plus `truncated` and `degraded`. The R79 memory `EvidenceSnapshot` carries the query,
exact source blocks, truncation/degradation and continuation fields. Every block
has meeting, revision and segment IDs and the revision content hash.
`Retriever.revalidate(snapshot)` delegates to `SearchService.revalidate_evidence`
against active evidence. M3 resolves historical citations independently.

The T2 checkpoint `a06ce01` has independent review, a passing focus (68/68)
and a recorded Windows full run (1,772 passed, 121 skipped, zero failures).
`IntelligenceService.ask(QuestionRequest, cancellation: Event, *, progress=None)`
and `extract(ExtractionRequest, cancellation: Event, *, progress=None)` both return
`Answer`. Progress is an optional `Callable[[Coverage], None]`. The local match
path retrieves once. The summary/extraction path pins the revision across batches,
renumbers evidence IDs across the collected blocks and revalidates the combined
snapshot. Both methods return the answer alone.

**T3 evidence at the A handoff.** The independently approved PR #32 head
`c4ce3b227dd16adf701c4a3b9f32bd25fff1a95e` has the same source, tests and
build inputs as the reviewed and measured `81846b4c085678a7cf18407779b701980536cc04`.
The local Windows suite recorded 1,819 passes, 122 skips and zero failures.
The simulated focus passed 115 cases with one R19 skip. A separate R19 run with
synthetic data passed on `gpt-6-luna`. The additional synthetic control resolved
two citations from three eligible meetings with one mock POST and preserved
measured 0 ms and absent timing. Hosted Windows CI, packaging and merge for
PR #32 remain pending.

- `models.py:117–149` and `verifier.py:21–46,135–203`: `Answer` contains
  `mode`, nullable `model`, `coverage`, `claims`, `extractions`, nullable `message`
  and execution `status`. A verified question yields claims with a boolean
  `uncertainty` and passive citations with exact original quotes and Unicode
  offsets. A verified extraction yields extractions with literal nullable
  `owner_text` and `due_text` and passive citations that may carry identity alone.
  `Verified` is internal. Persist and present the service's verified DTOs.
- `verifier.py:108–124,183–198`: supplied fields absent from the cited blocks
  fail verification. An optional owner or due value found in cited evidence
  survives only if it is supported in a clause containing the literal
  extraction action. A value found only in another clause becomes null.
  `local.py:96–104` keeps the due date null when its relative clause
  describes the object of the task, such as a report that was sent on Friday.
  Persist and replay those nulls through storage, Qt and CLI.
- `retrieval.py:40–44,82–113`, `service.py:138–170,201–250` and
  `verifier.py:32–46,127–132`: the service verifies against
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
- `service.py:50–94,104–118,145–199`: a cancelled request yields
  `status="cancelled"` at the service's event checks. Local stale evidence yields
  abstention. Provider `corpus_changed`, snapshot mismatch or failed source
  revalidation can yield `VerificationFailed`. The provider gets at most one
  repair for a rejected result. Configuration, refusal and transport failures
  can yield a redacted `ProviderUnavailable`. A fresh R50 revalidation checks
  the exact snapshot before the first transport and again before any repair.
  The R50 view is released before each call. A third check runs before return
  on the repair path, or a second on first-attempt success. Cancellation is checked
  before and after each guard. A stale snapshot or library guard failure stops the
  provider path with `VerificationFailed` if cancellation has not been accepted.
  A verified empty payload can return `insufficient_evidence` with model and
  coverage. Early no-evidence abstention can return without contacting a
  provider or resolving a model.
- `providers.py:82–100,158–208`, `service.py:131,176–184` and
  `tests/test_intelligence_provider_smoke.py:34–46,77–80`: the production adapter
  returns the parsed `ProviderResult` and the service reports the configured
  model. R80 selects `gpt-6-luna` by default. The smoke separately observes
  reported input, output and total tokens.
  Production has no handoff for usage, cost, provider cache metadata or prompt
  and schema versions. B's cache key and hit indication describe reuse of a
  stored answer. Provider-reported cache usage, if wired, describes a provider call.

### Private preparation and publication contract for B

1. Prepare from the existing `QuestionRequest | ExtractionRequest`,
   cancellation `Event` and optional `Callable[[Coverage], None]`. A collects
   evidence once into `RetrievalResult` with ordered `EvidenceBlock` records,
   `Coverage` and the exact memory `EvidenceSnapshot`. For a provider request
   eligible for lookup, prepare its `GroundedRequest` over those same ordered
   blocks and bind the invocation's provider configuration. The block IDs carry
   the correspondence to the ordered snapshot. A preparation contains the
   original typed request, `RetrievalResult`, optional `GroundedRequest` and
   bound configuration identity. Keep it in memory for the invocation.
   An early outcome returns its existing `Answer` directly. Typed errors keep
   their existing behavior.
2. B checks cancellation, the explicit mode and the required provider
   credential before the guarded R83 lookup. Use the preparation for that
   lookup and release the R50 view before any transport or writer operation.
   Check cancellation again on leaving the R50 view and immediately before
   publishing a hit. If cancellation is accepted at either check, return the
   cancelled outcome without publishing the cached answer, writing or
   contacting the provider. On a miss, execute that same preparation. Local
   execution consumes its blocks. Provider execution uses its `GroundedRequest`
   for initial transport and changes only the repair guidance on repair. A
   retains its fresh R50 checks, then verifies the `ProviderResult` against the
   sent blocks and snapshot.
3. Execution takes the preparation and the original cancellation `Event`.
   Its private result carries the checked `Answer`, the same preparation
   and nullable provider usage. B derives the durable revision inventory from
   the prepared blocks, including uncited context. For a fresh durable result,
   revalidate the exact sources inside the serialized writer operation and
   arbitrate cancellation before committing the answer and inventory atomically.
   Fresh and cached results share the public `Answer` shape. Only the B
   presentation layer receives the cache-hit marker. Keep the snapshot and
   request-local IDs out of `Answer`.

Capture provider identity and the resolved model once during preparation using
the operation-scoped settings and the configured adapter. Reuse the same bound
configuration for lookup, generation, repair and persistence, without rereading
model configuration after preparation. Define explicit stable version
identifiers at the owners of the base instructions and repair
guidance, and of the `ProviderResult` schema. Advance the corresponding
identifier when its contract changes. Keep local mode independent of provider
configuration, with null provider and model and explicit versions for local
answer behavior and shape. Keep credentials out of cache identity and persisted
metadata.

Under R84, project usage in the SDK adapter from the official `response.usage`
fields `input_tokens`, `output_tokens`, `total_tokens` and
`input_tokens_details.cached_tokens`. Pass those nullable counts beside the
parsed result on the private execution path, leaving the public provider
protocol and `ProviderResult` schema intact. Persist only counters for the
attempt whose output produced the verified answer, including the repair attempt
when it produced that answer. Preserve reported zero and use null for each
missing value. A cache hit makes no new provider call and reports no new usage.
Leave cost null unless the provider supplies an authoritative cost value.
Keep token counts as usage and omit price estimates.
Keep raw wire payloads, SDK responses and headers out of the handoff and storage.
[OpenAI Responses usage fields](https://developers.openai.com/api/reference/resources/responses/methods/create)

The private contract above is defined against PR #32 at the reviewed head
pinned here. Land the documentary contract PR before B starts.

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
as `completed`. A retry can mark it `historical`.

Under R82, display `insufficient_evidence` only for the current query and return
the existing `Answer` unchanged. This applies to a local no-hit, an invalid guard
that ends in abstention and a valid empty provider result. Keep the question and
dependencies in memory for that request only. An abstention creates no durable
answer, history or cache entry. A repeat query evaluates the request anew.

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

`cache_key` hashes the question, mode, provider, model, prompt and schema version,
budget, scope, request filters and the `content_hash` of every revision used.
Under R83, a hit also requires exact equality between the evidence that produced
the stored answer and the evidence admitted by current R50 retrieval. Compare the
ordered sequence of `(meeting_id, revision_id, segment_id, content_hash)` and
the answer's coverage (`segments`, `meetings`, `truncated`, `degraded`). The
comparison may be encoded in the key or enforced as a predicate before serving
the hit. Revisions with identical content can supply different citations, and
ranking or budget selection can change the admitted blocks while both revisions
remain active. Keep the distinct durable revision inventory for R51 purge and
invalidation. A request that satisfies the cache checks returns the stored
answer marked as cached.

When a retry activates a new revision for any source meeting in the inventory,
affected answers become `historical`. The UI shows them as such and offers
explicit regeneration. Before saving and publishing a fresh result, use A's
active-source validation and guard the save against a revision switch or deletion
between validation and write. Bind the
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
For `--mode provider`, validate arguments and scope first, then check for the
credential before returning any result. A missing credential yields exit 5
with a configuration hint even when the request has an otherwise eligible
cache hit or would abstain because no evidence was found.

Use this single JSON projection for result output from both commands. The
fields map to `src/intelligence/models.py:116–149` and
`src/memory/models.py:286–309`, with the cache-hit marker supplied by B.

| Value | JSON fields |
| --- | --- |
| Result | `mode`, `model`, `status`, `message`, `cached`, `coverage`, `claims`, `extractions` |
| Coverage | `segments`, `meetings`, `truncated`, `degraded` |
| Claim | `kind`, `text`, `uncertainty`, `citations` |
| Extraction | `kind`, `text`, `owner_text`, `due_text`, `citations` |
| Citation | Full `meeting_id`, `revision_id`, `segment_id`, nullable `quote`, `start_char`, `end_char` from the passive reference, and `title`, `started_at`, `start_ms`, `end_ms`, `timing_source`, `status` from guarded memory resolution |

Use `Answer.status` at the top level and the resolved `CitationTarget.status`
inside citations. `cached` is always boolean and is true only for a served B
cache hit. Emit every listed key, keep empty collections as arrays and preserve
nulls, measured zero and original Unicode quote offsets. Project fields
explicitly before passing the result to the CLI emitter. Keep the full
`CitationTarget` in-process for navigation. Keep backend paths, full resolved
segment text, internal snapshots, sent IDs, provider usage, raw payloads and
secrets out of CLI JSON.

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
- A local no-hit, an invalid guard that yields abstention and a valid empty
  provider result each display `insufficient_evidence` for the current query.
  Each leaves no durable answer, question, dependencies, history or cache entry.
  Repeating the query evaluates it anew.
- The cache key changes when the `content_hash` of any evidence dependency changes,
  including a source supplied as context without a citation. A retry of a dependency
  marks affected answers `historical`. A retry of a meeting selected only in scope
  leaves the historical status unchanged. The cache key stays unchanged for that
  control when the admitted blocks and coverage stay the same. The UI shows the
  badge and regenerates only on explicit action.
- A repeat query hits only when the ordered R50-admitted block identities and
  hashes and the user-facing coverage match exactly, with the same request
  and configuration inputs. Equal revision hashes with different source IDs,
  reordered blocks and different coverage each miss.
- A synthetic canary key and canary prompt phrase are absent from the database, logs
  and artifacts after a provider-mode run with mock transport.
- Qt tests: scope control never defaults to whole library; provider notice shown once
  per session; cancellation ends in `cancelled`; synthesis label visible; citation
  button opens detail and requests the exact seek when a timestamp exists and shows
  "Sin marca de tiempo" otherwise; provider error offers local mode.
- Stale result from a superseded request or a closed view is dropped.
- CLI: missing scope exits 2. `--mode provider` without key exits 5 with a
  configuration hint on a cache miss, an otherwise eligible hit and a valid
  query that would abstain for lack of evidence. The JSON schema is stable
  across both commands, with exit codes as listed.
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
