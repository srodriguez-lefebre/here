# M4 answers persistence, UI and CLI implementation plan

> **For agentic workers:** read `CLAUDE.md` first. Task-by-task, red/green tests, self
> review, then independent agent review. Root owns leases, integration and merges.
> Steps use checkbox syntax. **Status: contract preparation only (ruling 20).**
> The A handoff is pinned to approved PR #32. Land the documentary contract PR
> and await root dispatch. Rebase after A merges (CLAUDE §11).

**Goal:** Durable, honestly invalidated answers and extractions, and the user-facing
"Preguntar" view, extraction view and CLI commands over the grounded core.
**Architecture:** three catalog tables with FKs and an R51 whole-answer SQL purger;
a guarded cache over revision hashes; Qt views on `BackgroundJobs` workers with
request identities; CLI as a thin adapter over the same service.
**Tech Stack:** Python 3.13, `sqlite3`, Pydantic, PySide6, Typer, pytest-qt; no new
dependency.
**Spec:** `docs/development/M4_PRODUCT_SPEC.md`.
**Plan (Spanish):** `docs/MILESTONE_4_PLAN.md`.

## Global constraints

- Deleting a meeting leaves no text of it in answers, claims, FTS, caches or managed
  backups; this is tested with a canary phrase after restart.
- No raw provider payloads, evidence-bearing prompts, headers or secrets persisted or
  logged.
- Whole-library scope is never the default and never inferred from an empty selection.
- The provider notice is shown once per application session; no repeated dialogs.
- Synthesis is always labeled; citations show real titles, dates and timestamps only
  from the memory.
- The Qt thread never blocks; every service call is a `BackgroundJobs` job with an
  identity.
- `intelligence/` and `memory/` stay free of Qt and Typer. Touched files leave ruff
  clean and formatted; no new mypy errors in them (`CLAUDE.md` §6).

## Handoff and file ownership

- M3 0.4.0 (`7239ba6`, PR #30) supplies R42/R50 suppression, the R51 deletion
  lifecycle and R52 composition, the Qt deletion ACK, and passive `Citation`
  navigation. Use the same injected memory service, roots and jobs.
- Use the private preparation and result contract in the SPEC, pinned to
  approved A PR #32 head `c4ce3b227dd16adf701c4a3b9f32bd25fff1a95e`.
  Its source, tests and build inputs match the measured `81846b4` tree.
  Hosted CI, packaging and merge for A are pending. Keep the public API
  and grounding. Land the documentary contract PR and wait for root's §11
  dispatch before freezing or implementing T4/T5.
- Carry `tests/fixtures/answer_dependency_cases.py` from `0ce18f0`, which extends
  `9d74e39` with `IDENTICAL_CONTENT_DISPLACEMENT` for R83. Resolve the other
  passage keys and canaries with `tests/grounded_fixtures.py`. Control
  the sent set independently of ranking. `UNCITED_CONTEXT` distinguishes an
  uncited source from a meeting only in the requested scope. `MULTI_MEETING`
  covers shared-revision deduplication, and `BLUE_RETRY_REPLACEMENT` changes the
  source hash while preserving cited text. Obtain IDs and hashes through memory.
- T4 owns schema, storage and cleanup. T5 consumes the T4 store, cache, guarded
  publication and invalidation interfaces. Root serializes the migration, shared
  `service.py` and `providers.py` integration with A and the 0.5.0 bump. M5 B
  claims/answers remain a future consumer of accepted R51 cleanup and storage
  contracts.

## Review focus

- The R51 purger deletes whole affected answers before core relationships vanish.
  A failed cleanup rolls back together and R42 suppression hides pending records.
- A result arriving after its meeting was deleted or its view closed.
- The saved dependency inventory includes uncited context and is atomic with the
  result. Trace it to all consumed or sent blocks across batches and repair.
  R42/R50 exposure, cache and history, and R51 purge consume it.
- A keeps its fresh R50 checks before initial transport, repair and return.
  T4 uses its own writer-side check and cancellation arbitration for durable
  publication. A cache hit uses a guarded read, checks cancellation on leaving
  that view and immediately before publication, and avoids provider transport.
- Owner and due nulls survive persistence and presentation. The provider
  retains a supplied optional field only with same-clause support for the
  extraction action. Local due dates attached to the object of a task stay null.
- Cancellation accepted while a verified result waits for the writer guard,
  and the outcome when durable commit wins.
- Historical marking when only one of several cited meetings was retried.
- Canary leakage into logs through `str(exc)` on provider errors.
- CLI scope parsing, typed errors and the shared JSON allowlist for both commands.

### Task 4: Persistence, cache and invalidation

**Files:** `src/memory/database.py` (migration), `src/memory/models.py`,
`src/memory/repository.py`, `src/memory/service.py` (existing R51 purger binding),
`src/intelligence/store.py`, `src/intelligence/service.py` and the private
adapter metadata projection in `src/intelligence/providers.py`; tests in
`tests/test_intelligence_store.py`, `tests/test_memory_service.py`.

**Interfaces:** `AnswerStore.save(answer) -> AnswerRecord`, `find_cached(cache_key)`,
`mark_historical(revision_id)`. Bind the key and guarded lookup interfaces to
R83. Bind the private SQL purger to `MemoryService._derived_row_purgers` in
`_finish_delete`, before FTS and core cleanup. Compose it for deletion and replay
as well as ask and extract. Cache/history reads use `catalog_read_view`. Writer validation uses
`_operation`, `_catalog_records`, `_suppressed_meeting_ids` and the existing
repository transaction. Bind historical marking to effective activation at
`_ingest_session` / `MemoryRepository.activate_revision`; account for the separate
import activation path and state-only `finish_attempt`. Confirm final store
interfaces and durable serialization against A before implementation.
Derive the key from the request inputs, including purpose, kinds and filters,
and the provider/model identity and explicit prompt/schema versions bound in
preparation. Use the same `RetrievalResult` and optional `GroundedRequest` for
R83 lookup and for miss execution. Enforce exact block identity, hash, ordering
and coverage equivalence in the key or before serving a hit. Keep the distinct
durable revision inventory for purge and invalidation. Save the checked
`Answer` and inventory together after writer-side revalidation and cancellation
arbitration. Under R84 (recorded in `7da51dd` and carried into PR #32), persist
only the nullable usage counters from the response that produced the verified
result. R82 confines `insufficient_evidence` to the current query. The existing
`Answer` reaches the caller without a durable write or cache entry.

- [ ] Write failing migration tests: three tables, FKs, answer-to-claim/citation
  cascades, integrity checks and future-schema rejection.
- [ ] Write failing tests: the cache key changes with any evidence dependency
  hash and retry marks affected answers historical, including when the changed
  revision supplied uncited context.
  The answer and dependency inventory persist atomically. Exercise the
  verified-result handoff with batched evidence and provider repair using the
  reviewed A seam. Verify that lookup, transport and repair use the same
  prepared blocks and pinned configuration. Check that changes to the bound
  provider, model or version inputs miss. Verify accepted-attempt usage on
  direct success and repair, reported zero, missing fields, and replay of
  verified extraction nulls.
- [ ] Write failing R83 tests with the request inputs and configuration fixed.
  Let current R50 retrieval select a block from a different active meeting with
  the same revision content hash and distinct meeting, revision and segment IDs.
  Keep the original revision active and outside the admitted sequence. Expect
  a miss and verify that the previously cached citations are not returned.
  Test the same block tuples in a different order with coverage held fixed, and
  the same ordered tuples with changed coverage. Both miss. As a positive control,
  repeat with the same ordered tuples and coverage and verify that the stored
  answer is marked cached without provider transport.
- [ ] Write a deterministic cancellation test with an otherwise eligible hit.
  Hold its R50 lookup at the guard, accept cancellation while it waits, then
  release the guard. Assert the cancelled outcome with no successful result,
  write or provider transport.
- [ ] Write failing R82 tests for a local no-hit, an invalid guard that
  yields abstention and a valid empty provider result. Each returns the
  existing `insufficient_evidence` answer for that query and leaves no
  durable answer, question, dependencies, history or cache entry. Repeat the
  request and verify fresh evaluation.
- [ ] Write failing deletion tests: delete a cited meeting, restart, search a canary
  phrase in `answers`, `claims`, FTS, managed backups and caches, expect zero hits;
  delete during an in-flight request discards the result. Cover rollback and pending
  replay, whole-answer removal across meetings, suppression before cache exposure,
  and a source change between validation and save. Delete a context-only meeting
  and verify whole-answer purge and canary removal after restart and replay.
  Use a meeting selected only in scope as the control for dependency-based purge.
- [ ] Write a deterministic cancellation test with the answer already verified and
  the save guard still pending. Cancellation accepted before the durable commit
  leaves no saved answer, cache entry or completed result and clears the in-flight
  result. Cover the committed outcome when commit wins first.
- [ ] Write failing redaction tests: canary key and canary prompt phrase absent from
  database, logs and artifacts after a mock-transport provider run, including provider
  error paths.
- [ ] Implement store, migration, SQL purger, cache key, historical marking and
  in-flight discard. Sanitize provider exception messages before logging.
- [ ] Run focused tests and the full suite; self-review; commit as "intelligence:
  persist answers with honest invalidation".

### Task 5: "Preguntar" view, extraction view and CLI

**Files:** `src/ui/intelligence.py`, `src/ui/main_window.py`, `src/ui/contract.py`,
`src/ui/bridge.py`, `src/ui/preferences.py` (mode preference, notice shown flag),
`src/cli.py`; tests in `tests/test_ui_intelligence.py`, `tests/test_cli.py`.

**Interfaces:** `IntelligenceView` with scope control, question field, mode selector,
progress, cancellation, answer cards and evidence panel; `ExtractionView` from the
meeting detail; planned `ApplicationUiAdapter` operations `ask`, `extract` and
`cancel_request`; route navigation from a passive `Citation` to M3's
`LibraryView.open_target`, preserving user-initiated playback. CLI commands `ask`
and `extract` with `--meeting`, `--all`, `--mode`, `--json` and exit codes
0/2/3/4/5.

**Existing seams:** `ApplicationUiAdapter._memory_backend/_query_backend` preserve
the controller's memory and catalog root. `HereDesktop` in `src/ui/app.py` shares
`BackgroundJobs` with `MainWindow` and connects `memory.before_delete` through
`_DeleteAcknowledgement` in `bridge.py` to `LibraryView._pause_for_delete`.
Preserve the bounded worker ACK and Qt-thread invalidation, and route passive
citations through `LibraryView.open_target`. Lease `app.py` and `library.py` if
wiring changes. In `src/cli.py`, reuse `emit`, `_meetings_failure`,
`_resolve_meeting` and `_meeting_search` as applicable. Preserve the typed
errors and use the SPEC's single JSON projection before calling the emitter.
`CitationTarget` remains available in-process for navigation.

- [ ] Write failing Qt tests: scope never defaults to whole library; provider notice
  once per session; cancellation ends cancelled; synthesis label visible; citation
  button opens detail with exact seek when a timestamp exists and "Sin marca de
  tiempo" otherwise; stale result after view close is dropped; provider error offers
  local mode; historical badge and explicit regenerate.
- [ ] Implement the views on `BackgroundJobs` with request identities and the
  deletion ACK/invalidation path. Wire navigation to the M3 citation opener.
- [ ] Write failing CLI tests: missing scope exits 2; `--mode provider` without key
  exits 5 with a hint on both a cache miss and an otherwise eligible hit. Check
  that argument and scope validation precede the credential check. For each
  command, exercise a valid scope with an empty corpus or no admissible evidence
  and verify exit 5 before any abstention. Verify the missing-key paths expose
  no result and issue no provider request.
  Assert identical result keys across both commands, with `Answer.status`
  and the boolean `cached` marker. Include a claim with original quote and
  offsets, a bare extraction citation, nullable owner and due fields, absent
  timestamps and measured zero. Assert that backend fields are absent.
- [ ] Implement the CLI commands as thin adapters over `IntelligenceService`.
- [ ] Run focused Qt and CLI tests plus the full offscreen suite; self-review;
  independent agent review; commit as "intelligence: ask and extract views and CLI".

## Closing the group

- Update `README.md` (new commands, modes, what provider mode sends),
  `ARCHITECTURE.md` (answer persistence and invalidation), `docs/MILESTONE_4_PLAN.md`
  (criteria 10–18 status), `ACCEPTANCE.md` (M4 rows with the runs that close them)
  and `WHATS_NEW.md` with a short note on asking the memory with citations.
- Bump version to 0.5.0 (ruling 9) when all M4 criteria are verified.
- Open one PR with the two task commits, self-review and independent agent review in
  the description. Root verifies Windows CI on the exact head and merges under
  CLAUDE §7. Ruling 64 omits Copilot for the pending PRs. Reconcile the existing M5
  plan and contracts against merged M4 (ruling 14), including the future M5 B claims
  and answers handoff.
