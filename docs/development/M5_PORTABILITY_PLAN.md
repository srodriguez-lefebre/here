# M5 portability implementation plan

> **For agentic workers:** read `CLAUDE.md` first. Task-by-task, red/green tests, self
> review, then independent agent review. Root owns dispatch, file leases, integration
> and merges under rulings 20/35/64. Steps use checkbox syntax. **Status as of
> 2026-12-01:** PR #34 (`ad110cc`) supplied M4 B. PR #35 (`b5e95da`)
> fulfilled the initial R14 documentation requirement before root dispatched
> the claims work. Root integrated claims export, positive claims import and
> R89 history presentation through `c40967e` on the historical
> `codex/m5-b-post-m3-integration` branch. See the
> focused evidence below. PR #36 merged M5 A. PR #38 merged M5 B in
> `b4f07a5` after both Windows gates passed on the reviewed head.

**Goal:** Export selected meetings to a validated `.here.zip` and import such packages
into any library root without losing identity, timing, citations or audio integrity,
and without ever writing outside staging or executing package content.
**Architecture:** A Qt-free `PortabilityService` in `src/memory/portability.py` that
snapshots through the M2 repository, streams files, validates in staging and publishes
through M2's recoverable operations; Qt and Typer adapters only call it.
**Tech Stack:** Python 3.13, `zipfile`, `hashlib`, Pydantic, pytest, pytest-qt; no new
runtime dependency.
**Spec:** `docs/development/M5_PORTABILITY_SPEC.md`.
**Plan (Spanish):** `docs/MILESTONE_5_PLAN.md`.

## Preparation checkpoint and execution split

Foundation: M2 A merge `53712c5beedafc2d40e2abf10c13362a1c3c9f78`,
contract-document merge `73d3cb384bd422de6899d8c7b761f3f3159ea3f1`.
M2 B merged in PR #25 at `b4b3d1beb9b05e33ae03ab8381e805aa6a23ffc8` from
head `55d68e2c333ccea5d1b3cd6672f66ece8908f536`. Windows CI 43461764790 and
package 43461764783 passed for that head. The dispatch brief supplies the B5
handoff. The core now includes the M3 library, CLI and citation contracts
from M3 B merge `7239ba64`. M4 B supplies the accepted claims source listed
below. M5 A supplies final settings-root composition. CLAUDE §11 and ruling 35
allow the independent core.

Before root dispatches a source front, its brief must record the actual M2 B merge
SHA, accepted SPEC/PLAN and document-PR head, B5 signatures/ownership and evidence,
base branch/worktree, exclusive/shared files, pending adapters and verifiable DoD.
Inspect the actual handoff before selecting implementation seams; if it contradicts
this draft, revise/review the plan before coding. Recheck the snapshot and final
rename lock order, per-meeting and native leases, exact suppression and source
matching, operation/rebuild/delete inventory, and audio roles against the accepted
head. Record the verified B5 SHA and contracts in the document PR. The concrete
Windows proof binding for the transient destination sibling remains an M5 B
implementation check. The static comparison uses reviewed M2 B source `ec57204`.

| Portion | Allowed dependency boundary | Evidence still required |
|---|---|---|
| Archive/meeting core | After M2 B MERGE, accepted contract PR and root handoff/GO | Hostile ZIP checks, snapshot/version refusal, identity/hash round-trip and M2 crash reconciliation |
| Claims and answers | Accepted M4 B source, merged M5 B docs contract under R14, and root dispatch | R42/R50 visibility, complete R85 closure, R89 question text, verified citations and durable import |
| Search and seek after import | Actual M3 search and library/citation resolver handoff | Imported revisions searchable and exact linked audio seekable |
| Qt/CLI and Markdown detail adapters | Actual M3 library, worker and meetings-command ownership | Existing UI/CLI progress, cancel, reports and exit-code tests |
| Settings/root integration | M5 A actual root/settings handoff where used | Same configured MemoryService/root and safe root-change integration |

The task checkboxes below retain their complete original obligations. Core-only
work may cover the independent portions of a mixed checkbox, but must leave that
checkbox open until its dependent assertions/adapters are verified. Neither core
completion nor a partial PR completes group B, starts final release certification,
or changes the full-suite, privacy, p95/heartbeat or milestone acceptance gates.

## Global constraints

- The SQLite file, WAL, backups, `.env`, credentials, logs and settings never enter a
  package; a canary test enforces it.
- Package entry names are validated before any extraction; extraction streams into
  `<data_dir>/.staging/` only; nothing from a package is executed or followed.
- Publication reuses M2's `pending_operations` and ingestion identity rules; no
  second write path into the catalog.
- `src/memory/` never imports Qt or Typer.
- Tests use synthetic libraries in temporary roots and generated hostile ZIPs; never
  the user's library or private recordings.
- Touched files leave ruff clean and formatted; no new mypy errors in them.

## Inherited implementation boundaries

- Use R50 read internals under the catalog lock for the detached export view.
  `_operation_locked` belongs to writer setup and may migrate. Preserve B's
  explicit native roots and native-before-catalog owner order where applicable.
  R62's native session marker, reservation and receipt path remains a separate
  operation from portable group publication.
- Match R42 UUID and exact origin/fingerprint before adding a new source row.
  Bind the local group and `import-*` roles in both startup and deletion recovery,
  including catalog loss, and extend the managed purge inventory. Clean up only
  proven export temporaries before deletion completion. Keep the R51 derived-row
  hook limited to SQL. Wire claims after the R14 documentation merge and
  root's dispatch.

- Serialize the real schema-2 revision IDs/numbers, active revision, segment timing
  and exact revision/audio links. Preserve null dates/timing, participant IDs,
  roles and nullable speaker assignments from R46/R48. Do not replace links with
  newest-audio selection or infer a date from a directory or file timestamp.
- Reuse M2 receipt-3/marker-3 durability and managed operation ownership through its
  accepted service; do not ingest a portable archive as an old session or invent
  receipt replay, a second catalog writer or an FTS/rebuild implementation.
  No package-provided path, pending marker or suppression record grants authority.
- R42 applies to exposure, aliases, reimport and recovery. R50's approved
  `memory.service.catalog_read_view(library)` owns the existing lock and read
  transaction on a caller-owned fresh connection; caller closes it. Consume its
  immutable `SuppressionSnapshot` IDs/fingerprint, including exact resolved aliases.
  Do not duplicate its parser, filter suppression after LIMIT or nest BEGIN/locks.
- The proposed private export context in `MemoryService` reuses R50's locked
  snapshot internals for both reads, retaining per-meeting leases from snapshot
  through streaming and close. Compare the detached rows as well as meeting
  versions and suppression at publish. End the final read transaction before the
  rename, still holding the catalog lock. Streaming and file hashing stay outside
  the read transaction and lock.
- A destination temporary has a distinct operation scope. Create the exact sibling
  exclusively and durably bind its operation, selected meetings, file and parent
  identity before writing package bytes. Use the proven transient file for publish
  or cleanup. Startup and deletion retry under the existing ownership guards and
  retain unverified material with cleanup pending. Preserve M2's managed-root purge.
- The proposed private import adapter takes a complete validated batch and runs
  destination collision and suppression checks before publishing any meeting.
  Compare the full portable projection, including the no-audio comparison, and
  retain the exact historical IDs and relationships. Extend existing publication
  and reconciliation to recognize the local import stage and commit each new
  meeting's complete history through one entity transaction. A locally registered
  role inventory and OS lease protect extraction. Uncertain staging stays intact
  with a warning. Bind each imported receipt to its exact locally registered group
  before first visibility. Reconcile or rebuild the whole verified group only
  after complete local proof, preserving ordinary receipt and retry behavior.
- M3 owns R45 search corpus generation and `corpus_changed` behavior after imports;
  normal listing keeps its keyset insertion behavior. No new search/index writer,
  persistent cache, dependency, migration or performance-threshold relaxation.
- R51's private derived-row purgers run trusted SQL on the same connection at the
  start of the final delete transaction, before core/FTS cleanup. An error rolls
  back the transaction and keeps deletion pending. M4 B owns claims and answer
  storage and verification. M5 B uses the same R51 SQL within one configured
  catalog. Under R88, M5 A owns coordination of the active root and retained
  origin with proven ownership. M5 B's portable flow grants no cross-root
  purge or replay authority. M3 owns citation resolution, UI and CLI seams.
  All shared-file edits require root's lease.

## Claims and answers handoff

This delta extends the coordination map at
`c643b1e:docs/development/M5_B_POST_M3_PREP.md`. The preparatory baseline
`750e7bb` wrote empty `answer_ids` and `omitted` and rejected answer imports.
PR #34 merged at `ad110ccf8424bce9fceca25b518ab3388c738999` with the same tree
as its reviewed head. The [SPEC](M5_PORTABILITY_SPEC.md#answers-and-claims-handoff)
pins the accepted source and Windows runs. PR #35 merged the M5 B
documentation contract under R14 at `b5e95dadd8bd97404e222bfe8eb8bf67035f9fe0`.
Root then dispatched claims RED and implementation under exclusive file leases.
Disjoint work may proceed alongside M5 A under CLAUDE §11. Final validation of
root composition requires the M5 A handoff.

- **Export projection.** M4 B confirms store semantics. M5 B maps durable
  rows to the existing format-1 manifest and answer path in the already-open
  R50 view. Preserve persisted IDs, ordinals and the R85 inventory, rechecking
  the projection before publication. Start from visible records with a
  selected source. Exclude unavailable dependencies without exposing IDs.
  Reserve ID-only omission for visible answers whose valid dependencies
  extend beyond the selection. Audio omission alone leaves text evidence
  eligible. Keep request-scope IDs within verified sources and exclude cache
  keys, R84 usage and cost, provider prompts, payloads and configuration.
- **Question text.** R89 carries the exact recorded original question only
  with an eligible answer after R42/R50 and full R85 closure. Keep it for
  display. A new query requires an explicit request through M4 B. Omit question
  text with omitted answers and preserve absence for results with no question.
- **Verification and collisions.** M3 owns exact citation identity, Unicode
  offsets and timing under R42/R50. M4 B and M5 B agree on verification of
  historical citations. Check staged evidence, then revalidate inventory and
  citations against durable local records in the writer transaction,
  including unchanged meetings. Identical portable answer content means
  unchanged. A conflicting ID preserves local content. Resolve claim-ID
  collisions within the accepted persistence contract. Imported answers are
  consultable with citations and ineligible for R83 cache reuse. Agree on
  their local representation and history state, using the existing schema
  if it can represent that distinction.
- **Publication and recovery.** M4 B owns the three tables, commit guard and
  R51 purge. M5 B owns placement in the existing import flow. The
  commit boundary follows durable publication of all dependencies (inserted or
  unchanged). Under R92, total catalog loss reconstructs meetings from managed
  receipts. Eligible answers are restored only by explicit reimport of the ZIP,
  subject to current dependency and suppression checks. Local recovery uses
  the existing database for answer data, with no separate durable copy.
- **Root composition.** M5 A owns the configured root, quiescence and verified
  migration. Compose `MemoryService`, `AnswerStore` and `PortabilityService`
  on that root. R86 keeps preferences in `%LOCALAPPDATA%\here\settings.json`.
  R87 preserves the prior dotenv source with explicit `HERE_ENV_FILE`
  precedence. Both settings and credentials stay outside the ZIP.

Root coordinates shared-file leases and future evidence. Verify R68 before
loading full JSON on import and before publishing export. Count answer JSON
and the manifest against the 32 MiB budget and retain the 8 MiB manifest,
10,000 entries, 20 GiB and 100:1 limits.

### Local Windows checkpoint — 2026-11-30

The RED and GREEN runs, reviews and receipts below belong to the M5 B
workstream `codex/m5-b-post-m3-integration` at checkpoint `e8d4ed5`.
Experimental RED attempts ran in their original worktrees at the exact commits
listed below. These historical results provide evidence for those B checkpoints.
Verification on `main` and the final A+B gates require their own runs.

Level 2 evidence covers only the synthetic Windows focuses on the exact commits
listed here. Export RED `4aaf3b2` recorded two expected failures for empty
`answer_ids` and `omitted`. Import RED `b3715d9` recorded two expected
failures because answer import was unavailable. Neither RED had harness errors.
Receipts are `m5-b-claims-export-t1-red-4aaf3b2.xml` and
`m5-b-claims-import-t2-red-b3715d9.xml`.

| Head | Focus and result | JUnit receipt |
|---|---|---|
| `9665a79` | Export 2/2 and 10/10 CLI, Qt, Markdown and playback controls. `m5_claims_export_t1_review_sol` gave a static GO on the exact head. | `m5-b-claims-export-t1-green-9665a79.xml`, `m5-b-claims-export-integration-9665a79.xml` |
| `6d9e238` | Positive import and idempotent reimport 2/2, plus a CLI control for a package without answers 1/1. `m5_claims_import_t2_review_sol` gave GO to measure the two positive cases. T2 acceptance remains open. | `m5-b-claims-import-t2-green-6d9e238.xml`, `m5-b-claims-import-compat-6d9e238.xml` |
| `dbd7943` | Qt history RED had one expected failure because the selector and body omitted the original question. | `m5-b-portable-history-red-dbd7943.xml` |
| `ded4aa2` | `m5_portable_history_r89_review_sol` gave a static GO. Three native controls passed. The test clicked the imported citation without first scrolling it into view, and the callback did not fire. | `m5-b-portable-history-green-ded4aa2.xml` |
| `c40967e` | 4/4 passed in 7.621 s with identical product code. The callback fired after the test scrolled the citation into view and clicked it. The focus covers the original question in the selector and body as plain text, citation activation and native history controls. | `m5-b-portable-history-scroll-c40967e.xml` |
| `bc62b96` | Partial report RED recorded two expected failures after meeting commits in 5.784 s, with zero harness errors. | `m5-b-claims-partial-report-red-bc62b96.xml` |
| `6669688` | 2/2 in 5.823 s. A storage failure or cancellation during answer publication rolls back the answer transaction and preserves committed meetings and their outcomes. The core `ImportReport.answer_publication` distinguishes `failed` from `cancelled`. Reviewed by `m5_claims_partial_report_t2_review_sol`. | `m5-b-claims-partial-report-green-6669688.xml` |
| `9a14311` | 2/2 in 6.216 s. Test-only controls of behavior already present in `6669688`, reviewed by `m5_portable_answer_lifecycle_review_sol`. Under R83, a fresh equivalent query creates a local answer and later cache lookups reuse that local answer. The imported answer remains consultable. Under R51 and R85, deletion of an uncited dependency leaves `answers`, `claims` and `claim_citations` empty in the test catalog. The inventory is stored in `answers.source_inventory_json`. Passive citations to surviving meetings still resolve. | `m5-b-portable-answer-lifecycle-9a14311.xml` |
| `7088af6591aaf2fdd021f7f5e9ae01f969c129df` | R92 2/2 in 8.986 s with zero failures, errors or skips. Synthetic catalog loss via the test rebuild helper restores meetings from receipts. Explicit ZIP reimport restores an eligible answer outside the cache. Rebuilt suppression keeps a deleted uncited dependency and its answer out. Independently reviewed by `m5_portable_answer_recovery_review_sol`. | `m5-b-portable-answer-recovery-r92-7088af6.xml` |
| `fa12620e7f17122be13e961880c1becdc973b428` | 1/1 in 10.163 s with zero failures, errors, skips or residual processes. The test terminated and reaped its own importer child after durable meeting publication while the answer transaction was still open. Reopening the same catalog preserves meetings and textual citation evidence, and reconciliation clears the import staging. No partial answer, claim or citation rows survive. Explicit ZIP reimport restores one consultable answer outside the cache, and repeating it adds no duplicates. Tested tree `3905afd09f41b7e63e183a5654dbe6c776187f5a`, with static review by `m5_portable_answers_crash_review_sol`. | `m5-b-portable-answers-crash-fa12620.xml` |

R89 carries the recorded question with eligible answers after full R85 closure,
including uncited sources. Qt displays it for consultation with verified citations.
A fresh query still requires explicit user action.

At `e8d4ed5` the partial report was available in the import service. On top of
that checkpoint, `cf1e599` exposed partial answer publication in CLI and Qt
while preserving the committed meeting report. The independently reviewed focus
`m5-b-partial-answer-adapters-green-cf1e599` passed 28/28 in Windows, level 2
for that pre-integration candidate. The integrated focus verified root
admission. The final Windows suite passed the partial-report adapter checks.
The R92 focus used synthetic total catalog loss. The real-process focus verified
the interruption before the answer commit with the same catalog.
The final Windows suite passed the crash and rebuild cases at the receipt
and group-proof boundaries.

### Entrega de M5 A a M5 B

El [contrato de traslado y raíz activa](M5_PORTABILITY_SPEC.md#configured-root-and-relocation-handoff)
queda anclado al merge `a417059dcd5075536da431df76a8d9f3d6b03e9a` del PR #36,
head revisado `4565d628779f0d7ac879de2314087e0931ffb2a5` y árbol idéntico
`a976ab8b006ecbff29e783e86a76f74ea4b1b458`. La suite de Windows de nivel 1
pasó 2.140 casos y omitió 106 en el mismo head. Paquete de nivel 2 con
artefacto 15498586210. Copilot se omitió por ruling 64.
[CI 46666741965](https://github.com/srodriguez-lefebre/here/actions/runs/46666741965)
· [Paquete 46666742024](https://github.com/srodriguez-lefebre/here/actions/runs/46666742024/artifacts/15498586210).
La máquina limpia de C queda pendiente.

El PR documental #37 se mergeó en `9f0cfd898000a278b6ceb90cbee49d70a1032362`
según R14 antes de integrar la preparación de B en `cf1e599`. El orquestador
conserva el control de los archivos compartidos de admisión, migración,
catálogo y adaptadores. El brief de implementación identifica la base
mergeada y un escritor por archivo. Los trabajos portables mantienen
`RootAdmission.active_work(root)` hasta cerrar
los archivos y terminar la limpieza de temporales. `MigrateDataRoot` usa `RootAdmission.relocation`
y una única vista de catálogo. La recuperación de exportaciones pasa por
`_recover_exports_locked` bajo el lock de esa vista y revisa los registros
restantes. R92 sigue vigente en `DELIVERY.md` y conserva la reimportación
explícita tras perder el catálogo.

In the composed root, verify admission for ZIP export, import and Markdown
export from the injected Qt memory owner and the CLI's pinned configuration.
Pause a worker through cancellation, handle closure and cleanup. Attempt
relocation before and after release, and verify that a stale desktop cannot
start work against its previous root. For pending `.exports` registrations,
confirm B recovers proven temporaries before copying under A's single catalog
lock. Exercise both a target collision and an unresolved source registration.
They block the move before copy or activation and preserve the current root,
settings, published ZIP and unresolved material. Fixture `962369e` is
separate and supplies synthetic inputs after handoff. Use `7881dc0` for a
pre-existing occupied destination, and `db9a8d0` for deterministic job cleanup.

For the transfer check, reuse `make_cross_group_sessions` from
`tests/fixtures/m5_portability_cross_group.py` and its original-to-retry sequence.
Reuse only the M5 A transfer fixture's temporary roots and settings anchor setup.
Start the transfer source root with an empty catalog. Export normally with
`include_audio=False`, import into that source root, then move to the second root.
Compare meeting and revision IDs, exact audio links, size and digest metadata,
the `missing` state and textual timing. Verify the WAV remains absent. Use the
same fixture with audio included to check local citation authority after the move.
Verify that playback uses the group's canonical relative WAV under the active
root, proves exact meeting, revision, asset and ordinal membership using A's
verified relocation authority, and leaves the retained origin unopened.
Include a later native revision that reuses a portable asset. Confirm that
receipt rebuild preserves both revision roles under R92 and that explicit
reimport verifies the answer's full dependency inventory and citations.
Portable evidence still cannot authorize R95/R97 deletion of a native
original. Verify that independently proven native custody can authorize
its own cleanup, and use imported originals and an external ZIP as
preservation controls.
The `064f528` focus verifies transfer, mixed revision rebuild and citation
resolution. The `1e423de` focus separately verifies explicit answer reimport
after that move and rebuild.

Milestone [criterion 5](../MILESTONE_5_PLAN.md#criterios-verificables-de-terminado)
requires one integrated canary through the real A+B composition. Run
synthetic recording, search, an explicit question, export and deletion with
canary phrases in the transcript, titles, participant names and question. Verify every
retained log contains none of those phrases and rotation retains at most
three files with the 10 MiB per-file limit. Criterion 13 separately checks
the R88/R91 deletion and retained-root canary. The canaries prepared in
`c7c5c22` and `accab21` both passed in the integrated focus below.
The volume focus `bb8f5dd` passed the same-volume case in Windows
and skipped the different-volume case on a host with one writable temporary
volume. The final hosted run passed both volume cases.

### Evidencia local de integración A+B

El foco Windows `m5-b-ab-green-064f528` sobre
`064f528312d4f605843dc81e476a4501b511fa31` registró 27 pases, una omisión y
cero fallos o errores en 77,454 s de JUnit. La omisión corresponde al
segundo volumen, por falta de un destino temporal elegible. Pasaron la
admisión hasta el cierre en Qt y CLI, el rechazo del escritorio obsoleto,
la recuperación de registros de exportación durante el traslado y las citas
de audio incluido, omitido y reutilizado después del traslado. También
pasaron los canarios de privacidad y credencial (criterios 3 y 5) y de
borrado seleccionado A→B→C con reimportación suprimida (criterio 13).
Es evidencia local de nivel 2 para esos casos. El XML y el recibo están en
`m5-b-ab-green-064f528/pytest.xml` y `m5-b-ab-green-064f528/receipt.json`.

En `ba9959ff4e8fb51ef8e36076e15e8abf568fad88` pasaron Ruff y formato.
Los ajustes de tipos y formato resolvieron seis diagnósticos nuevos de
mypy sin cambiar la lógica. La comparación `m5-b-mypy-ba9959f` contra
`b5e95da` registra 82 errores preexistentes y 33 notas frente a 84 errores
y 33 notas en la base, con cero diagnósticos nuevos.

Sobre el mismo `ba9959f`, el foco local `m5-b-native-timing-ba9959f` pasó
2/2 en 41,068 s de JUnit, nivel 2. La búsqueda pública en caliente dio
389,525345 ms p95 en un corpus de 1.000 reuniones y 100.000 segmentos,
con cinco precalentamientos y 40 consultas medidas. La demora máxima del
heartbeat Qt fue 15,6115 ms. Se conservan los límites de p95 menor de 500 ms
y heartbeat menor de 50 ms. El archivo `native/search_v2.c` coincide con
el del PR #30 y se usó la DLL verificada de ese paquete. El recibo
`m5-b-native-timing-ba9959f-exit.json` identifica la fuente y la DLL. El
JUnit `m5-b-native-timing-ba9959f.xml` tiene SHA-256
`4b5b8735e6a7fb24416a6a7a02f661750c5451fb22827a0a9d9e7da79bcc43bf`.

Los dos focos de traslado midieron las combinaciones restantes sobre la misma fuente de producto.

| Foco Windows | Resultado y alcance |
| --- | --- |
| `m5-b-live-export-sibling-f067396` sobre `f067396` | 4/4 en 6,28 s de pytest. Bajo el lock único de catálogo, el traslado retira un temporal registrado que todavía existe y su registro antes de copiar. Se conservan el ZIP publicado y el archivo vecino en sus casos de control. También pasaron el bloqueo por una operación de origen pendiente y la colisión en destino. |
| `m5-b-mixed-reimport-1e423de` sobre `1e423de` | 4/4 en 20,84 s de pytest. Tras mover y reconstruir el historial mixto, el ZIP se reimporta explícitamente. Se restauran la pregunta original, la respuesta, su cita nativa y el inventario de fuentes, incluida la dependencia sin cita. La respuesta queda consultable y no se reutiliza como caché local. |

Cada foco conserva su `pytest.xml` y `receipt.json` en el directorio con
su nombre. Ambos casos están integrados en `c4f40d5`.

### Product verification checkpoint

PR #38 integrates the contract approved in PR #37. The initial independent
group review gave GO on `45056a4278eeeba180ea72ef332b6e334d70dbfb`, tree
`37963bdee3d29f5652ed48fe10a61481af71e0aa`, against `9f0cfd8`.
The following local level 2 runs retain their own sources and scope.

| Windows focus | Evidence |
| --- | --- |
| `m5-b-regressions-c4f40d5` | 75 passes in 109.02 s of pytest. The run includes export recovery, import and rebuild, JSON limits, relocation, CLI and Qt adapters, and mixed R92 reimport. |
| `m5-b-native-receipt-red-31718e5` and `m5-b-final-green-13db9a8` | The RED had one causal failure and three passes. The later long-prefix run passed 27 cases, including all admission and citation cases with the receipt fix. It skipped the second volume and had one deletion canary setup failure before deletion. |
| `m5-b-delete-canary-e93e173` | The original canary passed alone in 9.71 s of pytest with the same long external prefix and a shorter case directory. Assertions and product source were unchanged. The two moves, deletion, absence after reopening and suppressed reimport all ran. |
| `m5-b-native-timing-13db9a8` | Both benchmarks passed in 40.57 s of pytest. Public search measured 401.304610 ms p95 over five warmups and 40 measured searches on 1,000 meetings and 100,000 segments. Max Qt heartbeat gap was 8.4857 ms. The limits remain p95 < 500 ms and heartbeat < 50 ms. |
| `m5-b-wheel-dbd04df-01` | Two non-editable wheel entrypoint smokes passed in 7.82 s of pytest. The runtime source and tests match the reviewed PR head. |

The [delivery record](DELIVERY.md#2026-12-01--m5-b-independent-review-and-pre-pr-regression-checkpoint)
names the pre-PR XMLs and hashes. The first hosted suite on `45056a4`
was canceled after four accessibility failures and a Qt startup stall.
Both volume cases and the package passed on that head.
[Windows CI 46688432348](https://github.com/srodriguez-lefebre/here/actions/runs/46688432348) ·
[Windows package 46688432248](https://github.com/srodriguez-lefebre/here/actions/runs/46688432248)

On `ce9f3c2` the hosted suite completed with 2,339 passes, 106 skips and one
portable history citation activation failure. Both volume cases and the
startup controls passed, and the package passed separately. The local RED
`m5-b-ci-history-scale-probe-ce9f3c2` reproduced the missing citation
callback in the ordered Qt focus at scale 1.25. The keyboard activation
test at `05ed02b` passed all five ordered cases at scale 1.25 and at the
default scale. The historical RED receipt retains the failed mouse
activation.
[Windows CI 46693767630](https://github.com/srodriguez-lefebre/here/actions/runs/46693767630) ·
[Windows package 46693767577](https://github.com/srodriguez-lefebre/here/actions/runs/46693767577)

### Final Windows evidence and merge

PR #38 merged into `main` as `b4f07a531ba01068c4e7bececd5f87b4d18060a4`
on 2026-12-01 at 14:14:44 Montevideo time (17:14:44 UTC). The second
parent `05ed02bb9679c48f8c20bbb94fbaa2c21aebfc2f` received independent GO
from `m5_b_group_independent_sol`. The merge and reviewed head share tree
`da6d3fbda9e3e49776654bf01f3e1146de73ae42`. Copilot was omitted under R64.
[PR #38](https://github.com/srodriguez-lefebre/here/pull/38)

- **Level 1 and 2.** The full Windows offscreen suite on the reviewed head
  passed 2,340 cases and skipped 106 in 1,052.83 s. Same-volume and
  different-volume publication passed on the hosted Windows filesystem.
  The local second-volume omission remains attributed to the local host.
  The Library and Detail accessibility checks, startup visibility and
  portable history citation activation also passed.
  [Windows CI 46697090181, job 142819974905](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- **Level 2.** The exact Windows 0.5.0 package passed the stable-AppId
  lifecycle, native search, Qt Multimedia and frozen startup checks.
  The uploaded archive for artifact `15514663107` has SHA-256
  `ddc05eb163afc3d78e78ec5fa048798b3c73146c330795e993319294e390d17a`.
  [Windows package 46697090102, job 142819974447](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/job/142819974447) ·
  [Artifact 15514663107](https://github.com/srodriguez-lefebre/here/actions/runs/46697090102/artifacts/15514663107)
- **Level 2.** `m5-b-native-timing-05ed02b` passed both checks in 38.585 s
  of JUnit on the reviewed source with the verified DLL from the same
  package. Warm public search measured 365.214430 ms p95 on 1,000 meetings
  and 100,000 segments over five warmups and 40 measured queries. The
  maximum Qt heartbeat gap was 8.8512 ms. The budgets remain p95 < 500 ms
  and heartbeat < 50 ms. The JUnit SHA-256 is
  `adab3bcc72d386b0030ba03a28db80c0c650625f84aa43f52e1111e5b23bba2b`.

The CI log, package verification, merge receipt and benchmark XML and exit
receipt are in `m5-b-windows-foci-20261130/`.

The completed development tasks below have test and source evidence.
Historical RED commits are cited where available and the recorded RED
outcomes retain their original selectors. Level 1 group completion
requires the full suite. Named automatic runs are level 2 for their
measured scope. Level 3 clean installation and upgrade remain with M5 C.
The two-hour test remains **omitida por ruling 5**.

## Review focus

- Entry-name normalization: NFC, case folding, trailing dots and spaces, ADS colon,
  reserved device names, backslashes.
- Zip bomb and entry-count limits enforced before extraction, from the central
  directory only.
- Snapshot consistency: a meeting edited between snapshot and publish.
- Relationship-only change and suppression alias change between snapshot and
  publish, no interval between final validation and rename outside the catalog lock,
  and no database read transaction during audio streaming.
- Owned destination sibling: real process kill before rename, startup and deletion
  cleanup, replacement of the file or parent, and valid publication including a
  kill before retiring the temporary registration. Verify destinations on the same
  and a different volume from the library when supported by the Windows setup.
- Partial publication after a kill: one meeting committed, others absent, staging gone
  after reconciliation.
- Catalog loss and rebuild before receipts, between member receipts, after the last
  receipt and before group proof, and after group proof. Verify zero restored
  meetings from a partial group, full history from the completed group, and
  continued rebuild of ordinary M2 receipts and resistance to retry spoofing.
- Preflight conflicts across the whole batch, no-audio reimport equivalence,
  complete histories on recovery and deletion, and retained unknown stage content.
- Answer visibility and cited or uncited dependencies. Confirm ID-only omission
  for valid dependencies outside the selection and complete exclusion for
  unavailable dependencies. Verify question text, staged and durable citation
  checks, idempotence, conflict preservation and local cache exclusion.

### Task 1: Export

**Files:** `src/memory/portability.py` (new), `src/memory/models.py`,
`src/memory/repository.py`, `src/memory/service.py`, `src/output/markdown.py`,
`src/ui/library.py`, `src/ui/workers.py` (or the M3 worker module), `src/cli.py`; tests in
`tests/test_portability_export.py`, `tests/test_ui_library_export.py`,
`tests/test_cli_meetings_export.py`.

**Interfaces:** `PortabilityService.export(ids: tuple[str, ...], destination: Path,
include_audio: bool, progress, cancellation) -> ExportResult`; `Manifest` Pydantic
model with `format_version = 1`; `ExportResult` with path, included and omitted
answers, sizes; `Conflict` and `InsufficientSpace` typed errors.

The facade receives the composed `MemoryService`. Repository queries materialize
detached export rows in one caller-owned read transaction. The service owns
`_portable_export_view(ids: tuple[str, ...]) -> ContextManager[_PortableExportView]`.
Within that view, `_open_export_destination(destination: Path) ->
ContextManager[_OwnedExportTemporary]` owns registration and cleanup of the app's
temporary sibling. The view publishes with `publish(temporary: _OwnedExportTemporary,
*, cancelled: Callable[[], bool]) -> None`. The facade owns cancellation, progress
and the allowlisted serializer. It streams to the scoped output and consumes only
locally validated managed audio references.

- [x] Write failing tests: manifest hashes and sizes match; archive appears only after
  completion (temporary name during write); cancellation removes the temporary file;
  no database, WAL, backup, `.env`, log or settings canary inside the archive.
  Export test commit `2c427d5` and the `b04d30f` Windows focus cover these
  cases. The integrated privacy canary and same-volume publication passed in
  `064f528`. The local second-volume variant was skipped.
- [x] Write failing tests: free-space refusal with audio; `Conflict` when a meeting's
  `row_version` changes between snapshot and publish. For export candidates,
  assert ID-only omission for valid dependencies outside the selection and
  zero exposure for unavailable dependencies.
  Space and snapshot checks ran in `b04d30f`. The answer selection RED
  `4aaf3b2` and GREEN `9665a79` cover ID-only omission and full closure.
  The unavailable-dependency case passed in `064f528`.
- [x] Implement `Manifest`, snapshot read, streamed audio copy, temp + rename.
  The export recovery and JSON-budget files passed in `c4f40d5`. The
  baseline `ad820c7` observed closed SQLite during audio streaming and a
  catalog-locked rename. `f067396` verifies recovery of a registered temporary
  before relocation copy.
- [x] Write failing Qt and CLI tests: Export selected with audio checkbox on a worker
  with progress and cancel; `here meetings export` exit codes and `--no-audio`.
  The CLI and Qt test branches are recorded at `b66d15a` and `7d7c04d`.
  The adapter focus at `b04d30f` and the Qt admission RED/GREEN at
  `713f69a` and `8e31a18` cover selection and the worker lifecycle.
- [x] Implement the adapters and the single-meeting text/Markdown export from detail.
  The Markdown RED `974f39a`, GREEN `56166d8` and composed test at
  `c4f40d5` cover detail export. The exact-source `13db9a8` focus
  covers root admission through ZIP and Markdown cleanup.
- [x] Run focused tests and the full offscreen suite; self-review; commit as
  "portability: validated export of meetings".
  The local export focuses and final independent PR review are recorded above.
  The full offscreen suite passed on `05ed02b` before the merge.

### Task 2: Import

**Files:** `src/memory/portability.py`, `src/memory/artifacts.py`,
`src/memory/service.py`, `src/memory/models.py`, `src/memory/repository.py`,
`src/ui/library.py`, `src/cli.py`; tests in
`tests/test_portability_import.py`, `tests/test_portability_hostile.py`,
`tests/test_ui_library_import.py`, `tests/test_cli_meetings_import.py`.

**Interfaces:** `PortabilityService.inspect(source: Path) -> PackageSummary` (central
directory only); `PortabilityService.import_archive(source, progress, cancellation)
-> ImportReport` with per-meeting `inserted|unchanged|conflict|rejected`;
`InvalidPackage`, `UnsupportedSchema` typed errors; `validate_entry_name(name) ->
PurePosixPath` shared helper.

The facade validates names, sizes, hashes and detached entities. The service and
artifact validators use `_portable_import_stage(inventory: _PortableImportInventory)
-> ContextManager[_PortableImportStage]` to register the exact staged roles
before extraction and own their lease and cleanup. The facade calls
`_publish_portable_import(batch: _ValidatedPortableImport, *, cancelled:
Callable[[], bool]) -> tuple[_PortableMeetingOutcome, ...]` inside that scope with
the validated values and registered stage handle. The service reports per-meeting
results with existing typed errors, records local package provenance and uses
the repository inside the one entity transaction per meeting. The stage context
releases ownership on exit and reuses the existing reconciliation, receipt, state
and deletion validators. Tasks 1 and 2 share the service, repository, models
and facade and run their source edits in sequence under root's file leases.

- [x] Write failing hostile-corpus tests generating ZIPs with absolute paths, `..`,
  UNC, drive prefix, ADS, `CON`, NFC/case duplicates, symlink entry, future manifest,
  extreme ratio, 10,001 entries, unlisted file and hash mismatch; assert rejection
  before extraction or before publication, nothing outside `.staging/`, staging
  removed.
  The defensive corpus began at `a326ccf`, with a later parser I/O RED at
  `e27ec20`. The pre-A `b04d30f` XML records 42 inspection cases and the
  import rejection controls. The exact `05ed02b` suite passed the corpus.
  [Windows CI 46697090181](https://github.com/srodriguez-lefebre/here/actions/runs/46697090181/job/142819974905)
- [x] Implement `inspect` and `validate_entry_name`; enforce limits from the central
  directory.
  The parser and access-error focus passed 61/61 in `9dd0422`. The six
  R68 cases passed in `c4f40d5`, and standalone inspect remained independent
  of stale-root admission in `13db9a8`.
- [x] Write failing round-trip tests: export → import into a fresh root preserves ids,
  legacy ids, revisions, segments, participants, assignments, answers, audio hashes;
  search and seek work on the imported meeting; identical reimport is `unchanged`;
  modified revision is `conflict` with the library untouched. For answers,
  cover durable validation of new and unchanged dependencies, identical
  reimport, conflicting IDs, and consultation with citations outside the cache.
  `ad820c7` passed the with-audio and without-audio round trips. `b3715d9`
  and 6d9e238 cover answer import and identical reimport. 750e7bb verified
  ranked search and WAV seek after import. The
  `13db9a8` focus passed answer conflict, source revalidation and
  moved citation tests. The mixed R92 replay is in `1e423de`.
- [x] Implement streamed extraction with hash verification, relation validation in
  staging, and publication through M2 `pending_operations` one meeting per
  transaction, recording the package fingerprint in `ingest_sources`.
  `ad820c7` verified imported relations and provenance. Recovery, the
  long-path streaming cancellation and the import JSON boundaries passed
  in `c4f40d5`. The `6669688` focus verified partial answer outcomes.
- [x] Write failing kill tests at "after extraction" and "after first commit"; assert
  M2 reconciliation leaves the expected state and removes staging.
  The tests originated in `fada4fc`. The `c4f40d5` regression passed
  all 11 import recovery cases, including interruption after extraction,
  first commit, and the receipt and completion boundaries. `fa12620`
  separately covers interruption before the answer commit.
- [x] Write failing Qt and CLI tests: Import package with progress and cancel; report
  shown per meeting; `here meetings import --json`.
  The reporting REDs at `e5efe92`, `774ddf8` and `de5e131` cover partial
  publication and order. `c4f40d5` passed 16 CLI import and 12 Qt import
  cases, including meeting rows, JSON and partial answer publication.
- [x] Implement the adapters.
  Partial reports passed in `cf1e599` and `c4f40d5`. The composed
  `13db9a8` focus passed import cleanup, cancellation and stale-root
  rejection, and the CLI keeps its configured root through teardown.
- [x] Run focused tests and the full offscreen suite; self-review; independent agent
  review; commit as "portability: validated import through recoverable operations".
  Focused tests, final independent review and the full Windows offscreen
  suite on `05ed02b` are recorded above. The merge preserves the reviewed tree.

## Closing the group

- Update `README.md` (export and import commands and limits), `ARCHITECTURE.md`
  (portability service and staging flow), `docs/MILESTONE_5_PLAN.md` (criteria 10–12
  status), `ACCEPTANCE.md` (M5 portability rows with runs) and `WHATS_NEW.md`.
- Root coordinates the group PR with both tasks complete, self-review and independent
  agent review. Open the PR against `main` with evidence and the independent review
  in its description. R64 omits the Copilot step for pending PRs and preserves
  existing reviews and replies. After Windows CI passes on the final head, root
  uses the merge commit with `--admin --match-head-commit` and records it in
  `DELIVERY.md` under CLAUDE §7. Partial core evidence keeps dependent work and
  acceptance rows pending. Group C follows `M5_RELEASE_PLAN.md` only with its full
  real dependencies. Advancing this core alone does not certify group B or M5.
