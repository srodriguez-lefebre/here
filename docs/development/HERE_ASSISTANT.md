# Here assistant for Halo

## Halo V2 en Here Dev

En **Tiempo real**, `DualRealtimePipeline` entrega el audio primero al
transcriptor por intervalos. En paralelo, `LiveDictationFeed` (V3) usa
`gpt-live-transcribe` por separado para micrófono y sistema. Los parciales
pueden coexistir en pantalla. Solo las frases confirmadas pasan a Halo. Ambas vías
pueden generar cargos. Si falla la segunda, continúa la primera, que
produce la transcripción de archivo con la configuración de diarización.
La memoria final se basa en la revisión guardada.

Los dos permisos siguientes son booleanos por proyecto, independientes y
desactivados por defecto. Requieren asistencia e IA habilitadas.

- **Usar títulos de tareas y temas del proyecto en vivo** (`project_context`)
  permite sumar al evaluador hasta 15 títulos de tareas abiertas de 120
  caracteres y 15 temas de 60. Halo filtra duplicados y posibles datos
  sensibles y excluye reuniones privadas. Sin permiso, solo comunica
  indicadores booleanos de memoria del proyecto. Antes de buscar en la web,
  rechaza consultas u objetivos que incorporen términos exclusivos del
  resumen, incluidos nombres cortos y códigos. Compara palabras, pares e
  identificadores compuestos con la
  frase actual, la ciudad y los turnos recientes autorizados. Es un filtro
  heurístico.
- **Consolidar memoria del proyecto con IA al finalizar** (`final_memory_ai`)
  permite una consulta adicional a OpenAI al guardar una nueva revisión
  activa de una reunión no privada. Requiere `requests > 0` y no consume
  el cupo en vivo. En la misma respuesta pide un título breve en español.
  Filtra posibles identificadores nacionales y otros datos sensibles,
  conserva los títulos manuales y usa el título local si descarta la propuesta.
  Tras verificar permisos y fuentes, envía hasta 48.000 caracteres de la
  transcripción final filtrada, 40 tareas abiertas y 25 datos conocidos.
  En **Tiempo real** usa el texto de archivo diarizado con el modelo
  predeterminado. Las etiquetas de hablante se quitan al verificar las citas.
  Si falla, se conserva la revisión local. `memory_consolidated` registra
  el resultado y, cuando están disponibles, los conteos de tokens.

### Aportaciones de Halo

En **Tiempo real** y **Por intervalos**, Biblioteca conserva hasta 100
aportes mostrados por Halo en reuniones no privadas. Guarda categoría,
título, texto, cita y enlace válido cuando corresponden, con el tiempo de
grabación sin pausas. Las actualizaciones del mismo grupo dentro de cinco
segundos conservan la marca inicial. Marcar la reunión como privada elimina
los aportes. Este registro es independiente de la traza en memoria.

## Host contract

Create one `here.ui.assistant_halo.HaloAssistant(parent, overlay, data_dir)`
on the GUI thread. Keep the instance for the lifetime of the floating Halo.
The host owns transcription, project selection and retrieval. The assistant
accepts text only. It never starts recording or opens the library.

1. Call `set_project(project_id)` before supplying evidence. Use stable opaque IDs.
   In Here Dev, **Asistencia** in Captura and **Detener asistencia** or
   **Activar asistencia** on the ring share `set_enabled(bool)` for the
   current project. The gear and **Ajustes de asistencia** call `configure()`.
   The ring toggle preserves recording or pause state and network permissions.
   In **Solo grabar**, the toggle only saves the preference. After **Silenciar**,
   **Activar asistencia** resumes on new speech without replaying earlier text.
   Check `enabled` after a settings or project change.
2. Supply verified entries from **only the active project** with
   `set_context(entries)`. Each meeting carries string fields
   `meeting_id`, `title`, `started_at` and `text`. Here Dev adds the local
   replay records in `memory` and can also supply a
   [task file](#local-project-tasks) with `context_file` (filename) and
   `text`. Supply an empty list when
   no evidence is available. The host is responsible for access checks and
   refreshing the snapshot when meetings change or disappear.
3. Call `begin()` for each recording. Pass each confirmed fragment **once**
   with `feed(text)`. For interim recognition use `feed(text, final=False)`
   with the entire current draft. Never replay the confirmed prefix.
4. Mirror capture state via `pause(True)`, `pause(False)` and `end()`.
   Call `shutdown()` before disposing of the UI. All host calls run on the
   GUI thread.

## Halo capsule in Here Dev

Halo stays in place. The capsule opens toward the center of the screen
and the thumbs appear at the far end. Hovering or opening the menu delays
dismissal. **×** closes the current reply even when pinned with **Fijar**.
A grouped list can grow in place while pinned.

**Tiempo de lectura** selects **Corto** (5 seconds), **Medio** (8, default)
or **Largo** (12) per project. After wrapping, the capsule multiplies that
time by `1 + max(0, (words - 8) / 20, (lines - 2) / 6, sentence_breaks / 4)`.
Only the largest adjustment applies. Resizing recalculates the timer,
which caps at 120 seconds.

Web and contextual replies preserve line breaks between items and any
numbering supplied by the model. Local lists use bullets. The renderer
underlines cited words using `Card.source_spans` for a single cited URL.
When a citation has no useful label, the capsule adds **Saber más**.
For pages consulted without a direct citation, **Fuentes** opens a
chooser. The same list appears under **Ver fuentes** in history.
URLs and HTML in free text remain inert.

An underlined previous price or quote requests the cited meeting through
`evidenceRequested`. For the triggering phrase, use **Fuente** in the
context menu. A click on unlinked text shows the thumbs. A second such
click dismisses the reply. Voting updates the in-memory history and hides
the thumbs without changing the pin or scroll position. If the reply
changes during a click, the new reply requires a fresh click.

## Synthetic walkthrough

Use a temporary data directory, an empty test project and a fake transport.
Enable assistance in that project. Keep network options off for local cases.

| Input | Expected behavior |
| --- | --- |
| ¿Cuánto es 19 + 23? | A local calculation yields 42 without a wake word. |
| Che, Here, calculá 19 + 23 | The invocation targets Here. Run in a fresh session to avoid duplicate suppression. |
| Five successive phrases starting with “Pendiente:” | A single list grows to five items. |
| Hay que revisar el plano. ¿Hay algún pendiente? | Halo recalls the open task locally. |
| Lucía se encarga de enviar el contrato mañana. ¿Qué queda cerrar por esta parte? | With task context enabled, only the recall question triggers a lookup using the commitment. |
| No me acuerdo cuándo era la instalación. | With “Decidimos que la instalación es el jueves.” in project evidence, Halo quotes Thursday even if a later task mentions Tuesday. |
| Bueno, ahora la impresora está a doscientos pesos. | With “La impresora cuesta 140 pesos.” in project evidence, Halo compares 140 and 200 locally. |
| El monitor cuesta 150 USD. | With “El monitor cuesta 100 USD.” in project evidence, a price card cites the prior amount. |
| El monitor cuesta 150 EUR. | The USD evidence alone does not establish a price change. |
| Qué lindo día, voy a salir | With web enabled and Rosario configured, detection requests weather for Rosario. |

The tests use synthetic strings and disposable widgets. They do not certify
provider answers, installed capture, microphone recognition or a packaged build.

## Consent and storage

Assistance, OpenAI processing and web searches start disabled. The host passes
a trusted data directory. Preferences use `assistant-<sha256(project_id)>.json`
under that directory. Hashing prevents treating IDs as paths. The file is
plain JSON, including the optional city and chosen invocation name. It contains
no API key, history, evidence text or transcript. Missing or invalid settings
fall back to disabled defaults. Writes use Qt's atomic save mechanism.

**Tarjetas por hora** allows 1–60 interventions per project in a rolling
hour. Only the original schema without timing fields maps 61–120 to 60
and defaults to **Medio**. Complete settings with the old duration and
multiplier validate both and map 3–5 seconds to `short`, 6–10 to `medium`
and 11–30 to `long` in `reading_time`. Missing `meeting_context`,
`conversation_context` and `live_memory` flags default to false.
Enabling `conversation_context` requires a boolean in the complete current schema.
**Consultas por hora** (`requests`, entero de 0 a 600) limita los intentos
proactivos. Cero bloquea la red de Halo, incluida la consolidación final.
Con asistencia, IA y consultas habilitadas, llamar a Halo por su nombre
(`wake`) exime al pedido y su búsqueda de ambos cupos y de la espera entre
tarjetas. Siguen vigentes los permisos y el máximo de tres trabajos simultáneos.

Cada proyecto combina límites por hora móvil con dos reservas que se
recargan al ritmo configurado por hora. La capacidad de ráfaga es
`min(3, hourly)` para tarjetas y `min(requests, max(8, requests // 6))`
para consultas. Una reserva vacía frena la ráfaga. Agotar el cupo horario
positivo de consultas genera un solo aviso hasta recuperar capacidad.
La asistencia local continúa.

Web and contextual processing have separate switches. Responses requests
use `store=false`. Web requests allow one tool call. Ordinary lookups send
the detector's query of up to 220 printable characters. Web lookups can
also include a separate user goal of up to 160 printable characters.
No library snapshot or project identifier belongs in a request. Even a short
spoken query may include sensitive details. Enable these options only where
sharing that input is appropriate. Source checks establish that a returned
link appears in search evidence. They cannot establish the truth of an answer,
the safety of a destination or its future availability.

With **OpenAI para preguntas y sugerencias**, `assistant_semantic.py`
evaluates unresolved speech. **Discreta** (0) accepts directed or urgent
speech. **Equilibrada** (1) adds conversational cues. **Súper activa** (2)
also considers non-noise phrases of at least three words and 12 normalized
characters. Ungrouped, nonurgent cards have respective cooldowns of 45,
15 and zero seconds.

El evaluador recibe la iniciativa elegida. **Discreta** prioriza pedidos
y dudas concretas, **Equilibrada** suma decisiones prácticas y **Súper
activa** ofrece también aclaraciones y datos útiles. En este último nivel,
Halo espera hasta 7 s desde el primer candidato no urgente. Con
`conversation_context` agrupa hasta tres fragmentos, adelanta el envío al
alcanzar 220 caracteres y limita la consulta a 260. Sin ese permiso conserva
solo el último candidato sin reiniciar el reloj. Una invocación, una
urgencia, una señal de duda o un cálculo descartan el lote pendiente.

The evaluator sends the utterance (up to 260 characters), configured city,
enabled categories, web permission and boolean hints for project tasks,
decisions and prices. The optional project digest follows the V2 limits above.
Public `recent_cards` can
include five summaries from the last ten minutes (calculations, conversions,
sourced web results and direct AI answers). Meeting evidence is excluded.
**Usar contexto reciente de la charla (90 s)** (`conversation_context`)
opts into `recent_turns` from this recording only, up to 12 turns and
1,800 characters. Without consent, Halo can complete an open question,
command or calculation locally. It never sends stitched speech for evaluation.

Within one confirmed turn, Halo can combine adjacent eligible sentences
into one evaluation (260 characters total). Wake-directed requests stay
separate. Without conversation consent, each sentence must qualify on
its own and a wake boundary drops earlier undirected evaluation candidates.
Task and commitment routes use local evidence. A general commitment query
checks remembered commitments first. Unmatched topics fall back to pending tasks.

The evaluator can stay silent, route to local recall, answer directly or
propose a web search. A follow-up needs web permission, an enabled category
and another request on a cache miss, subject to the wake exemption. Search carries the user's
goal separately from the query. Halo caches verified web answers for ten
minutes by category, normalized query and goal. Direct web matches skip
evaluation. A silent decision retains only a valid silence reason
(such as `chatter`) and discards all routing and answer text.

For **Pendientes**, enable **OpenAI para preguntas y sugerencias** and
**Usar frases de esta reunión al consultar pendientes** to allow a separate
billable lookup. On recall only, Halo can send “¿Qué pendientes quedan?”
with up to eight selected commitments from confirmed speech in this
recording, each at most 160 printable characters. This request uses no
web tool. Explicit tasks, prior meetings and the project file stay local.
Changing permissions clears candidates.

**Actualizar la memoria en vivo con IA** is an independent, billable
project option. It starts off and requires `enabled`, `ai` and `live_memory`.
Turning off **OpenAI para preguntas y sugerencias** clears this permission.
Halo uses a 1,200 ms window to group relevant confirmed sentences that
local rules could not interpret. Each batch holds up to six distinct
sentences of at most 240 characters each and uses one slot in the shared
hourly query limit. The request includes no library, context file or web
tool. Returned changes
must quote an entire submitted sentence and extract their subject and any
value from that sentence. These checks cannot prove the interpretation.

Remote lookups use a 12-second network timeout, zero retries and a
350-token output limit. Semantic evaluation allows 250 output tokens.
Pattern checks reject common credential markers,
email addresses and links. They are
heuristics. The assistant does not fetch citation targets to verify them.
One completed assistant message may contain several `output_text` parts,
up to 1,400 characters including the newlines that join them. Only weather
requests with a recognized forecast block at the start allow up to 8,192
characters before compaction. Each citation range must fit its own part
before conversion to a position in the answer.
The contextual path requests a suggestion without a search tool.

Aunque se solicita una sola llamada a la herramienta, Halo admite de una
a cuatro operaciones web completadas y reúne sus fuentes. Para noticias,
lanzamientos, precios, horarios y eventos recientes, la instrucción del
evaluador exige buscar en la web si está habilitada.

- **Páginas citadas**. Cada cita debe apuntar a una URL HTTPS válida de la
  evidencia. Si hay varias páginas, **Fuentes** lista hasta ocho en orden
  de aparición (`multiple_citations`), sin atribuir todo el texto a una.
  Una cita inválida descarta la respuesta.
- **Páginas consultadas**. Sin citas, se exige una acción de búsqueda y
  fuentes válidas. Solo se admiten clima reconocido, lugares, búsquedas
  generales y conceptos de bajo riesgo. Se muestran hasta ocho páginas
  sin atribuirles afirmaciones concretas.
- **Temas sensibles**. Halo evalúa consulta, objetivo y respuesta. Si
  detecta riesgos como medicación o asesoramiento laboral, financiero o jurídico,
  exige cita directa y rechaza respuestas de memoria. Usos técnicos de
  «combinar» o «consumir» por sí solos no indican ingesta.

For single facts, the prompt targets 12 words or fewer. Halo can shorten
a long, low-risk paragraph to its first complete sentence. Lists keep
their items. A citation in a removed suffix remains accessible through
**Saber más** without attaching its label to unrelated words.

Weather summaries fit one line of up to 30 words and 140 characters
(180 for future forecasts), or 35 words and 220 characters with a goal.
Web requests with a goal put the search query and the untrusted goal on
separate plain-text lines. For a specific decision, Halo prefers actionable advice
around forecast tables, preserving citation offsets. Explicit Spanish clock
times can satisfy a compatible requested part of the day.
For general forecasts, Halo prefers a short summary and can extract current
conditions in Celsius. Daily tables and Fahrenheit readings stay hidden.
Spanish calendar dates must match the requested day against local or
UTC time, including yearless dates across New Year.
Para un pronóstico futuro con citas, la evidencia debe corresponder a la
línea elegida. Una cita en otra fila de la tabla no la respalda.
If no suitable summary survives,
a sourced, period-matched block of 24 ordered hourly Celsius readings can
provide the day's minimum and maximum and any explicit rain or storms.

“No sé si va a llover hoy” sends only “clima Montevideo Uruguay lluvia hoy”
when that city is configured. Recognized periods include today (default),
tomorrow, the day after tomorrow and parts of today. Halo keeps the original
rain wording, including negation, timing and probability, and adjusts
citation offsets while preserving source access. Temperature or cloud
cover alone cannot answer a rain question.

## Halo diagnostics

Open **Logs** in [Here Dev](../../README.md#here-dev-on-windows) with the
default **INFO** level. A purple check on **Asistencia** shows the project's
current setting. Live cards also require **Tiempo real** or **Por intervalos**.
The toggle preserves the selected mode and the project's web and OpenAI
permissions. Changing the enabled state with the toggle or dialog adds a
**Preferencias** entry before or during capture. Check **Inicio** for the
mode and assistance state when recording began. **Texto provisional** marks
the first draft, if one arrives before **Texto confirmado**. Each appears
at most once per session. **Sin sugerencia** means the local detector processed confirmed
speech and returned no card. Dev reports it at most once every ten seconds.
**Omitida** explains why Halo skipped a card, for example because
it was a duplicate or the hourly limit was reached.

If **Tiempo real** shows no text, open **Logs** and check the
[connection and fallback events](HERE_RECORDING.md#realtime-diagnostics).
**Conexión lista** confirms session setup. **Texto confirmado** tells you
when the enabled assistant first received confirmed speech.

The KPI strip and **Sesión actual (memoria)** show in-memory counters,
estimated token cost and up to 80 fragment/decision rows. Halo never writes
that trace or session snapshot to disk.

Separately, the panel shows up to 80 recent events from rotating logs.
`halo_log` accepts `semantic_evaluated`, `semantic_silent`, `semantic_routed`,
`cache_hit` and `budget_notice`, plus optional `input_tokens` and
`output_tokens` counts. New reasons include `helpful`, `not_helpful`,
`rhetorical`, `chatter`, `already_answered`, `private_info`, `needs_web`,
`routed_web`, `routed_local` and `direct_answer`. The quota notice uses
`request_limit`.
Lookup timing includes local checks, so a failed attempt may have stopped
before any network request. Even with HTTP 200, Halo may reject a citation
and show a local card. Events use controlled codes and omit the query,
reply, transcript, URLs, credentials and raw exceptions.
Dev distinguishes multiple messages, unsupported content and an answer
over the character limit. Multiple text parts within one message are allowed.

**Con fuentes** (`sources_only`) marks a successful lookup with consulted
pages and no direct citation. **Logs** distinguishes a missing required
citation (`citation_missing`), an unsupported annotation (`citation_type`),
an invalid link (`citation_url`)
and a range outside its text part (`citation_bounds`). For weather,
`weather_feed_only` indicates a forecast feed with no valid page URL.
The earlier `citation_rejected` code cannot distinguish these cases.

## Reproducing the contract check

Run from this worktree after `uv sync --frozen --dev` in PowerShell 7.

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:OPENAI_API_KEY = "synthetic-test-key"
$env:HERE_ENV_FILE = Join-Path $PWD "nonexistent-test-here"
uv run --no-sync pytest -q tests/test_assistant_contract.py
```

## Evidence and limits

Connect `evidenceRequested(str, str)` to a host handler that rechecks the
meeting ID and exact quote in the current project before navigation. The
signal carries those two values in that order. A click on a web citation
opens its validated HTTPS URL through the system browser.

History and votes are in memory, capped at 100 cards and cleared on project
change or context replacement. A grouped update replaces its previous history entry. Hourly limits
use rolling windows per project in the running instance. Restarting resets
these counters. The defaults allow 24 interventions and four lookup attempts
per hour after opt-in. Failed attempts can consume budget. The request limit
is a count, not a currency ceiling. Timeouts and cancellation can discard a
result locally even if the provider has already received the request.

The initial contract run failed all six tests on missing modules. The same
six tests passed in 1.74 seconds after implementation on the development
worktree. This duration includes pytest overhead and does not measure latency.

The detector retains up to 500 excerpts, 500 prices and 40 items per live
list. Exchange queries use the stated region or the configured city or
region. Without either, Here asks for clarification.

### Local project tasks

Here Dev reads one optional file explicitly linked by the project's
`halo_context_file` field. There is no file picker. Use a relative path
such as `Testeo/Contexto-Ejemplo.txt` under `~/Documents/Here-Dev`, matching
`folder/Contexto-*.txt`. Use UTF-8 with an optional BOM, up to 64 KiB.
Halo skips missing or invalid files, symlinks and hard links while
keeping eligible meetings.

Halo reads the file first, then replays up to 40 shareable completed
meetings in chronological order. A private mark excludes the entire
meeting from this context. Only price matching uses the first 50,000
characters of each active revision. Halo keeps up to 40 earlier tasks
across both sources, deduplicates matching wording and applies
unambiguous completions.
Recognition is heuristic. Try “Pendiente: enviar el contrato” in the file
and “Ya envié el contrato” in a later recording.

Task updates preserve the scope of a displayed project list. Ask
“¿Qué tarea nos queda?”, “¿Qué pendiente nos queda?” or “Bien, no sé qué
tarea nos queda.” to include earlier items grouped by source. Halo also
recognizes “¿Qué tarea nos quedan?” in speech transcripts.

Local rules track completions, cancellations, reopenings, decisions,
budgets, dates, owners and commitments. Ask “¿Qué decidimos?” or
“¿En cuánto quedó el presupuesto?” to recall recognized facts.

Al guardar, Here revisa localmente el texto sin etiquetas de hablante.
Omite preguntas y frases de más de 400 caracteres. `memory_review` guarda
la revisión, una huella y posiciones de evidencia. La versión 1 sigue
vigente para cambios simples. La versión 2 agrega el título exacto de la
tarea previa cuando la consolidación identifica un cierre dirigido.
Halo valida la frase completa, incluso si recibió solo una cita parcial
inequívoca, y comprueba que la acción y el objeto coincidan. Un plan
futuro por sí solo no cierra la tarea. Al recuperar la memoria, si cambia
el texto o la revisión o falla la validación del índice, Here reprocesa
el texto localmente sin reutilizar esas sugerencias ni llamar al proveedor.

## Focused verification

`tests/test_halo_weather_smoke.py` uses simulated responses by default.
The optional live check requires `HERE_PROVIDER_SMOKE_KEY` and either
`HERE_RUN_HALO_WEATHER=1` for general weather or `HERE_RUN_HALO_WEATHER=rain`
for today's rain. Each run makes one billable Montevideo lookup and checks
length and HTTPS evidence. Rain mode also checks for a rain outlook.

`tests/halo_judge.py` evaluates synthetic answers for grounding, completeness,
relevance and brevity. Offline tests use a fake client. The separate,
opt-in `tests/test_halo_judge_smoke.py` requires authorization for four
billable calls, two to GPT-4.1 mini for answers and two to GPT-4.1 for
controls and scoring. Deterministic checks supplement the judge. The app
never calls the judge.

Run the assistant test files using the environment above. To inspect the light
and dark widgets, point HERE_ASSISTANT_SCREENSHOTS at a disposable directory
before running the tests. The Windows offscreen plugin needs the test to
register the installed Segoe UI fonts for readable rasterization.

```powershell
$env:HERE_ASSISTANT_SCREENSHOTS = Join-Path $PWD ".venv"
uv run --no-sync pytest -q (Get-ChildItem tests/test_assistant*.py).FullName --junitxml=.venv/assistant.xml -o junit_family=legacy
```

The second synthetic pass ran 90 tests in 6.26 s, all passing. From the first feed to
the grouped card containing all five unpunctuated tasks took 588 and 583 ms
in two offscreen runs, including the 520 ms stability wait. A split,
punctuated arithmetic question reached history in 54 ms. These are samples
on a development machine. They exclude audio capture and transcription.
Drafts can expedite the preceding confirmed phrase. Only confirmed text
can generate interventions. Call set_context before begin since refreshing
the index clears live lists and pending responses. End cancels unfinished
work. Do not rely on it to drain a final fragment.

Independent review led to cancellation checks immediately before dispatch,
clearing conversational follow-up state on pause, retaining deduplication
keys after successful searches, grouping queued updates against a single
budget slot and preserving prior recordings' lists in memory. GUI tests
exercise these paths, including a complete fake HTTP weather response
through to Halo and suppression on the next recording.

## Conversational acceptance and revocation

Questions about actions or decisions do not create commitments. General
questions stay silent on lookup failure or if the reply repeats the same
words after ignoring case and punctuation. “¿Hay algún pendiente?” and
“Después, ¿qué, qué pendientes quedan?” also recall [project tasks](#local-project-tasks).
An empty list gets an explicit answer.

With task context enabled, Halo supplements local tasks with validated
bullets from the lookup. Each bullet's capitalized words, recognized calendar
terms and tokens containing digits must occur together in one selected
phrase. This heuristic can miss attribution errors. Rejected answers leave
the local tasks visible or show “No pude verificar los pendientes.” if
none were recorded. History keeps the reply and a deduplication digest
without the request excerpts. Task changes invalidate stale lookups.

“Ya envié el presupuesto” closes “enviar el presupuesto”. For less predictable
verbs use “Marcá como hecho” followed by the original task. Closures require
an unambiguous match. The count remains visible while completed items drop
out. Spoken numbers and arithmetic cues work inside a sentence. The price
comparison keeps the original quote while normalizing spoken amounts.
For reminders about dates or amounts, Halo looks for an explicit agreement
on the same normalized subject in the current conversation, then in the
project. A task mentioning that subject cannot replace the agreement.
Decision changes compare explicit assignments to the same subject, including
choices for the same purpose and changes to agreed dates. These rules are
conservative and cannot recognize every paraphrase.

With web and the matching category enabled, indirect questions can trigger
a low-priority lookup for a known public concept or a distance between two
recognized Uruguayan cities. Halo accepts a corrected pair and assumes road
distance unless the speaker specifies a straight line. For an incomplete
cue such as “Habría que saber cuál es la…”, only the next fragment within
five seconds can complete it. Halo remembers a deadline for this purpose.
Negated interest and simple mentions do not trigger these lookups.

“Here, averiguame esto” reuses the topic. A direct request within 60 seconds
promotes a matching result or pending request without a second call.
Web failures stay silent unless the request used the wake word. Even then,
a verified result for the same category and query in the past 60 seconds
suppresses the failure card. After validation, Halo trims familiar
closing offers of help while keeping conditions, numbered items and citations.

Passive place recommendations use recognized
neighborhoods or the configured region. For example, a bar tonight in Punta
Carretas sends “bares abiertos esta noche Punta Carretas Montevideo Uruguay”.
The public vocabulary is bounded. Explicit requests support other terms.

With contextual assistance enabled, local signals from adjacent sentences
can combine into a tradeoff such as time versus quality. Passive obstacle
prompts use abstract labels, without names, amounts or transcript excerpts.
The feature stays subject to category switches, cooldown and rolling
budgets. Greetings and common sound checks are suppressed.

Closing a card advances the queue. “No repetir” also suppresses the same
normalized query or local body until project switch or shutdown. Suppression
uses an in-memory digest and covers both concept and follow-up search. A
changed list can appear again. Replacing context, including set_context([]),
dismisses dialogs, clears visible text, cards, votes and pending responses,
and switches to a fresh index before queuing work. The host must discard
stale retrieval results before calling set_context since entries carry no
project ID. Notify the adapter on deletion even if the new snapshot is empty.

The second independent review identified questions being recorded as facts,
passive prompts containing names, greetings, negated outings and duplicate
display of a promoted card. Regression tests cover these findings and rapid
project changes. Focused Ruff checks covered 17 files and mypy checked ten
new source modules with the flat package mapped to here.
