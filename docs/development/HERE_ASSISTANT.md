# Here assistant for Halo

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
   `set_context(entries)`. Each dictionary carries string fields
   `meeting_id`, `title`, `started_at` and `text`. Supply an empty list when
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

**Duración base** sets a project’s timer to 3–30 seconds (default 8).
For **Mensajes largos**, **Duración fija** uses only the base. Otherwise
add the larger of 400 ms per word beyond eight and one second per
rendered line beyond two, counting only excess words and lines. Multiply
this extra time by 1 (default), 1.5 or 2. The timer caps at 120 seconds
and recalculates when text wraps to fit a new width.

Web and contextual replies preserve line breaks between items and any
numbering supplied by the model. Local lists use bullets. The renderer
underlines cited words using `Card.source_spans`. All web spans in one
reply must refer to the same validated HTTPS URL in the search results.
When a citation has no useful label, the capsule adds **Saber más**.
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
hour. Complete legacy files missing both timing fields use the defaults
and load hourly limits of 61–120 as 60. The current schema rejects limits
above 60.

Web and contextual processing have separate switches. The Responses request
uses the detector's query, with `store=false`. Web requests allow one tool call.
No library snapshot or project identifier belongs in a request. Even a short
spoken query may include sensitive details. Enable these options only where
sharing that input is appropriate. Source checks establish that a returned
link appears in search evidence. They cannot establish the truth of an answer,
the safety of a destination or its future availability.

The OpenAI client uses a 12-second network timeout, zero retries and a
350-token output limit. Input is limited to 220 printable characters. Pattern
checks reject common credential markers, email addresses and links. They are
heuristics. The assistant does not fetch citation targets to verify them.
One completed assistant message may contain several `output_text` parts,
up to 1,400 characters including the newlines that join them. Each citation
range must fit its own part before conversion to a position in the answer.
A web reply requires one completed search. All citations must use the
same validated HTTPS URL from that search's sources. Missing or
inconsistent evidence suppresses the reply.
The contextual path requests a suggestion without a search tool.

For weather, the prompt requests one search for a public hourly forecast
page and one inline HTTPS citation. It asks for a Spanish sentence under
30 words with the local date, temperature in Celsius and near-term rain
outlook. A feed alone cannot supply a verifiable page.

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

The panel shows up to 80 recent events from the local rotating logs.
Lookup timing includes local checks, so a failed attempt may have stopped
before any network request. Even with HTTP 200, Halo may reject a citation
and show a local card. Events use controlled codes and omit the query,
reply, transcript, URLs, credentials and raw exceptions.
Dev distinguishes multiple messages, unsupported content and an answer
over the character limit. Multiple text parts within one message are allowed.

For web replies, **Logs** distinguishes a missing citation (`citation_missing`),
an unsupported annotation (`citation_type`), an invalid link (`citation_url`)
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

Local matching uses up to 40 recent meetings ordered by `started_at` and the
first 50,000 characters of each. The detector retains up to 500 excerpts,
500 prices and 40 items per live list. Unmatched evidence means that no match
was found within those bounds. Exchange queries use the stated region or the configured city or region. Without either, Here asks for clarification.

## Focused verification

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

The assistant distinguishes confirmed fragments from questions. Questions
about actions or decisions do not create commitments. Ask “¿Qué falta cerrar
esta reunión?” or “¿Qué nos queda pendiente?” to recall the current list.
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
Passive `search` and `concepts` failures stay silent. A matching direct
request can surface the failure once. After validation, Halo trims familiar
closing offers of help while keeping conditions, numbered items and citations.

Passive place recommendations use recognized
neighborhoods or the configured region. For example, a bar tonight in Punta
Carretas sends “bares abiertos esta noche Punta Carretas Montevideo Uruguay”.
The public vocabulary is bounded. Explicit requests support other terms.

With contextual assistance enabled, local signals from adjacent sentences
can combine into a tradeoff such as time versus quality. Passive obstacle
prompts use abstract labels, without names, amounts or transcript excerpts.
Direct questions can include the short question itself. The feature stays
subject to category switches, cooldown and rolling budgets. Greetings and
common sound checks are suppressed.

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
