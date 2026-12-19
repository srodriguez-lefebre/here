# Here assistant for Halo

## Host contract

Create one `here.ui.assistant_halo.HaloAssistant(parent, overlay, data_dir)`
on the GUI thread. Keep the instance for the lifetime of the floating Halo.
The host owns transcription, project selection and retrieval. The assistant
accepts text only. It never starts recording or opens the library.

1. Call `set_project(project_id)` before supplying evidence. Use stable opaque IDs.
   Call `configure()` from Home or the Halo menu for preferences and history.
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

## Synthetic walkthrough

Use a temporary data directory, an empty test project and a fake transport.
Enable assistance in that project. Keep network options off for local cases.

| Input | Expected behavior |
| --- | --- |
| ¿Cuánto es 19 + 23? | A local calculation yields 42 without a wake word. |
| Che, Here, calculá 19 + 23 | The invocation targets Here. Run in a fresh session to avoid duplicate suppression. |
| Five successive phrases starting with “Pendiente:” | A single list grows to five items. |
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
A web reply must have a completed search and a matching HTTPS citation from
the returned sources. Missing or inconsistent evidence suppresses the reply.
The contextual path requests a suggestion without a search tool.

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
change. A grouped update replaces its previous history entry. Hourly limits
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
was found within those bounds. The currency query defaults to ARS.

## Focused verification

Run the four test files using the environment above. To inspect the light
and dark widgets, point HERE_ASSISTANT_SCREENSHOTS at a disposable directory
before running the tests. The Windows offscreen plugin needs the test to
register the installed Segoe UI fonts for readable rasterization.

```powershell
$env:HERE_ASSISTANT_SCREENSHOTS = Join-Path $PWD ".venv"
uv run --no-sync pytest -q (Get-ChildItem tests/test_assistant*.py).FullName --junitxml=.venv/assistant.xml -o junit_family=legacy
```

The final synthetic run passed 38 tests in 5.24 s. From the first feed to
the grouped card containing all five unpunctuated tasks took 577 and 585 ms
in two offscreen runs, including the 520 ms stability wait. A split,
punctuated arithmetic question reached history in 46 ms. These are samples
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
