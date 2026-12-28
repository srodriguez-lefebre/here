# here

Here is a Windows desktop app with a Python CLI. Record your microphone,
system audio or both. Keep recoverable audio, search transcripts, play a
matching passage or ask a local question and follow its citations.

If cloud transcription fails during recording, Here can automatically send
the entire saved recording to OpenAI after you stop. This can incur additional
charges even for audio already sent.

## Requirements

- Windows for combined microphone and system-audio capture and diagnostics
- An OpenAI API key for cloud transcription or online assistance. The desktop,
  library and local recovery open without a key.
- Python 3.12.6 or later for source/wheel development; the Windows installer
  includes its own Python runtime

## Installation

For **Here 0.8.1** on Windows 11 x64, run
`here-0.8.1-windows-x64-setup.exe` from the Windows package build.
It installs for the current user under
`%LOCALAPPDATA%\Programs\here` and creates Start entries for here and its
uninstaller. Exit through **Salir** before reinstalling or updating so the
installer can replace the application. Uninstalling preserves `%LOCALAPPDATA%\here`
and any configured data directory. It never enables automatic startup or recording.

The Windows package workflow uploads the installer, portable ZIP, SHA-256
manifest, inventory, build provenance and third-party notices. To use the
ZIP, verify its hash, extract it and open `here.exe` from the extracted folder.
**Acerca de** shows the installed version, source commit, build date and tool
versions. Use it to verify the result of a manual update.
[Workflow](https://github.com/srodriguez-lefebre/here/actions/workflows/windows-package.yml) ·
[Build instructions](docs/development/WINDOWS_DISTRIBUTION.md)

For source development, run this from the repository root.

```powershell
pip install -e .
```

This installs the current CLI commands:

```powershell
here
record
here-gui
```

`here-gui` starts the Qt interface with the real application controller. Its
visual layer can also be exercised without audio hardware or provider calls with:

```powershell
here-gui-preview
```

The preview simulates devices, audio levels and processing. You can try the
controls without recording audio, opening your library or calling OpenAI.

### Here Dev on Windows

To try edits with real recording, install `uv` and PowerShell 7, then run
this once from the repository root.

```powershell
pwsh -File .\scripts\install_here_dev.ps1
```

Open **Here Dev** from the desktop. The shortcut runs this checkout in its
own editable Python environment. After editing Python files, finish recording,
choose **Salir** and reopen the shortcut. Rerun the script if dependencies
change. The installed app stays in place.

Here Dev keeps its library, recordings, settings and logs under
`%LOCALAPPDATA%\Here Dev`. If the process has no key and that folder has no
`.env`, Dev can read `OPENAI_API_KEY` from `%LOCALAPPDATA%\here\.env` without
copying it. Settings and permissions stay separate.

In **Ajustes**, **Guardar y cerrar** saves the preferences you edited
and closes the dialog on success. **Cancelar** discards unsaved edits.
Library operations you already confirmed remain in effect.

En **Captura**, elegí el micrófono y la salida de audio del sistema.
Here Dev recuerda los nombres por proyecto. Si faltan o se repiten,
revisá la selección. Podés cambiar de dispositivo mientras grabás o en
pausa desde **Captura** o con clic derecho en Halo, sin cortar la grabación.

Si un canal queda en silencio, al minuto aparece un aviso ámbar solo en
**Captura**. A los dos minutos se vuelve rojo y aparece también en Halo.
A los tres minutos aumenta de tamaño. Usá
**Cambiar** para elegir otro dispositivo o **×** / **Ignorar** para
silenciar solo ese aviso. La pausa detiene ambos contadores.

El medidor de **Captura** hace más visibles los sonidos suaves. Cambia
la escala de la barra, sin alterar el WAV ni los avisos de silencio.
En **Tiempo real**, el dictado aplica ganancia adaptativa y filtrado
espectral al micrófono. El audio del sistema y la transcripción final
por intervalos conservan su procesamiento.

In **Captura**, click **Asistencia** once to turn it on or off. Here Dev
saves the choice per project. A purple check means assistance is enabled.
For live cards, also choose **Tiempo real** or **Por intervalos**. The
toggle leaves the recording mode, OpenAI suggestions and web permissions
unchanged. Cloud transcription and optional online queries can incur charges.

El engranaje de **Asistencia** abre **Asistente del proyecto**. En
**Preferencias**, usá **Mostrar ayuda junto al Halo durante la grabación**
para desactivar la asistencia sin perder las selecciones. Si la activás,
ingresá un nombre para llamar al asistente, por ejemplo Here, Nova, Leo
o Maya. Si lo dejás vacío, el formulario señala el campo al guardar.
Pasá el puntero por **?** o hacé clic para leer una explicación breve.

While recording or paused, right-click the ring. Below **Destacar momento**,
choose **Detener asistencia**, **Activar asistencia** or **Ajustes de asistencia**.
**Activar asistencia** also clears **Silenciar**. In **Solo grabar**, the
toggle only saves the project preference.

In **Preferencias**, use the **Tarjetas por hora** slider to cap proactive replies
for this project in any 60 minutes (1–60, default 24). For **Tiempo de lectura**,
choose **Corto** (4 seconds), **Medio** (6, default) or **Largo** (10).
Longer replies automatically get more time, up to two minutes.

Choose **Discreta** for direct or urgent requests, **Equilibrada** for
conversational hints or **Súper activa** to let Halo consider ordinary
statements too. For ordinary ungrouped cards, the minimum gaps are
120, 45 and 0 seconds respectively. Higher initiative can use more queries.

En **Ayudas**, elegí **Ayudas en tu equipo**, **Asistente inteligente
(OpenAI)** y **Búsqueda en internet** por separado. **Uso de consultas**
ofrece **Sin red** (0/h), **Mínimo** (30/h), **Equilibrado** (120/h),
**Alto** (360/h) y **Libre** (600/h). Si el proyecto tenía otro cupo,
aparece como **Personalizado**. La rueda del mouse no cambia la selección.
**Sin red** bloquea los envíos del asistente.
Con IA y cupo positivo, si llamás a Halo por su nombre,
la consulta queda fuera de los límites horarios y puede generar cargos
incluso después de agotarlos. Halo distribuye la actividad proactiva
durante la hora y avisa una vez al agotar el cupo. En **Súper activa**
puede esperar hasta siete segundos para agrupar comentarios no urgentes.
Sin permiso de contexto reciente conserva solo el último comentario apto.

With live assistance on, try “¿Cuánto es tres por cinco?” while recording.
Halo stays where you put it. The capsule opens to its left on the right
half of the screen and to its right on the left half. Hover to keep it
visible. Click underlined words or **Saber más** to open the cited
source. An underlined previous price takes you to the meeting that
mentions it. Lists keep separate lines and any numbering.

Click **×** to close the reply. Click unlinked text to show the thumbs,
then choose one to vote. The thumbs disappear and the reply stays open.
To change your vote, reveal the thumbs again.
Right-click for **Fijar**, **No repetir**, **Silenciar** or **Fuente**
when the original phrase is available.

With **Pendientes y decisiones** enabled, say “Hay que revisar el plano.” Halo tracks
the task silently. Ask “¿Qué tarea nos
queda?” or “¿Qué pendiente nos queda?” to include open tasks from earlier
meetings in this project and its optional [local context file](docs/development/HERE_ASSISTANT.md#local-project-tasks).
Halo groups earlier items by source, even after the online limit is reached.
It also tracks completions, cancellations, reopened tasks, decisions,
budgets, dates, owners and commitments locally. Try “El presupuesto pasó
de 1000 a 1500 pesos.” Then ask “¿En cuánto quedó el presupuesto?”
Check the original wording if a change looks wrong.

Al activar **Asistente inteligente (OpenAI)** se marcan tres permisos
que pueden generar cargos. Antes de guardar, desplegá **Opciones avanzadas**
y desmarcá los que no quieras usar. Abrir la ventana conserva los permisos
vigentes. También podés ajustar las categorías locales y web por separado.

- **Usar contexto reciente de la charla (90 s)** envía frases recientes
  filtradas de esta grabación para interpretar preguntas como «¿Y mañana?».
- **Reconocer tareas y temas del proyecto en vivo** comparte títulos
  breves de tareas abiertas y temas para reconocer referencias. Halo filtra
  los términos exclusivos de ese resumen antes de buscar en la web.
- **Consolidar memoria y título con IA al finalizar** envía la
  transcripción final, tareas abiertas y datos del proyecto al guardar una
  reunión no privada. Es una consulta adicional fuera del cupo en vivo.
  Here revisa las citas y comprueba qué tarea se completó antes de cerrarla.
  La misma consulta propone un título en español y respeta tu título manual.

Al guardar las preferencias, se desactivan dos permisos anteriores.
Halo deja de actualizar la memoria en vivo con IA y de enviar frases
de la reunión al consultar pendientes.

With **Asistente inteligente (OpenAI)**, Halo can use one query to
evaluate unresolved speech. It may include your city, enabled categories,
web permission, recent public card summaries and flags indicating whether
the project has tasks, decisions or prices. Project recall runs locally.

A follow-up web search requires **Búsqueda en internet**, the
matching topic and another available query unless Halo can reuse a
verified result from the last ten minutes. Halo checks sources before showing a
web answer. To shorten a long answer, Halo may make one additional AI
request without repeating the search. It stays quiet if a general
question goes unanswered or the reply just repeats it.

With **Búsqueda en internet** and **Búsquedas y conceptos** enabled, try
“No sé cuál es la distancia entre Salto y Paysandú.” Halo can look up
the road distance without a wake word. You can also
try “Habría que saber cuál es la composición del agua.” Halo favors a
short result for a single fact and keeps numbered lists intact.

With web access and **Clima** enabled, set your city and say “No sé si
va a llover hoy.” Halo looks up rain for that city and period. If the
forecast only gives temperature or cloud cover, Halo says it could
not confirm rain.

En **Fuentes**, distinguí las páginas citadas de las que la búsqueda
solo consultó. Estas últimas pueden acompañar respuestas generales sin
respaldar cada detalle. Halo exige cita directa para orientación médica,
laboral, legal o financiera. Para novedades y lanzamientos, probá preguntar
qué versión salió y cuándo.

To try project recall, use a test project with the agreement “Decidimos
que la instalación es el jueves.” Ask “¿Cuándo es la instalación?” in
a later recording. Halo can quote the agreement locally and link to its
meeting. For a price comparison, try “Bueno, ahora la impresora está a
doscientos pesos” after a different price for the same item and currency.

Open **Logs** to check the KPI strip for quota use, latency, tokens and
estimated token cost. **Sesión actual (memoria)** pairs speech fragments
with Halo's decisions. This trace stays in memory. **Abrir carpeta** opens
the event logs, which omit audio, transcripts, questions and answers.
Only Here Dev includes **Tiempos (pipeline)**. It shows the time from
partial to confirmed speech separately from Halo's total response time.
The `pipeline_timing` event records durations without speech excerpts.

#### Library selection in Here Dev

En **Biblioteca**, alterná **Ocultar lista** y **Mostrar lista** para
ampliar la lectura. Los hablantes aparecen por defecto cuando hay
diarización. En reuniones de varios bloques, **Hablante A · Bloque 2**
identifica al hablante dentro de ese bloque. Abrí **Aportaciones de Halo**
y elegí una tarjeta con marca `MM:SS` para saltar al punto del audio
guardado. **Reconoció: «…»** muestra la frase que activó la tarjeta cuando
supera el filtro de privacidad. Las reuniones con marcas privadas excluyen
estas aportaciones.

In **Biblioteca**, return to **Reuniones** and select meeting rows with
Ctrl-click or Shift-click. Right-click a selected row to keep the selection.
Right-clicking another meeting selects only that row. The menu is unavailable
on transcript search hits and while reading a meeting.

| Action | Result |
| --- | --- |
| **Exportar ZIP…** | Save a [portable package](#portable-meetings). Clear **Incluir audio** to omit WAV files. |
| **Exportar Markdown por separado…** | Choose a folder for one numbered `.md` file per meeting. Existing files stay untouched. |
| **Juntar en un Markdown…** | Select at least two meetings to save one document. Original recordings stay separate and unchanged. |
| **Eliminar selección…** | Review the selected recordings and confirm once. **Cancelar** is the default. [Managed deletion](#manage-the-library) applies to each meeting. |

Both Markdown options follow the order shown in the list. Choose a
destination outside the managed library.

### Integrated Windows Preview

The Preview features are now in `main`. Use `here-gui` or the Windows
build for recording. `here-gui-preview` remains a simulator.
Before upgrading an existing catalog to schema v4, Here automatically saves
a verified SQLite copy in `<data_dir>\backups`. It covers the catalog only.
Older builds may refuse to open v4. Keep your original audio separately.

1. In **Captura**, start in **General** or choose **+ Proyecto**. The project
   keeps its source and mode. **Solo grabar** is the initial choice. For
   **Local**, set the Windows environment variables `HERE_WHISPER_CLI` and
   `HERE_WHISPER_MODEL` to absolute local paths to a trusted whisper.cpp
   executable and compatible model before launch. Here downloads neither.
2. **Al finalizar**, **Por intervalos** y **Tiempo real** envían audio a
   OpenAI y pueden incluir términos del glosario. En Here Dev, ajustá el
   intervalo de 15 a 900 segundos. El selector muestra el valor completo
   sin recortar los dígitos. **Tiempo real** usa dos vías que pueden
   generar cargos. `gpt-live-transcribe` recibe el micrófono y el audio del
   sistema por separado. El texto provisional puede cambiar mientras hablás.
   Halo usa las frases confirmadas. Por defecto, `gpt-4o-transcribe-diarize`
   identifica hablantes en el texto guardado.
   Los límites de gasto del proyecto usan estimaciones y excluyen los
   reintentos y las consultas del asistente.
3. To try Halo cards, select **Tiempo real** or **Por intervalos** and
   enable **Asistencia** from **Captura** or Halo's right-click menu.
   It starts disabled per project. Try “Che, Here, calculá 19 + 23” or
   “¿Cuánto es 19 + 23?” during recording. Start with **Here** alone or
   after **Che**, **Hola**, **Hey** or **Ey**. Replace **Here** with the name
   you saved. Other cues in confirmed text can still trigger cards.
   OpenAI suggestions and web searches are separate opt-ins. Once enabled,
   they can automatically send detected questions or topics and incur charges.
   Web searches can include your configured city or region.
4. Use **Destacar** during capture. Open **Biblioteca** for **Recortes**
   and **Memoria**. Saved private ranges are excluded from clip export and
   transcription in the player. They leave the original and prior sends intact.
   Halo skips the entire marked meeting when looking up project context.

See [recording modes](docs/development/HERE_RECORDING.md),
[projects](docs/development/HERE_PROJECTS.md) and
[assistant controls](docs/development/HERE_ASSISTANT.md) for details.

### Record from the desktop

1. In **Captura**, choose **Micrófono y sistema** (default), **Solo micrófono**
   or **Solo sistema**. Recordings started from **Biblioteca** or the tray
   use the selected source.
2. Check the destination and select **Iniciar**. The bars show
   the incoming level. The clock stops during pauses.
3. Choose **Solo indicador** to leave just Halo on screen. Drag the ring to move
   it or right-click to pause, resume or select **Detener y guardar**.
   Click it to reopen the window, or press Enter or Space when it has focus.

Confirming **Cancelar grabación** discards the recording.
**Cancelar procesamiento** keeps the audio. In **Captura**, choose
**Reintentar procesamiento** to retry the current recoverable session.
For an earlier session, open **Biblioteca**, select it under
**Sesiones recuperables** and choose **Reintentar**. If the retry fails, the error
appears there and the session stays selected.

### Customize Halo

In **Captura**, open **Personalizar Halo** before or during recording.
Pick a swatch or select the color code to choose any color. Adjust
**Transparencia** from 0% to 85% and check the simulated preview on
light and dark backgrounds. **Aplicar** saves both settings together.
Changes in `here-gui-preview` last only until you close the preview.

Halo keeps your previous color. If you changed transparency, reset it
to **12%** and select **Aplicar** before downgrading. This removes the
extra setting that older builds with strict settings validation reject.

## Configuration

For an installed application, place configuration in
`%LOCALAPPDATA%\here\.env`, or select one file explicitly with `HERE_ENV_FILE`.
For ordinary source launches, `.env.example` may be copied to a repository
`.env`. [Here Dev](#here-dev-on-windows) uses its own profile.
An API key is required for cloud transcription and for questions or extraction in provider mode.

```env
OPENAI_API_KEY=sk-...
```

The example file also contains optional settings for output directories,
transcription models, and transcript cleanup.
`HERE_DATA_DIR` overrides the user data root; sessions default to its `sessions`
directory. Frozen builds do not read a development `.env`. `HERE_SETTINGS_FILE`
optionally selects an INI file for presentation preferences, including isolated
portable/test launches; ordinary launches retain the existing per-user preferences.

### Settings

The desktop app opens without an OpenAI key. On first run, **Continuar**
dismisses the page that shows the effective library and sessions folders and
whether a credential is available. The page explains which actions use the
network. Starting a cloud recording can send audio to OpenAI during capture.
Cloud transcription and retries also send audio. Optional cloud cleanup sends
the transcript to OpenAI even when local intelligence is selected. Questions
and extractions send text only in provider mode. Library browsing, recovery
inspection and local intelligence work without a credential.

Here stores non-secret preferences in the fixed per-user file
`%LOCALAPPDATA%\here\settings.json`. It imports the existing accent preference
on first run. `HERE_SETTINGS_FILE` remains the legacy INI selector. A nonempty
`HERE_DATA_DIR` overrides the saved library path. A null saved path uses the
per-user default. Sessions default to `<data_dir>\sessions` and can be set
with `TRANSCRIPTIONS_DIR`. Process variables take precedence over the selected
dotenv file, and supported preferences supply defaults when those sources omit
the setting.

`HERE_ENV_FILE` selects the dotenv file explicitly. With implicit selection,
the library's `.env` is used when present, with a repository-root fallback for
source development. Moving a library preserves its established implicit user
source. If a development move used only the repository fallback, the first
installed launch looks for the user `.env`. If that file is absent, no
credential comes from implicit dotenv lookup. `HERE_ENV_FILE` keeps priority
and can explicitly select the repository file. The move leaves credentials
in their original location. An unreadable preferences file is preserved and
reported. A valid explicit library override can continue with safe defaults.

Installed Here uses the user `.env` for older development settings that
recorded only the path to a dotenv file without verifiable provenance.
You can choose that file explicitly
with `HERE_ENV_FILE`. Startup leaves the saved reference intact and does
not inspect the old library.

### Manage the library

Open **Ajustes** and choose **Mover biblioteca…** to pick a new library folder.
Finish active work first. Here warns about network (UNC) paths and known
Windows or OneDrive sync locations. An explicit `HERE_DATA_DIR` that overrides
the new location blocks the move. Here copies and verifies the managed library, then
updates the fixed preferences file. A failure or cancellation before activation
keeps the original library selected. On success, Here closes so you can reopen
on the new location. It retains the old copy. Explicit external session folders
and import origins stay in place.

**Uso de disco** reports the active catalog, managed audio and backup sizes.
Retention is indefinite with manual deletion. Open one meeting in
**Biblioteca** and choose **Eliminar**. Only the open meeting is affected,
even if other rows are selected. Check the title before confirming.
**Cancelar** is the default. You can also select a meeting in **Ajustes**
and use **Eliminar reunión…**.

Here removes the selected meeting from the active library and each
retained managed copy whose identity and ownership it can verify. This includes
the original audio and transcript Here created in `sessions` when Here can
verify that they belong to the meeting. If Here cannot verify a native copy
or finish cleaning it up, the copy is reported as pending. The meeting stays
hidden. Retry in **Ajustes** under **Eliminar reunión…**. Imported originals,
unrelated meetings and external data stay in place.

To clear the library, confirm **Borrar mis datos…** in **Ajustes**. Here clears
managed data in the active library and each retained copy it can verify.
Credentials, external files and imported originals stay in place. Review
the result for any copy that still needs verification or cleanup.

Logs in `<data_dir>\logs` retain up to three files of at most 10 MiB each.
They contain operational fields such as stages and error types. **Exportar
diagnóstico…** previews the specific files before you choose **Guardar** and
a ZIP destination. The archive includes redacted logs, the active library path,
version information and available device names. Session files, credentials and
dotenv files stay out of the archive.

## Usage

```powershell
record
record alt
record mic
record mic alt
record os
record os alt
here trans path\to\audio.wav
here-gui
```

- `record` captures microphone and system audio together.
- `record mic` captures microphone audio only.
- `record os` captures system audio only.
- `alt` uses the configured alternative transcription model.
- `here trans` transcribes an existing audio file.
- `here-gui` opens the Windows application and its live recording overlay.

## Session Artifacts

Each recording creates a timestamped folder inside the configured sessions directory.

```text
sessions/YYYYMMDD_HHMMSS/
  audio.wav
  raw_transcript.txt
  transcript.txt
  transcript.md
  session.json
  chunks.json
  segments.json
```

If transcription fails, the audio and diagnostic metadata remain available so
the session can be retried without recording it again. Failed sessions also
include an `errors.json` file.

Successful live, offline, fallback, file transcription and retry paths preserve
`raw_transcript.txt` with the transcription text before optional cleanup.
`transcript.txt` and `transcript.md` contain the display text, which may be cleaned.
Keeping both lets you inspect the source text when cleanup changes the wording.

An unexpected Windows capture failure also preserves finalized audio and a failed
session for retry. If mixing fails, source WAV copies remain in that session.
Explicit recording cancellation deletes captured audio and creates no session.
Live handoff queues hold at most 256 audio blocks and eight transcription jobs.
Exceeding either budget can trigger cloud transcription of the saved audio.

`segments.json` stores versioned provider evidence: original segment text,
nullable timing/speaker values, and request scope for chunk-local speaker labels.
Text-only responses retain an untimed segment with no inferred speaker.
The optional `timing_source` field distinguishes `provider`, `imported_explicit`
and `absent`; new provider evidence uses `absent` when no valid bound remains.
Contradictory bounds become missing, and a wall-clock pause never shifts a recorded
audio position. Historical segment documents without this field remain readable.
`segments.json` retains overlapping chunk evidence separately from the merged or cleaned
display transcript. `session.json.capture_sources` preserves original device names,
sample rates, channels, and frame counts after mixing.

Application-driven recordings can also include `events.json`, which records
pause/resume and processing lifecycle events without storing raw audio blocks.

## Local catalog

The merged catalog implementation supports cataloging of recordings, file transcriptions
and explicit retries under the configured user data root. It keeps managed copies
and immutable transcript revisions; importing a saved session leaves the original
folder unchanged. Repeated import of the same origin is unchanged. Conflicting
content with the same meeting UUID is rejected; an explicit application retry
creates the next revision while retaining earlier evidence.

These maintenance commands work without a provider key:

```powershell
$result = here memory ingest path\to\saved-session --json | ConvertFrom-Json
here memory show $result.meeting_id --json
here memory reconcile --json
```

`ingest` reports `status`, `meeting_id` and warnings. `show` returns the meeting,
audio assets, revisions and segments; `reconcile` reports local recovery warnings.
The exit codes are 0 for success, 2 for invalid input, 3 for a rejected conflict or
missing meeting, and 4 for an unavailable/corrupt catalog. `--json` keeps the result
machine-readable. Local catalog commands never transcribe or contact the provider.

The data root contains `library.sqlite3`, `meetings/<uuid>/revisions/`, managed
backups and staging material. Keep these together for recovery. Completed revision
receipts and later state snapshots allow reconstruction from managed evidence;
uncertain publications are retained with a warning. Unknown source files are not
imported merely because they share a session folder.

If only catalog publication fails, saved audio and text remain usable. The desktop
shows a separate library-pending warning, and later discovery retries local catalog
work without repeating transcription. A failed provider retry keeps the previous
complete revision active. Ordinary application retry still requires an explicit
action and the provider credential.

Before final session metadata is committed, the application seals its local
publication intent against the actual final artifact bytes. Startup publishes
only matching final evidence; an unfinished or changed result stays preserved
with a recovery warning. Malformed managed receipts are retained with warnings
while valid neighboring meetings can rebuild. Accepted cancellation during capture
failure persistence is finalized before the first catalog publication, preserving
the original capture error and audio under the same meeting.

M2 A is merged in PR [#21](https://github.com/srodriguez-lefebre/here/pull/21),
with independent review, all Copilot observations answered and resolved, and
exact-head Windows tests/package checks passing. Final pending markers use
version3, with readers for1/2; receipts retain version2/3 compatibility and DB schema2.
Ordinary precommit callback errors restore prior evidence; the default processor
shares the controller's catalog. Invalid pending markers or unavailable legacy
ownership mappings leave bounded, nonretryable recovery warnings, without reading
audio or guessing identity while ownership is uncertain. Actual owner/path guards
remain strict.

### Catalog maintenance

Local editing of titles and notes preserves stored
transcript revisions. Edits compare the version read before the change so a
concurrent edit produces a conflict. Participants can be linked manually, and
speaker attribution can be changed or removed. Speaker keys belong to a
transcription request and do not identify a person across requests.

These commands use the meeting UUID returned by `memory ingest`.

```powershell
here memory rename $result.meeting_id "Weekly planning" --json
here memory participant $result.meeting_id "Alex" --speaker $speakerKey --json
here memory reconcile --json
here memory reindex --json
here memory delete $result.meeting_id --yes --json
```

Use a speaker key from the meeting's segment data, or omit `--speaker` to link
the participant without assigning a speaker. Reindex rebuilds the local search
index from active complete revisions. Reconcile retries local catalog work.
Both commands run without a provider key.

Deletion requires explicit confirmation. A busy meeting can refuse deletion
before it starts. After deletion has been accepted, a `pending` result means
local cleanup is still outstanding. Reconcile can resume it. A `completed`
result means the managed data and derivatives were removed. Cleanup preserves
unrecognized files and the external folder of an imported session. A minimal
deletion record prevents automatic restoration or reimport of the deleted
meeting. Named runs and their scope are in
[ACCEPTANCE.md](docs/development/ACCEPTANCE.md).

### Library tab

Open **Biblioteca** in `here-gui` to browse saved meetings or search titles
and transcripts. Expand **Filtros** to narrow results by date, status or
participant, or check **Incluir transcripciones parciales**. Collapsing
the filters keeps them active. Use **Limpiar** to reset the search and
filters or **Cargar más** to see more results. Search runs locally without
a provider key. If FTS5 is unavailable, a notice explains the literal search.

Select a meeting and press Enter or choose **Abrir**. You can also click
the row arrow when visible. In wide windows, **Ocultar lista** gives the
transcript more room. Narrow windows do this automatically. **Reuniones**
returns to the list with your filters and selection intact.

The reader shows the original segments with available speaker names and
times. You can edit the title. A conflicting edit reloads the current
version for review. **Copiar** copies the displayed revision, including
speaker labels when available. When reading an older revision, choose
**Abrir revisión actual** to enable **Markdown**, **Extraer** and **Preguntar**.

Open a search hit to read its original transcript segment with the surrounding
context. For a timed segment with available audio, **Reproducir desde mm:ss**
seeks to that point. Press Play to start listening. An untimed segment shows
**Sin marca de tiempo**. The player stops when you switch meetings and its
controls are unavailable while capture is active.

### Meeting commands

Use `here meetings --help` to browse and manage the same local catalog.

```powershell
here meetings list --json
here meetings search "project update" --meeting MEETING_ID --json
here meetings show MEETING_ID --json
here meetings play MEETING_ID --segment SEGMENT_ID
```

The group also offers `rename`, `participant`, `retry`, `import-session`,
`reindex` and `delete`. Deletion requires `--yes`. Exit codes are 0 for success,
2 for invalid input, 3 for missing items or conflicts, 4 for integrity or I/O
failures and 5 for a provider failure during explicit `retry`. Local browsing,
search and playback work without a provider key.

### Portable meetings

In **Biblioteca**, select the meetings you want to move and click
**Exportar**. **Incluir audio** starts checked. Clear it to export
without WAV files. Save the `.here.zip` file outside the managed library. On the
destination machine, open **Biblioteca** and choose **Importar**. The library
shows transfer progress and the import outcome for each meeting. Use
**Cancelar transferencia** to stop the remaining work. Meetings already
committed on import remain in the library.

The CLI accepts a meeting UUID or an unambiguous UUID prefix for each selection.
Audio is included by default. Pass `--no-audio` to omit WAV files and `--json`
on import for a machine-readable report.

```powershell
here meetings export MEETING_ID ANOTHER_MEETING_ID --out .\meetings.here.zip
here meetings export MEETING_ID --out .\transcripts.here.zip --no-audio
here meetings import .\meetings.here.zip --json
```

Packages preserve meeting and revision IDs, revision history, transcript
segments, recorded times, speakers, participants and links to audio assets.
Unknown timing stays unknown. Without WAV files, you can still read the
transcripts and follow citations to their text. A library move preserves that
evidence and the missing-audio status. Playback needs verified WAV bytes.
A package can also include a saved answer or extraction with its citations
when the selection contains all its verified sources, including any context
that the answer did not cite. An included answer carries its original question
when one was recorded.
In **Preguntar**, use **Actualizar historial** and select the saved question
to consult the result. Imported answers stay outside the query cache. After
catalog loss and rebuild, explicitly import the package again to restore
eligible answers whose sources and citations still verify.

Import reports an identical meeting as unchanged. A meeting ID with different
content causes a conflict, preserves the local version and stops new meetings
in that batch before publication. Later local failures or cancellation can
leave earlier meeting commits in place. The import report can show a separate
answer-publication failure or cancellation after meetings were saved. An archive
cannot restore a meeting the destination library has suppressed. Importing a
package without audio leaves any matching local audio intact. Portable ZIPs
are unencrypted and may contain private transcript text, notes, questions and
audio. They carry neither the SQLite catalog nor its backups, credentials,
settings or logs. Deleting an imported meeting can remove its managed library
copy. The source ZIP stays under your control.

The format accepts up to 10,000 entries, 20 GiB uncompressed, a 100:1 compression
ratio per entry, an 8 MiB manifest and 32 MiB of JSON in total, including the
manifest. Export can fail if available disk space is insufficient or the
selection changes before publication.

For a readable document, open one meeting's current revision and click **Markdown**.
Save the `.md` file outside the managed library. It contains the meeting title,
metadata, notes and the active revision's raw transcript, which can be partial.
Use a `.here.zip` file for import.

### Ask and extract with citations

In **Biblioteca**, select one or more meetings and click **Preguntar**. Enter
your question and click **Preguntar** in the new tab. To search across meetings
without a selection, explicitly enable **Toda la biblioteca**. That option
starts off, and reopening **Preguntar** from selected rows resets it to
the selected meetings. For decisions, tasks and blockers from one meeting,
open its detail and choose **Extraer**. With
multiple projects, **Preguntar** stays within the selected project.

Both views use the configured starting mode, which defaults to **Local**.
Local mode uses saved transcripts without a network request or API key.
Local extractions are labeled **Candidato
detectado**. The views report how many fragments and meetings were consulted
and flag truncation. Click a citation to open its source in **Biblioteca**.
With timed evidence and available audio, the player prepares the seek and waits
for you to press Play. Untimed citations show **Sin marca de tiempo**.

Run a provider request explicitly to use OpenAI. Consent is required even
when provider mode is configured. The first time you proceed in an
application session, the app asks you to confirm that it can share your query
and transcript fragments. For a provider request, it sends the question or
extraction request and the bounded evidence text and IDs selected for that
request. Audio, file paths and playback metadata stay local. Provider mode
requires `OPENAI_API_KEY`. If the provider fails or its response cannot be
verified, the view offers **Cambiar a modo local** so you can retry explicitly.

Use **Cancelar** while a request is running. If saving has already reached the
commit decision, the view waits for the saved result or the storage error.
In **Preguntar**, choose **Actualizar historial** to load historical answers.
Open one to inspect its original citations and use **Regenerar** to run the
request against the current library. An insufficient-evidence result is shown
for that request and is never saved or reused.

```powershell
here ask "What did we decide about the rollout?" --meeting MEETING_ID --meeting OTHER_ID
here ask "What rollout risks came up?" --all --mode local --json
here extract MEETING_ID --json
here extract MEETING_ID --mode provider --json
```

`here ask` requires one or more `--meeting` options or explicit `--all`.
`here extract` takes one meeting ID. Both accept an unambiguous UUID prefix,
default to `--mode local` and accept `--mode provider` and `--json`. The JSON
result includes status, a cache-hit flag, coverage, claims, extractions and
citation references with available navigation metadata. Both commands write
answers to stdout in human-readable form by default.

Exit codes are 0 for success, 2 for invalid input, 3 for a missing item or
conflict, 4 for integrity or I/O failures and 5 for provider unavailability or
verification failure. With `--mode provider`, both commands check arguments
and scope, then require the credential before returning any result, even an
otherwise eligible cache hit or an insufficient-evidence result.

## Audio Diagnostics

Windows audio devices can be inspected without using an API key:

```powershell
here devices
here test mic
here test os
```

## Development

Run the test suite from the repository root:

```powershell
uv sync --dev
uv run pytest
```

Qt tests run without a display server:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
uv run pytest tests/test_live_logo_overlay.py tests/test_ui_lifecycle.py
```

The Windows GUI integrates directly through
`here.application.create_default_controller()`; it never launches the CLI as a
subprocess. See the application-contract section in
[ARCHITECTURE.md](ARCHITECTURE.md#application-contract).

See [ARCHITECTURE.md](ARCHITECTURE.md) for an overview of the internal flow and
main modules.
