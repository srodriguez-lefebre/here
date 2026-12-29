# What's new

## Here 0.8.2 · 2026-12-29

**Dispositivos de audio.** Ahora podés recorrer **Captura** con la rueda
del mouse sin cambiar de micrófono ni de salida por accidente. Durante
una grabación, Here cambia de dispositivo solo cuando lo elegís.

**Avisos de silencio.** Cerrar una tarjeta de Halo ya no desactiva los
avisos. Si cerrás el aviso flotante, seguís viendo el de ese canal en
**Captura**. Si lo cerrás en **Captura**, lo silenciás en ambos lugares.
Los avisos se reactivan cuando vuelve el audio, cambiás de dispositivo
o empezás otra grabación.

**Medidores por canal.** Here admite más audio en espera. Si la cola se
llena y la transcripción pasa a procesarse al final, las barras y los
avisos de silencio siguen funcionando para el micrófono y el sistema.

## Here 0.8.1 · 2026-12-28

**Grabación continua en Windows.** En grabaciones largas, una demora
del disco podía hacer que un microcorte generara más silencios al grabar
el micrófono y el audio del sistema juntos. Ahora Here actualiza el
registro de recuperación en segundo plano y agrupa los microcortes por
canal sin perder la duración total. Así puede seguir leyendo el audio
mientras guarda el registro.

Si cancelás, Here comprueba qué archivos temporales pertenecen a la
captura antes de borrarlos y conserva los que otro proceso reemplazó.

## Here 0.8.0 · 2026-12-28

**Asistente del proyecto.** Podés apagar la asistencia y volver a
activarla sin reconfigurarla. En **Ayudas** elegí qué resolver en tu
equipo, cuándo usar OpenAI y si habilitar búsquedas en internet. Hay
cinco niveles de consultas y se conserva tu cupo personalizado. Los
íconos **?** explican cada ajuste. Al activar OpenAI, revisá los tres
permisos que se marcan en **Opciones avanzadas** antes de guardar.

**Micrófono integrado.** Si hablás bajo o empezás a hablar apenas
arranca la grabación, el dictado de **Tiempo real** ajusta la ganancia
y analiza cómo cambian las frecuencias para distinguir tu voz del ruido
de fondo, como el de un ventilador. El medidor de **Captura** hace más
visibles las señales suaves. Estos cambios mantienen intactos el WAV,
los avisos de silencio y la transcripción final con hablantes.

## Here 0.7.0 · 2026-12-25

**Halo V4 escucha en silencio por defecto.** Registra tareas sin mostrar
una tarjeta por cada una y evita separar pendientes por una simple coma.
Da la hora local según el reloj del equipo (`datetime.now()`). Ante una
conversación de fondo, evita sugerencias genéricas, repreguntas y avisos
de error no solicitados.

Con tu permiso, Halo usa los últimos 90 segundos para decidir si queda
una duda pendiente. El evaluador resume su criterio en un campo interno
(`reasoning`) y filtra respuestas directas (`direct_answer`) que solo
repiten la pregunta u ofrecen ayuda. Las cotizaciones y los lugares se
muestran en texto plano. Los filtros protegen mejor los documentos y las
credenciales, incluso si dictás un PIN en varios turnos.

Los tiempos de lectura parten de 4, 6 o 10 segundos. Para tarjetas
proactivas sin agrupar, la pausa mínima es de 0 segundos en **Súper activa**,
45 en **Equilibrada** y 120 en **Discreta**.

**Pronósticos y respuestas web.** Halo acepta más formatos de pronóstico
y conserva hasta 420 caracteres y 65 palabras en respuestas generales.
Para el clima admite 280 caracteres y 45 palabras, o 340 y 55 si pediste
ayuda para decidir algo. Primero intenta acortar el texto localmente.
Si hace falta, puede pedir un único resumen rápido a la IA sin repetir
la búsqueda. Si una respuesta médica, legal, contractual o financiera
no cabe completa, la descarta para preservar sus advertencias.

**Biblioteca.** Cada aportación de Halo muestra **Reconoció: «…»** cuando
se puede conservar la frase que la activó tras filtrar datos sensibles.

**Solo en Here Dev.** En **Logs → Tiempos (pipeline)** podés comparar
promedios por camino y ver cada etapa. STT mide del primer parcial a la
confirmación. El total de Halo empieza al confirmar e incluye espera,
procesamiento local, IA, web, resumen (`Compact`) y cola de interfaz
(`UI`). Solo en desarrollo se guarda el evento `pipeline_timing` con
tiempos numéricos, sin fragmentos de conversación.

## Here 0.6.0

Los proyectos locales reúnen grabaciones, pendientes y preferencias.
En **Biblioteca**, los hablantes aparecen por defecto cuando hay diarización.
Podés ocultar la lista de reuniones y saltar al audio desde la marca
`MM:SS` de cada aportación de Halo.

En **Tiempo real**, `gpt-live-transcribe` procesa el micrófono y el
audio del sistema en canales separados. En paralelo,
`gpt-4o-transcribe-diarize` prepara por intervalos la transcripción
final con hablantes. Ambas vías pueden generar cargos. Podés cambiar de
dispositivo WASAPI sin detener la grabación. Cada canal avisa si queda
en silencio, primero en **Captura** al minuto y también en Halo a los
dos minutos, con mayor énfasis a los tres.

Halo V2 reparte las consultas proactivas durante la hora. En **Súper activa**
puede agrupar hasta siete segundos de charla con tu permiso. Con IA activa
y cupo positivo, las consultas por nombre quedan fuera del límite horario
y pueden generar cargos. Por ejemplo, si elegiste «Javier», probá «Javier,
¿qué pendientes quedan?». Para preguntas de actualidad, Halo usa la fecha
del día, reúne varias fuentes web y distingue las páginas citadas de las
consultadas. Al guardar, la consolidación opcional
con IA revisa pendientes y propone un título en la misma consulta.

## Here Dev on Windows

En **Biblioteca**, ocultá la lista para leer los hablantes por bloque y
saltá al audio desde **Aportaciones de Halo**. Al consolidar la memoria,
la IA también puede proponer un título sin reemplazar el que escribiste.

Halo reparte las intervenciones durante la hora. Con IA y cupo positivo,
llamarlo por su nombre sigue disponible fuera del cupo y puede generar
cargos. **Fuentes** distingue páginas citadas de páginas consultadas.
El primer aviso de silencio queda en **Captura** y llega a Halo a los
dos minutos. El selector de intervalo muestra el valor completo.

Try Python edits from the [Here Dev shortcut](README.md#here-dev-on-windows)
without rebuilding the installer. Choose **Salir** and reopen the shortcut
to load changes. Dev keeps a separate library and permissions. Its **Logs**
panel shows why Halo skipped a card or a lookup failed, without saving the
question or answer in the log.

In **Biblioteca**, right-click a selected meeting to export a ZIP with
optional audio, save numbered Markdown files or combine transcripts in
list order. Originals stay unchanged. **Eliminar selección…** asks once
for the whole selection and defaults to **Cancelar**.

In **Ajustes**, **Guardar y cerrar** saves edited preferences.
**Cancelar** discards unsaved edits.

In **Captura**, one click on **Asistencia** turns help on or off for the
project. A purple check means help is enabled. Choose **Tiempo real** or
**Por intervalos** for live cards. Click the gear to the right of
**Asistencia** for preferences and history. The gear beside the mode
selector opens capture settings. Right-click the ring to change assistance
or open its settings while recording or paused. Click **×** to close a reply.

With web access and the matching category enabled, Halo can pick up on
indirect questions about familiar public topics and distances between
recognized Uruguayan cities. Halo favors short factual answers, keeps
numbered lists intact and skips offers of further help.
With **Preguntas** and **OpenAI para preguntas y sugerencias** enabled,
En **Tiempo real**, Halo recibe texto en vivo mientras Here prepara la
transcripción con hablantes por intervalos. Ambas vías pueden generar cargos.
Podés autorizar por separado el uso de títulos y temas del proyecto en vivo
y la revisión con IA de tareas al guardar.

Si cambiás de auriculares, elegí la nueva salida desde **Captura** o Halo
sin detener la grabación. Cada canal avisa por separado al minuto de
silencio. El aviso crece a los dos y tres minutos y permite cambiar de equipo.

Try **Súper activa** for more proactive help. Opt into 90 seconds
of recent speech so Halo can follow a change like “¿Y mañana?”. Check query
usage and review each decision in the memory-only session view in **Logs**.

Try “No sé si va a llover hoy” with **Clima**, web access and a city set.
Halo looks for rain in the requested period and keeps the forecast's
timing and probability when available. For routine weather and dining
suggestions without a direct citation, **Fuentes** lists up to eight
pages the search consulted. Direct citations still open from the
answer. Halo rejects invalid citations and web answers without sources.

Ask “¿Qué tarea nos queda?” to see current tasks alongside earlier open
items from this project, grouped by meeting or local context file.
Halo tracks task changes, decisions, budgets, dates, owners and commitments
locally. Try “¿Qué decidimos?” or “¿Quién se encarga de la entrega?”
Saving triggers a local review of the full transcript.

**Actualizar la memoria en vivo con IA** is off by default. When enabled,
it can send OpenAI up to six confirmed sentences per batch for changes
Halo could not interpret locally. It shares the hourly query limit with
other lookups. **Usar frases de esta reunión al consultar pendientes**
remains a separate [project preference](README.md#here-dev-on-windows).

Replies now open toward the center of the screen so Halo stays where
you placed it. In **Preferencias**, set the hourly limit and choose **Corto**,
**Medio** or **Largo** for **Tiempo de lectura**. Longer messages stay
visible longer automatically. Lists keep their line breaks. Click underlined
words to check a source or the rest of the message to rate the reply.
The thumbs fold away after you vote.

Halo has a thicker rim and more visible ripples while you speak. It can
recall an agreed date or amount and compare prices after common Spanish
lead-ins. Automatic titles favor recurring topics near the start of the
meeting, even after a sound check. Manual titles keep priority.

Choosing **Yes** in the cancellation dialog works again from **Captura**
and Halo. **Cancel** remains the default. Cancelling a recording discards
the captured audio. Cancelling processing keeps the audio for a retry.

En **Tiempo real**, el dictado procesa por separado el micrófono y el
audio del sistema. Podés ver las palabras mientras hablás, incluso si
el otro canal sigue transcribiendo. **Logs** muestra las reconexiones
y los errores de turno.

## Windows test build · 0.5.0

Keep meetings together in a project and use **Destacar** to return to a
moment in **Biblioteca**. Start with **Solo grabar** or choose when to
transcribe. For calculations and reminders alongside Halo, enable
**Asistencia** with **Tiempo real** or **Por intervalos**. See the
[Preview guide](README.md#integrated-windows-preview) for local setup,
optional online requests and the catalog upgrade.

## Desktop redesign (in development)

Choose your sources in **Captura** and select **Iniciar**. Select
**Solo indicador** to keep just Halo on screen. The ring ripples with
sound, shows two bars on pause and turns into a spiral during processing.
Right-click it to pause, resume or save. Open **Personalizar Halo** to preview its
color and transparency against light and dark backgrounds.

Find **Sesiones recuperables** in **Biblioteca** alongside saved meetings.
Open a meeting with Enter, hide the list for more reading space and use
**Copiar** to copy the transcript revision on screen. **Reuniones** returns
you to the same selection and filters.

Use **Eliminar** in a meeting's detail to remove just that meeting. The
confirmation defaults to **Cancelar**. Here removes verified originals it
manages and preserves external originals. Retry pending cleanup in **Ajustes**.

## Windows recording reliability

When Windows temporarily blocks an update to the recovery journal, Here keeps
writing audio and saves the latest progress once the lock clears. If the file
stays locked through the final retries, Here reports the save failure.

## M5 (in development) — Take your meeting library with you

Export selected meetings to a verified `.here.zip` and import them into
another library. The package preserves meeting and revision identities,
transcripts, citation timing, and optional audio. Saved answers travel
with their original questions and citations when all their sources are
included, so you can trace an imported answer back to the meeting evidence.

Use **Ajustes** to move your library, inspect disk use, or confirm deletion
across copies Here can verify. Here can stay reachable in the Windows tray
and keeps your recording available through the overlay. Check the installed
version and build details in **Acerca de**. The Windows installer provides
the per-user update path, and uninstalling preserves your library.

## 0.5.0 — Ask your meeting library and follow the evidence

Use **Preguntar** in **Biblioteca** to ask about selected meetings or
explicitly search the whole library. Choose **Extraer** in a meeting detail
to find decisions, tasks and blockers. Both views start in local mode. Each
citation opens its original transcript segment, with playback available
when the segment has a timestamp and audio.

Use `here ask` and `here extract` for the same workflows in the terminal.
Provider mode is explicit and shares the request and selected transcript
fragments. Saved answers can be reopened as historical after their source
revisions change.

## 0.4.0 — Find a meeting and return to the original moment

Open **Biblioteca** to find a saved meeting by title or transcript and filter
by date, status or participant. Open a result to read the original segment and
its surrounding context. If the segment has a timestamp and audio is available,
jump to that point and press Play to listen. You can also correct a meeting's
title in its detail view.

Use `here meetings` to list, search, inspect and manage saved meetings from
the terminal. Local browsing, search and playback work without a provider key.

## 0.3.0 — Local catalog and lifecycle

Give saved meetings a useful title and link
participants to the speaker labels in a transcript. You can correct an
attribution while keeping the original transcript and audio available for
reference.

Local reconciliation resumes interrupted catalog work. Confirmed deletion
removes the managed meeting and its derivatives while preserving the original
folder of an imported session. If cleanup needs another attempt, the result
reports that it is pending.

Recordings, file transcriptions and explicit retries preserve raw text, segment
timing provenance and revision-specific audio alongside the display transcript.
Startup resumes local publication when evidence matches, so recovering a saved
result needs no transcription request. Evidence is recorded in
[ACCEPTANCE.md](docs/development/ACCEPTANCE.md).

## 0.2.0 — Windows M1 delivery

- Production Qt desktop and recording overlay share the application controller.
- Local settings, saved audio and owned recovery remain usable without a provider
  key; transcription requests require the key explicitly.
- Windows delivery includes a windowed GUI, console CLI/helper companion and
  per-user installer. Reinstall/uninstall preserves user data; active applications
  prevent replacement, and installation does not enable startup or recording.
- Locked build tools, actual frozen startup/helper checks, installer lifecycle,
  complete namespaced notices, native inventory and SHA-256 artifacts are provided.

The user excluded the two-hour capture/resource and long generated-audio/provider
acceptance runs. Existing short hardware/provider observations retain their actual
source/version limits. M2–M5 are not implemented by this delivery.
