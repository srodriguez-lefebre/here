# Recording and transcription contracts

See the [Windows guide](../../README.md#integrated-windows-preview) for
the desktop controls and [Here Dev](../../README.md#here-dev-on-windows)
for local diagnostics.

## Start and stop

[`StartRequest`](../../src/application/models.py) takes an output directory.
The source can be `microphone`, `system_audio` or `both` (default), independently
of the transcription mode. `interval_seconds` must be an integer from 15 to 900
and defaults to 300. Both `live` and `realtime` use it for archive chunks.

| Mode | During capture | On stop |
| --- | --- | --- |
| `live` (default) | Send overlapping chunks to OpenAI and confirm merged text. | Drain the last chunk and finalize. |
| `realtime` | Enviar en paralelo a la transcripción por intervalos y al canal de Halo. | Cerrar el canal de Halo y completar los intervalos. |
| `deferred` | Save audio locally. | Transcribe the full normalized recording through OpenAI. |
| `audio_only` | Save audio locally. | Publish and catalog the audio as a completed session without a transcript. |
| `local` | Save audio locally. | Run whisper.cpp on the normalized WAV. |

Los modos en la nube requieren `OPENAI_API_KEY`. En **Tiempo real**,
`DualRealtimePipeline` entrega cada bloque a dos transcriptores. Ambas
rutas pueden generar cargos.

- `LiveTranscriptionController` produce la transcripción definitiva y los
  metadatos por intervalos. El modelo predeterminado,
  `gpt-4o-transcribe-diarize`, identifica hablantes.
- `LiveDictationFeed` alimenta a Halo y al borrador de recuperación con
  `gpt-live-transcribe`, idioma `es` y una instrucción de transcripción
  literal en español rioplatense con glosario (600 caracteres en total).
  Usa un WebSocket por fuente, sin mezclar micrófono y sistema. Con ambas
  fuentes, el sistema espera señal audible para abrir su conexión. Solo
  el micrófono aplica ganancia gradual y pide reducción de ruido `near_field`.

El remuestreo continuo produce PCM16 mono a 24 kHz en paquetes de 64 ms.
El cliente delimita los turnos (`turn_detection=null`). Conserva hasta
384 ms previos al inicio y usa umbrales RMS de 0,006 para micrófono y 0,003
para sistema. El cierre normal requiere 11 paquetes de silencio (704 ms).
A partir de 12 s bastan tres paquetes de silencio y a los 18 s el cierre
es obligatorio. Una interrupción de bloques de 650 ms también cierra el turno.

Los parciales se separan por fuente e identificador. Cada conexión ordena
los resultados según los turnos reconocidos por el servidor. Una cola de
128 bloques por fuente descarta el más antiguo al llenarse. Si se pierde
dictado, la transcripción por intervalos sigue a cargo del resultado final.

If archive transcription fails, the processor can send the **entire**
normalized recording to OpenAI after stop, including audio already submitted.
This fallback and retries can incur additional charges. Chunk requests for
prompt-compatible models include up to 600 characters of whitespace-normalized
`glossary` (default empty). Diarization requests omit it.
Long intervals may require multiple bounded uploads. Cancelling stops new
requests but cannot withdraw bytes a provider has already received.
Optional cloud cleanup sends transcript text to OpenAI.

Both offline modes preserve their policy in the capture journal through
interruption and recovery. Neither requires a provider key or runs cloud
cleanup. A completed audio-only session can be explicitly transcribed later.
Local transcription requires absolute paths in `HERE_WHISPER_CLI` and
`HERE_WHISPER_MODEL` to a trusted executable and compatible model. Here
downloads neither. The child reads WAV on stdin with a minimal environment
and writes private temporary JSON. The engine preserves available segment
offsets, limits execution to two hours and accepts up to 16 MiB of JSON.

## Dispositivos y silencio en Here Dev

`list_windows_audio_devices` y `available_devices` enumeran los micrófonos
WASAPI y las salidas con loopback. El proyecto recuerda los nombres.
Un nombre ausente o ambiguo no permite restaurar una selección por índice.
Durante `RECORDING` o `PAUSED`, **Captura** y el menú de Halo permiten
cambiar la fuente activa con `switch_device`. Cada canal limita los cambios
simultáneos y descarta aperturas obsoletas por generación. La apertura y
el cierre se ejecutan fuera del hilo lector. El audio entrante se adapta
a la frecuencia y los canales iniciales del WAV y de `LivePipeline`.

`source_levels` acumula máximos de pico y RMS por fuente en cada ventana
y descarta las muestras viejas. `SilenceMonitor` mide cada canal por separado.
En pausa se congelan los contadores y se ocultan los avisos. Al minuto
aparece un aviso ámbar compacto, a los dos uno rojo mediano y desde los tres
uno rojo intenso grande. `SilenceBanner` en **Captura** y
`SilenceAlertOverlay` sobre Halo permiten cambiar de dispositivo o silenciar
el aviso de ese canal. La superposición se mantiene dentro de la pantalla
sin quitar el foco. Cambiar de dispositivo o detectar señal (pico ≥ 0,006
o RMS ≥ 0,002) reinicia el contador y reactiva los avisos del canal.

## Realtime diagnostics

En **Logs**, **Conectando con audio** indica un intento por fuente y
**Conexión lista** confirma el formato, el modelo y el control local de
turnos. **Error al transcribir un turno** afecta a ese turno. Ante un fallo
transitorio, **Reconectando el audio** indica reintentos con esperas de
0,5, 1, 2 y luego 5 s. La conexión se renueva entre turnos tras 45 minutos.

**Falló el modo en vivo** puede indicar un error de inicio o un canal
deshabilitado por un fallo definitivo. **Transcripción al detener** indica
que se intentará procesar la grabación completa, sin confirmar su éxito.

## Events and recovery

Capture writes each source to disk before forwarding blocks to transcription.
`AUDIO_LEVEL` carries combined peak and RMS measurements. Qt forwards the
peak through `audioLevelChanged(float)`. `TRANSCRIPT_UPDATED` carries cumulative
`transcript_text` and `transcript_final` through `transcriptChanged(str, bool)`.
Replace the displayed text on each update. A true flag confirms the current
prefix. `STATE_CHANGED` reports session completion separately.

Each nonempty confirmation atomically replaces the same file under the output
directory, `.captures/<UUID>/transcript.partial.txt`. Provisional text stays
in memory. Event logs omit transcript contents. If a write fails,
`details["checkpoint_saved"]` is false and the next confirmation attempts
the complete text again. Capture continues.

On interruption recovery or processing failure, the last saved draft, if
available, becomes `raw_transcript.txt`. A failed retry preserves it. Success
publishes the complete result in `transcript.txt` and replaces the draft with
the full raw transcript. The journal protects against process interruption
without guaranteeing survival of power loss.

## Windows evidence

Level 2 synthetic runs on this branch included 178 passing tests in 51.64 s,
covering provider-free journal recovery. Separate focused runs passed 26/26
Realtime tests and 19/19 local engine tests.
These runs used synthetic audio, a simulated WebSocket and a fake
executable. See [acceptance evidence](ACCEPTANCE.md) for subsequent provider checks and hardware limits.
