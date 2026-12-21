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
- `RealtimeTranscriber` alimenta a Halo y al borrador de recuperación por
  WebSocket (`websockets>=15,<17`, PCM mono a 24 kHz). Usa
  `gpt-4o-transcribe`, `language="es"` y el prompt «Español rioplatense.»
  con el glosario. La mezcla divide la suma por dos solo si ambas fuentes
  alcanzan un RMS de 0,001 en la ventana. Si falla esta ruta, los intervalos
  pueden continuar.

Client VAD analyzes 100 ms packets. The RMS noise floor starts at 0.001,
tracks drops faster than rises and stays within 0.0002–0.01. To preserve
plosives, the spike veto requires at least 32 samples, a peak above 10× RMS
and at most 12 samples above 10% of peak magnitude. Otherwise RMS ≥ 0.025
passes immediately. Full packets with AC RMS ≥ 0.002 (`_MIN_SPEECH_RMS`) qualify for coarse
and fine spectral stationarity and 85–3400 Hz voice-band checks.

For quiet dual-source mixes, the concentrated-energy path requires over
70% of voice-band power in the strongest tenth of bins. High-SNR onset requires
AC RMS ≥ max(0.0025, 3.5× floor), over 45% voice-band energy and either
crest factor > 2.6 or moving harmonics across bands. Continuation needs
2.5× floor and over 35% voice-band energy, allowing steady high-crest
vowels with multiple harmonics. The separate motion path requires AC RMS
≥ 0.006 for onset to avoid triggering on faint modulated tones.

Antes de detectar voz, el cliente conserva hasta 300 ms de audio.
El servidor delimita turnos con `semantic_vad` de sensibilidad media.
Si tras 1,5 s de silencio no llegó el cierre del servidor, el cliente
intenta confirmar el turno.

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

In Here Dev, **Conectando con audio** marks the first mixed packet ready
for a new connection. **Conexión lista** includes the time to connect and
validate the session settings. Text may arrive later.

**Falló el modo en vivo** distinguishes a full input queue (`queue_overflow`)
from incomplete audio delivery to transcription (`audio_incomplete`). Both
leave the primary recording intact. **Transcripción al detener** marks the
decision to try the full recording. It does not confirm a successful result
or establish why the live attempt failed.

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
