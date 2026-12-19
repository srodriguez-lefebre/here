# Capture controls and Halo

Home exposes the transcription mode, **Opciones** and **Asistencia**. Recording
adds **Destacar**. The default mode **Solo grabar** requests audio only. The
other remote choices request transcription after stop, during recording in
intervals, or in real time. The interval accepts 30, 60, 120, 300, 600 or a
custom number of seconds from 1 to 86400. The default is 300. **Local** appears
when both HERE_WHISPER_CLI and HERE_WHISPER_MODEL point to files. File presence
does not establish that the program or model works. Here downloads neither.

The widget returns settings to the caller. The capture engine and application
event wiring are integrated separately. Opening Home, editing options and
recording a trial never trigger transcription.

## Recording feedback

The timer measures elapsed time in the observed recording state with a
monotonic clock. Pauses do not count. It requests a single stop at the earlier
of the user timer (1–1440 minutes, zero disables it) or the remaining estimated
budget. The check runs every 250 ms while recording. UI scheduling, engine
latency and provider billing can differ from that estimate.

Home shows free space for the output location or its nearest existing parent,
with a warning below 1 GiB. It refreshes at most once every 30 seconds during
capture. A combined peak of 0.995 or more warns of possible clipping. Peaks
below 0.01 for ten seconds suggest silence. A gap longer than five seconds
suggests missing samples or a possible disconnection. These are indications,
not per-device diagnostics.

Set the time before and after a highlight independently to 5, 15, 30, 60,
300 or a custom number of seconds. Each mark is a reference relative to the
observed start of recording, excluding pauses. The end is clipped at stop.
The actual file can differ slightly from the UI clock. No new audio is saved
for a mark. Use **Destacar** or the Halo context menu when connected. A
tooltip and count acknowledge the mark.

## Local trial and shortcuts

**Grabar prueba de 10 s** starts an explicit ten-second trial of the selected
sources via the isolated Windows helper and the shared device reservation.
A temporary journal and normalized WAV are removed on worker exit, including
normal exception handling. A forced process termination can leave temporary
files. **Escuchar** is a separate explicit action. Closing the dialog releases
the in-memory preview. An already running operation finishes in the background.
Preview mode disables the trial.

Global keyboard shortcuts are opt-in Windows RegisterHotKey bindings. Each
action accepts a single letter or digit with Ctrl or Alt and optionally Shift.
Clear a field to remove the binding. Conflicts appear on Home. Actions toggle
recording, toggle pause, or mark a highlight. No keyboard hook is installed.

## Synthetic evidence

The capture tests use a fake clock, an isolated synthetic WAV, a mock native
registry, and an offscreen Qt application. They exercise timer precedence,
pauses, missing levels, clipping, silence, project changes, optional local
configuration, preview playback consent, highlight bounds and both Halo actions.
The controls and dialog were inspected offscreen with Segoe UI. A real device,
native playback, global desktop dispatch and remote providers remain unverified.
