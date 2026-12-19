# Library audio and highlights

Open a meeting to see its waveform, measured duration and playback controls.
The player is independent of citation playback. Qt Multimedia is opened only on
playback. A click seeks and a drag selects a range. The jump step is adjustable
in seconds. The reader follows active-revision segments with explicit start and
end times. Gaps and untimed transcripts have no synthesized segment boundaries.

**Recortes** exposes the list of highlights and the selection editor. A mark
stores start and end seconds, name, category, note and a private flag. It has
no audio copy. **Quitar marca** removes the reference, preserving the recording.
A private mark excludes its samples from WAV export and transcription through
the player after saving. Editing the list invalidates the last clip result.
Local playback still plays the original. Marking a range private cannot retract a
previous export or provider request.

**Todo el audio**, **Selección** and **Destacados** choose the operation scope.
Overlapping ranges are merged in chronological order. Private intervals round
outwards to whole frames and are subtracted even when they overlap public
highlights. An empty result is refused. WAV export requires a new file outside
the library. After explicit confirmation, remote transcription sends the retained
audio via the existing offline chunking pipeline. The panel shows an estimated
cost before confirmation and checks the project limit again in the worker.
It records estimated usage on success. This estimate cannot account for charges
incurred during an interrupted provider request. The local option requires the
configured executable and model and calls the optional local engine directly.

Full, uncut transcription publishes a revision through the catalog. An unchanged
WAV is reused by hash. Edited selections instead retain only the last clip text,
extractive summary and original intervals in project metadata. This avoids
mapping timestamps of a concatenated selection onto the original timeline.

## Import and integrity

The picker accepts WAV, FLAC, OGG and MP3. Decoding depends on the bundled
libsndfile codecs and supports up to eight channels. Import converts a local
file to a managed PCM WAV and leaves the source untouched. Import times are
stored without a time zone so unknown capture dates stay unset in the catalog.
The initial import has no transcript text or inferred speaker data. The catalog
model marker is `local-import` and the provider is `none`. Local whisper.cpp
revisions use provider `local`.

For a regular revision the player uses the existing citation audio resolver.
For an audio-only meeting with no revisions it requires exactly one available WAV
asset under that meeting, with validated components, byte count and SHA-256.
Reading, export, import and transcription use background jobs with root admission.
Delayed results are discarded after navigation. A successful import reports
its identity after setting the project selected at dispatch.

## Synthetic checks

`tests/test_clips.py` covers preservation, tampering, frame boundaries, overlap,
revision deduplication, a meeting without a revision, offscreen highlight editing,
project assignment, confirmation, budget, redacted output and clip summary reuse.
Hardware playback, live provider requests and a real whisper.cpp installation
are outside this evidence.
