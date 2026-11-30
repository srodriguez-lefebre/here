"""Synthetic inputs for M5 C upgrade, preservation, and installed acceptance.

The session layout was checked statically against the source of the selected
original Windows 0.2.0 package (run 37153737648, artifact 11284653479, checkout
81f749a7398ef4b2c10eaed4ec106563b1380bb4). See src/config/settings.py,
src/output/metadata.py, and src/output/session_writer.py in that checkout.

The installed build still needs to be exercised with these files in the real
upgrade, with the pre-upgrade state recorded. All marks are planned inputs.
"""

from __future__ import annotations

# Pass these data to tests.memory_fixtures.make_session. The helper writes the
# BOM transcript, schema-v1 manifests, and small marked WAV. Use an isolated
# profile's default sessions directory and let the upgrade discover the files.
# Use a separate managed root for the installed search/seek/local pass.
SESSION_RELATIVE_DIR = "sessions/20260101_120000"

SEARCH_ONLY_TEXT = "El inventario sintético incluye un sextante de latón."
LOCAL_EVIDENCE_TEXT = "Acordamos revisar el faro de cobre el viernes."
TRANSCRIPT_TEXT = f"{SEARCH_ONLY_TEXT}\n{LOCAL_EVIDENCE_TEXT}"
TIMED_SEGMENTS = (
    {"text": SEARCH_ONLY_TEXT, "start": 0.0, "end": 1.0},
    {"text": LOCAL_EVIDENCE_TEXT, "start": 1.0, "end": 2.0},
)

# Give make_session a fresh list of segment dictionaries. Omit meeting_id so
# discovery owns identity assignment for the legacy seed.
LEGACY_SESSION_KWARGS = {
    "meeting_id": None,
    "transcript_text": TRANSCRIPT_TEXT,
    "segments": TIMED_SEGMENTS,
    "paused_seconds": 0.0,
}

# Both terms are in the first passage; the local question targets the second.
SEARCH_QUERY = "sextante latón"
SEARCH_EXPECTED_PASSAGE = SEARCH_ONLY_TEXT
LOCAL_QUESTION = "¿Cuándo acordamos revisar el faro de cobre?"
LOCAL_EXPECTED_CITATION = {
    "quote": LOCAL_EVIDENCE_TEXT,
    "start_char": 0,
    "end_char": len(LOCAL_EVIDENCE_TEXT),
}
# Existing memory WAV recipe: mono PCM16 at 8 kHz, with distinct amplitudes in
# each second. The citation's seek is to the 1-second boundary (frame 8000).
SEEK_MARK = {"start_ms": 1000, "frame_index": 8000, "peak_pcm16": 2000}

# Separate installed-device case. Use one elapsed-recording clock, quiet
# lead-in/tail, and spaced cues so the two sources can be distinguished.
# Feed the first cue through the microphone from an independent source and
# play the second on the Windows playback endpoint. Times describe the inputs,
# prior to endpoint latency or acoustic bleed.
CAPTURE_DURATION_MS = 6000
CAPTURE_MARKS = (
    {
        "mode": "microphone",
        "source_label": "microphone",
        "start_ms": 1000,
        "duration_ms": 500,
        "frequency_hz": 440,
    },
    {
        "mode": "system_audio",
        "source_label": "system audio",
        "start_ms": 3500,
        "duration_ms": 500,
        "frequency_hz": 880,
    },
)

# Paths are relative to the synthetic data root. Snapshot the actual bytes
# before the upgrade and compare after over-install and preservation uninstall.
# Catalog/schema and any migration backup are recorded separately if observed.
PRESERVATION_CANARIES = {
    "preserve.txt": b"here M5 C synthetic default-root preservation canary v1\n",
}
LEGACY_ARTIFACTS_TO_HASH = (
    "session.json",
    "chunks.json",
    "transcript.txt",
    "transcript.md",
    "segments.json",
    "events.json",
    "audio.wav",
)
