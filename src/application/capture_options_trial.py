"""Short user-initiated device check, never published to the catalog."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from here.audio.mix import materialize_normalized_session
from here.recording.isolated import WindowsRecordingHandle
from here.recording.reservation import audio_reservation


def record_trial(mode: str) -> bytes:
    """Return only the temporary mix. Hold the device lease until teardown."""
    audio_reservation.acquire()
    try:
        with TemporaryDirectory(prefix="here-trial-") as folder:
            root = Path(folder)
            handle = WindowsRecordingHandle(mode, sessions_root=root)
            try:
                sleep(10)
                handle.stop()
                session = handle.wait()
                mixed = materialize_normalized_session(session, root)
                return Path(mixed.sources[0].path).read_bytes()
            finally:
                handle.close_ownership()
    finally:
        audio_reservation.release()


def play_trial(audio: bytes) -> None:
    import winsound

    audio_reservation.acquire()
    try:
        winsound.PlaySound(audio, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
    finally:
        audio_reservation.release()
