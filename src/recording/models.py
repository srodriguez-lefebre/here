from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from here.output.ownership import _job

if TYPE_CHECKING:
    from here.recording.journal import CaptureJournal


@dataclass(slots=True)
class RecordedAudioSource:
    path: Path
    sample_rate: int
    channels: int
    frames: int
    label: str
    device_name: str | None = None

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self.frames / self.sample_rate


@dataclass(slots=True)
class RecordingSession:
    sources: list[RecordedAudioSource]
    journal: "CaptureJournal | None" = None
    meeting_id: str | None = None

    @property
    def duration_seconds(self) -> float:
        return max((source.duration_seconds for source in self.sources), default=0.0)

    def cleanup(self) -> None:
        if self.journal is not None:
            self.journal.discard()
            return
        for source in self.sources:
            source.path.unlink(missing_ok=True)


class CaptureFailed(RuntimeError):
    """Capture stopped unexpectedly with finalized, recoverable source material."""

    def __init__(self, session: RecordingSession, cause: BaseException) -> None:
        super().__init__(f"Audio capture failed: {cause}")
        self.session = session
        self.cause = cause
        self.__cause__ = cause
        self._startup_owner: (
            tuple[CaptureFailed, RecordingSession, CaptureJournal, ExitStack] | None
        )
        self._startup_owner = None

    def _retain_startup_owner(self, owner: "CaptureJournal", scope: ExitStack) -> None:
        self._startup_owner = (self, self.session, owner, scope)

    def _take_startup_identity(self, root: Path) -> str | None:
        proof, self._startup_owner = self._startup_owner, None
        if proof is None:
            return None
        failure, session, owner, scope = proof
        if failure is not self or session is not self.session or _job.get() is not scope:
            return None
        try:
            return owner._startup_identity(root, session)
        except (OSError, ValueError, RuntimeError):
            return None
