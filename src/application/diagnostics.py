"""Credential-free, finite diagnostics with an owned isolated hardware backend."""

from here.audio_helper import OwnedHelper
from here.recording.diagnostics import AudioDeviceInfo, SignalTestResult
from here.recording.reservation import audio_reservation


class AudioDiagnosticsService:
    def __init__(self, *, reservation=audio_reservation, helper_factory=OwnedHelper):
        self.reservation = reservation
        self.helper_factory = helper_factory

    def _run(self, action, parameters, timeout):
        self.reservation.acquire()
        try:
            return self.helper_factory(action, parameters).result(timeout)
        finally:
            self.reservation.release()

    def devices(self) -> tuple[AudioDeviceInfo, ...]:
        return tuple(AudioDeviceInfo(**item) for item in self._run("devices", {}, 10))

    def available_devices(self, *, during_capture: bool = False) -> tuple[AudioDeviceInfo, ...]:
        # Only read-only enumeration in a fresh child can bypass the capture reservation.
        if during_capture:
            values = self.helper_factory("devices", {"all": True}).result(10)
        else:
            values = self._run("devices", {"all": True}, 10)
        return tuple(AudioDeviceInfo(**item) for item in values)

    def test_signal(self, source: str, device_id: int | None = None) -> SignalTestResult:
        if source not in {"microphone", "system audio"}:
            raise ValueError("Unknown signal source")
        parameters = {"source": source, "duration_seconds": 3.0}
        if device_id is not None:
            parameters["device_id"] = device_id
        value = self._run("signal", parameters, 12)
        value["device"] = AudioDeviceInfo(**value["device"])
        return SignalTestResult(**value)
