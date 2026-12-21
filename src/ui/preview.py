"""Interactive, fully synthetic preview of the recording and library UI."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from here.application import ApplicationSnapshot, ApplicationState, StartRequest
from here.recording.diagnostics import AudioDeviceInfo, SignalTestResult
from here.ui.app import HereDesktop, application_instance
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController, FakeLibraryBackend
from PySide6.QtCore import QTimer


@dataclass(frozen=True, slots=True)
class _PreviewDevice(AudioDeviceInfo):
    is_default: bool = False


class _PreviewServices:
    def discover(self) -> list:
        return []

    def devices(self) -> tuple[AudioDeviceInfo, ...]:
        return self.available_devices()

    def available_devices(self, *, during_capture: bool = False) -> tuple[AudioDeviceInfo, ...]:
        return (
            _PreviewDevice("microphone", "Micrófono de ejemplo", 0, 48000, 1, True),
            _PreviewDevice("microphone", "Micrófono USB", 2, 48000, 1),
            _PreviewDevice("system audio", "Salida de ejemplo", 1, 48000, 2, True),
            _PreviewDevice("system audio", "Auriculares", 3, 48000, 2),
        )

    def test_signal(self, source: str, *, device_id: int | None = None) -> SignalTestResult:
        device = next(
            item
            for item in self.devices()
            if item.source == source and (device_id is None or item.index == device_id)
        )
        return SignalTestResult(source, device, 3.0, 0.5, 0.25, True)


class _PreviewCapture(FakeApplicationController):
    """Drive the real event bridge, including the short transitional states."""

    def __init__(self) -> None:
        super().__init__()
        self._phase = 0.0
        self._levels = QTimer()
        self._levels.timeout.connect(self._sample)
        self._transition = QTimer()
        self._transition.setSingleShot(True)
        self._transition.timeout.connect(self._advance)

    def start(self, request: StartRequest) -> None:
        self.last_request = request
        self.set_state(ApplicationState.PREPARING)

    def sync(self, snapshot: ApplicationSnapshot) -> None:
        self._levels.stop()
        self._transition.stop()
        if snapshot.state is ApplicationState.PREPARING:
            self._transition.start(850)
        elif snapshot.state is ApplicationState.RECORDING:
            self._levels.start(80)
        elif snapshot.state is ApplicationState.PROCESSING:
            self._transition.start(1700)

    def _advance(self) -> None:
        if self.snapshot.state is ApplicationState.PREPARING and self.last_request is not None:
            super().start(self.last_request)
        elif self.snapshot.state is ApplicationState.PROCESSING:
            self.complete()

    def _sample(self) -> None:
        self._phase += 0.16
        peak = abs(math.sin(self._phase) * math.sin(3.7 * self._phase)) ** 1.5
        self.set_source_levels(
            {item.label: (peak, peak * 0.7) for item in self.snapshot.opened_sources}
        )


def main() -> int:
    application = application_instance(sys.argv)
    library = FakeLibraryBackend()
    core = _PreviewCapture()
    services = _PreviewServices()
    desktop = HereDesktop(
        application,
        ApplicationUiAdapter(
            core,
            Path("Vista previa") / "Grabaciones",
            recovery_service=services,
            diagnostics_service=services,
            memory_service=library,
            search_service=library,
            portability_service=library,
        ),
    )
    desktop.bridge.snapshotChanged.connect(core.sync)
    desktop.main_window.setWindowTitle("here · Vista previa sintética")
    desktop.main_window.set_preview()
    desktop.show()
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
