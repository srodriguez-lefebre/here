"""Composition root for the Qt application."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

from here.application import ApplicationController, InvalidApplicationCommand
from here.config.paths import ConfigurationPaths
from here.config.preferences import PreferencesService
from here.memory.database import LibraryError
from here.memory.service import MemoryService
from here.output.ownership import LeaseBusy
from here.ui.assistant_halo import HaloAssistant
from here.ui.assistant_session import AssistantSession
from here.ui.bridge import ApplicationEventBridge, BackgroundJobs, _DeleteAcknowledgement
from here.ui.contract import ApplicationState, ApplicationUiAdapter, EventKind, VisualController
from here.ui.first_run import FirstRunDialog
from here.ui.main_window import MainWindow
from here.ui.overlay import LiveLogoOverlay
from here.ui.playback import PlaybackDetachPending
from here.ui.preferences import VisualPreferences
from here.ui.settings import LibrarySettingsActions, SettingsDialog
from here.ui.silence_alert import SilenceAlertOverlay, SilenceMonitor
from here.ui.tray import DesktopTray
from PySide6.QtCore import QSettings, Qt, QTimer, Slot
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon


class HereDesktop:
    """Own the main window, overlay, and their lifecycle in one process."""

    def __init__(
        self,
        application: QApplication,
        controller: VisualController,
        *,
        settings: QSettings | None = None,
    ) -> None:
        self.application = application
        self.application.setQuitOnLastWindowClosed(False)
        self.controller = controller
        self.jobs = BackgroundJobs()
        self._exit_intent = False
        self._exit_after_library_deletion = False
        self._on_exit_started: Callable[[], None] | None = None
        self._exit_started = False
        self._defer_job_close = False
        self._quit_sent = False
        self._capture_events_pending = False
        self._requests: dict[str, tuple[int, int]] = {}
        self._devices_pending = True
        self._switching: str | None = None
        self._epoch = 0
        self._was_active = controller.snapshot.has_active_work
        self._refresh_pending = False
        self._first_run: FirstRunDialog | None = None
        self._tray: DesktopTray | None = None
        self._close_to_tray = False
        self._settings_dialog: SettingsDialog | None = None
        self.preferences = VisualPreferences(settings)
        self.bridge = ApplicationEventBridge(controller)
        self.main_window = MainWindow(controller, self.preferences, self.jobs)
        self.overlay = LiveLogoOverlay(controller, self.preferences)
        self._has_source_levels: bool | None = None
        self.silence_monitor = SilenceMonitor()
        self.silence_overlay = SilenceAlertOverlay(self.overlay)
        self._silence_timer = QTimer(self.main_window)
        self._silence_timer.setInterval(1000)
        self._silence_timer.timeout.connect(self._update_silence)
        self.bridge.sourceLevelsChanged.connect(self._source_levels)
        for view in (self.main_window, self.overlay, self.silence_overlay):
            view.devicesRefreshRequested.connect(self._refresh_devices)
        self.main_window.deviceSwitchRequested.connect(self._switch_device)
        self.overlay.deviceSwitchRequested.connect(self._switch_device)
        self.silence_overlay.switchRequested.connect(self._switch_device)
        self.silence_overlay.muteRequested.connect(self._dismiss_overlay)
        self.main_window.muteRequested.connect(self._mute_channel)
        self.application.aboutToQuit.connect(self._silence_timer.stop)
        self.application.aboutToQuit.connect(self.silence_overlay.shutdown)
        self.assistant: HaloAssistant | None = None
        self._assistance: AssistantSession | None = None
        self.bridge.transcriptChanged.connect(self.main_window.show_transcript)
        self.overlay.highlightRequested.connect(self.main_window.mark_moment)
        if isinstance(controller, ApplicationUiAdapter):
            controller.capture_options = self.main_window.start_options
            if controller.projects is not None:
                self.assistant = HaloAssistant(
                    self.main_window, self.overlay, controller.projects.root
                )
                self.main_window.halo_contributions = self.assistant.contributions
                if self.main_window.dev_logs is not None:
                    self.main_window.dev_logs.set_telemetry_provider(
                        self.assistant.telemetry_snapshot
                    )
                session = AssistantSession(
                    self.main_window,
                    controller,
                    self.jobs,
                    self.assistant,
                    self.restore_main_window,
                )
                self._assistance = session
                self.main_window.assistantRequested.connect(session.configure)
                self.overlay.assistantRequested.connect(session.configure)
                self.overlay.assistance_active = session.assistance_active
                self.overlay.assistantToggleRequested.connect(session.set_enabled)
                self.bridge.transcriptChanged.connect(session.transcript)
                self.application.aboutToQuit.connect(session.shutdown)
        if self._assistance is None:
            self.main_window.capture.assistant_button.hide()
            self.main_window.capture.assistant_settings_button.hide()

        self.bridge.snapshotChanged.connect(self.main_window.set_snapshot)
        self.bridge.snapshotChanged.connect(self.overlay.set_snapshot)
        self.bridge.audioLevelChanged.connect(self.main_window.set_audio_level)
        self.bridge.audioLevelChanged.connect(self.overlay.set_audio_level)
        self.overlay.restoreRequested.connect(self.restore_main_window)
        self.main_window.compactRequested.connect(self.overlay.focus_for_restore)
        self.overlay.terminalDisplayFinished.connect(self._terminal_display_finished)
        self.main_window.idleCloseRequested.connect(self.request_exit)
        self.main_window.exitRequested.connect(self.request_exit)
        self.main_window.diagnosticsRequested.connect(self._diagnose)
        self.main_window.recoveryRequested.connect(self._recover)
        self.jobs.finished.connect(self._job_finished)
        self.jobs.idleChanged.connect(self._jobs_changed)
        self.jobs.busyChanged.connect(self._jobs_changed)
        self.main_window.library.playback_released.connect(
            self._check_exit, Qt.ConnectionType.QueuedConnection
        )
        self.bridge.snapshotChanged.connect(self._snapshot_changed)
        self.bridge.applicationEvent.connect(self._application_event)
        self.application.aboutToQuit.connect(self._hide_tray)
        self.application.aboutToQuit.connect(self.bridge.close)
        self.application.aboutToQuit.connect(self.main_window.shutdown_intelligence)
        self.application.aboutToQuit.connect(self.jobs.close)
        self.application.aboutToQuit.connect(self.main_window.library.shutdown)
        self._sync_silence(controller.snapshot)
        self._connect_delete_acknowledgement(controller)
        self._discover()

    def _connect_delete_acknowledgement(self, controller: VisualController) -> None:
        if not isinstance(controller, ApplicationUiAdapter):
            return
        try:
            memory = controller._memory_backend()
        except LibraryError:
            return
        if isinstance(memory, MemoryService):
            view = self.main_window.library
            acknowledgement = _DeleteAcknowledgement(
                self.jobs, memory.before_delete, self.main_window.pause_for_delete, view
            )
            view._closing.connect(acknowledgement.close)

    def configure_startup(
        self, paths: ConfigurationPaths, sessions_dir: Path, *, credential_available: bool
    ) -> None:
        self.main_window.add_settings_action(lambda: self._show_settings(paths.data_dir))
        self.preferences.configure_persistence(
            paths.preferences, readable=paths.preferences_error is None
        )
        self.preferences.saveFailed.connect(self._settings_error)
        if paths.preferences_error:
            self._settings_error(paths.preferences_error)
        elif "schema_version" not in paths.preferences.model_fields_set:
            dialog = FirstRunDialog(
                paths.data_dir,
                sessions_dir,
                credential_available=credential_available,
                parent=self.main_window,
            )
            dialog.setModal(True)
            dialog.accepted.connect(self._complete_first_run)
            dialog.rejected.connect(self._complete_first_run_after_close)
            self._first_run = dialog
        if paths.preferences_error is None:
            self._set_close_to_tray(paths.preferences.close_to_tray)

    def _settings_error(self, text: str) -> None:
        self.main_window.statusBar().showMessage(text)

    def _show_settings(self, data_dir: Path) -> None:
        if self._exit_intent or self._settings_dialog is not None:
            return
        library_actions = None
        if isinstance(self.controller, ApplicationUiAdapter):
            library_actions = LibrarySettingsActions(
                prepare_move=self._prepare_library_move,
                move=self.controller.relocate_library,
                usage=self.controller.library_disk_usage,
                list_meetings=self.controller.list_meetings,
                deletion_state=self.controller.relocation_deletion_state,
                delete=self.controller.delete_selected_meeting,
                restart=self.request_exit,
                prepare_delete_library=self._prepare_library_deletion,
                delete_library=self.controller.delete_library,
            )
        dialog = SettingsDialog(
            data_dir,
            self.jobs,
            device_names=lambda: tuple(
                source.device_name for source in self.controller.snapshot.opened_sources
            ),
            parent=self.main_window,
            library_actions=library_actions,
        )
        dialog.finished.connect(self._settings_closed)
        dialog.closeToTraySaved.connect(self._set_close_to_tray)
        dialog.libraryDeletionFinished.connect(self._library_erased)
        self._settings_dialog = dialog
        self._sync_tray_recording_action()
        dialog.open()

    def _library_erased(self) -> None:
        if self._assistance:
            self._assistance.reset_library()
        self.main_window.reset_library()

    def _prepare_library_move(self) -> bool:
        snapshot = self.controller.snapshot
        if (
            self._exit_intent
            or self.jobs.busy
            or snapshot.has_active_work
            or not snapshot.worker_complete
        ):
            return False
        self.main_window.library.close_detail()
        self.main_window.shutdown_intelligence()
        return True

    def _prepare_library_deletion(self) -> bool:
        try:
            return self._prepare_library_move() and self.main_window.library.playback_settled
        except PlaybackDetachPending:
            # A backend still owns the source until its deferred destruction.
            return False

    @Slot()
    def _settings_closed(self) -> None:
        self._settings_dialog = None
        self._sync_tray_recording_action()

    def _complete_first_run_after_close(self) -> None:
        # Wait for Qt's close event to finish so a failed save can reopen the dialog.
        QTimer.singleShot(0, self._complete_first_run)

    def _complete_first_run(self) -> None:
        if self._exit_intent or self._first_run is None:
            return
        try:
            stored = PreferencesService().complete_first_run(self.preferences.accent.name())
        except (OSError, ValueError, LeaseBusy):
            QMessageBox.warning(self.main_window, "Ajustes de Here", "No se pudieron guardar.")
            if self._first_run is not None:
                self._first_run.show()
            return
        self.preferences.configure_persistence(stored, readable=True)
        self._dismiss_first_run()
        self._set_close_to_tray(stored.close_to_tray)

    def _dismiss_first_run(self) -> None:
        if self._first_run is not None:
            self._first_run.deleteLater()
            self._first_run = None

    @Slot(bool)
    def _set_close_to_tray(self, enabled: bool) -> None:
        self._close_to_tray = enabled
        self._sync_tray()

    def _sync_tray(self) -> bool:
        resident = (
            self._close_to_tray
            and not self._exit_intent
            and self._first_run is None
            and QSystemTrayIcon.isSystemTrayAvailable()
        )
        if not resident:
            self._hide_tray()
            return False
        if self._tray is None:
            self._tray = DesktopTray(
                self.main_window,
                restore=self.restore_main_window,
                record=self._start_from_tray,
                quit_app=self.request_exit,
            )
        self._sync_tray_recording_action()
        self._tray.show()
        self.main_window.set_close_to_tray(True)
        return True

    @Slot()
    def _hide_tray(self) -> None:
        self.main_window.set_close_to_tray(False)
        if self._tray is not None:
            self._tray.hide()

    def _can_record_from_tray(self) -> bool:
        snapshot = self.controller.snapshot
        return (
            not self._exit_intent
            and self._settings_dialog is None
            and not self.jobs.busy
            and not snapshot.has_active_work
            and snapshot.worker_complete
        )

    def _sync_tray_recording_action(self) -> None:
        if self._tray is not None:
            self._tray.set_recording_enabled(self._can_record_from_tray())

    def _start_from_tray(self) -> None:
        if self._sync_tray() and self._can_record_from_tray():
            self.main_window.start_new_recording(on_error=self.restore_main_window)

    def show(self, *, minimized: bool = False) -> None:
        resident = self._sync_tray()
        if not minimized or not resident:
            self.main_window.show()
        if self._first_run is not None:
            self._first_run.show()

    @Slot()
    def restore_main_window(self) -> None:
        if self._exit_intent:
            return
        self.main_window.showNormal()
        self.main_window.raise_()
        self.main_window.activateWindow()

    @Slot()
    def _terminal_display_finished(self) -> None:
        if not self.main_window.isVisible() and not self._sync_tray():
            self.request_exit()

    def _submit(self, kind, operation):
        if self._exit_intent or self.jobs.busy:
            return
        request = self.jobs.submit(kind, operation)
        self._requests[kind] = (request, self._epoch)
        self._jobs_changed()

    def _discover(self):
        if self.jobs.busy:
            self._refresh_pending = True
            return
        self._refresh_pending = False
        self._submit("recovery", self.controller.discover_recovery)

    def _refresh_devices(self):
        self._devices_pending = True
        if not self.jobs.busy and not self._exit_intent:
            self._devices_pending = False
            self._submit("devices-list", self.controller.available_devices)

    def _switch_device(self, source, device_id):
        if (
            self._exit_intent
            or self._switching is not None
            or self.controller.snapshot.state
            not in {
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }
        ):
            self.main_window.sync_live_devices()
            return
        self._switching = source
        request = self.jobs.submit(
            "switch-device", lambda: self.controller.switch_device(source, device_id)
        )
        self._requests["switch-device"] = (request, self._epoch)

    def _sync_silence(self, snapshot):
        self.overlay.source_mode = self.main_window._mode
        if snapshot.state not in {ApplicationState.RECORDING, ApplicationState.PAUSED}:
            self._has_source_levels = None
        self.silence_monitor.update(snapshot, self.main_window._mode)
        self.silence_overlay.set_opened_sources(snapshot.opened_sources)
        if snapshot.state is ApplicationState.RECORDING and not self._exit_intent:
            if not self._silence_timer.isActive():
                self._silence_timer.start()
        else:
            self._silence_timer.stop()
        self._show_alerts()

    def _source_levels(self, levels):
        self._has_source_levels = True
        # Tier 1 is visible in Capture even when the floating alert is hidden.
        had_alerts = bool(self.silence_monitor.active_alerts())
        self.silence_monitor.record_levels(levels)
        if had_alerts:
            self._show_alerts()

    def _dismiss_overlay(self, source):
        self.silence_monitor.dismiss_overlay(source)
        self._show_alerts()

    def _mute_channel(self, source):
        self.silence_monitor.mute_channel(source)
        self._show_alerts()

    def _update_silence(self):
        self.silence_monitor.tick()
        self._show_alerts()

    def _show_alerts(self):
        alerts = (
            ()
            if self._exit_intent or self._has_source_levels is False
            else self.silence_monitor.active_alerts()
        )
        self.silence_overlay.set_alerts(alerts)
        self.main_window.set_silence_alerts(alerts)

    def _diagnose(self, source):
        if self.controller.snapshot.has_active_work:
            return
        device_id = None if source == "devices" else self.main_window.selected_device_id(source)
        if device_id is None:
            self._submit("diagnostics", lambda: self.controller.diagnose(source))
        else:
            self._submit(
                "diagnostics", lambda: self.controller.diagnose(source, device_id=device_id)
            )

    def _recover(self, candidate):
        if candidate is not None:
            self._submit("retry", lambda: self.controller.retry_candidate(candidate))

    def _job_finished(self, request, kind, value, error):
        if self._exit_intent:
            return
        if (
            kind in {"library-delete", "settings-delete", "settings-erase-library"}
            and error is None
            and getattr(value, "status", None) in {"completed", "pending"}
        ):
            # Wait for the deletion barrier and catalog refresh before scanning the disk.
            self.main_window.invalidate_recovery()
            self._refresh_pending = True
            return
        source = None
        if kind == "switch-device":
            source, self._switching = self._switching, None
        expected = self._requests.get(kind)
        if expected != (request, self._epoch):
            return
        if kind == "devices-list":
            if error is None:
                self.main_window.set_available_devices(value)
                self.overlay.set_available_devices(value)
                self.silence_overlay.set_available_devices(value)
            else:
                self.main_window.statusBar().showMessage(
                    f"No se pudo actualizar la lista. {error}", 6000
                )
        elif kind == "switch-device":
            if self.controller.snapshot.state not in {
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }:
                return
            if error is not None:
                self.main_window.sync_live_devices()
                self.main_window.statusBar().showMessage(
                    f"No se pudo cambiar el dispositivo. {error}", 8000
                )
            elif source is not None:
                self.silence_monitor.channel_switched(source)
                # A late hardware event may have superseded the job result.
                value = self.controller.snapshot.opened_sources or value
                if self.main_window.snapshot.opened_sources != value:
                    snapshot = replace(self.controller.snapshot, opened_sources=value)
                    self.main_window.set_snapshot(snapshot)
                    self.overlay.set_snapshot(snapshot)
                    self._sync_silence(snapshot)
                else:
                    self._show_alerts()
                self.main_window.statusBar().showMessage("Dispositivo actualizado", 3000)
        elif kind == "diagnostics":
            if not self.controller.snapshot.has_active_work:
                self.main_window.set_diagnostics(value, error)
        elif kind == "recovery":
            self.main_window.set_recovery(value, error)
        elif error:
            self.main_window.set_recovery_error(error)

    def _jobs_changed(self, _busy=None):
        if self._exit_after_library_deletion and not self.jobs.busy:
            self._exit_after_library_deletion = False
            self.request_exit()
            return
        if self._refresh_pending and not self.jobs.busy and not self._exit_intent:
            self._discover()
        if self._devices_pending and not self.jobs.busy:
            self._refresh_devices()
        self.main_window.set_background_busy(self.jobs.busy, exiting=self._exit_intent)
        self._sync_tray_recording_action()
        self._check_exit()

    def _snapshot_changed(self, snapshot):
        self._sync_silence(snapshot)
        active = snapshot.has_active_work
        if active and not self._was_active:
            self._epoch += 1
        self._was_active = active
        self._sync_tray_recording_action()
        self._check_exit()

    def _application_event(self, event):
        # Legacy backends only report a combined meter. It cannot identify a silent source.
        if event.kind is EventKind.AUDIO_LEVEL:
            if (
                self._has_source_levels is None
                and event.audio_level is not None
                and event.audio_level.source == "combined"
                and not event.source_levels
            ):
                self._has_source_levels = False
                self._show_alerts()
            return
        # A queued callback can see a terminal snapshot before the ingestion event.
        # Preserve event order so project assignment outlives a quick exit.
        if event.kind is EventKind.STATE_CHANGED:
            if switched := event.details.get("device_switched"):
                # The helper may finish after the switch job timed out.
                self.silence_monitor.channel_switched(switched)
            if event.state is ApplicationState.PREPARING:
                self._capture_events_pending = True
            elif event.state in {
                ApplicationState.CANCELLED,
                ApplicationState.COMPLETED,
                ApplicationState.FAILED,
            }:
                # Ingestion precedes the ordered terminal event. A failed
                # thread launch has no worker to publish WORKER_COMPLETED.
                self._capture_events_pending = False
                self.main_window.clear_capture()
            elif event.details.get("retry"):
                self.main_window.clear_capture()
        if event.kind is EventKind.WORKER_COMPLETED:
            self._capture_events_pending = False
            self.main_window.clear_capture()
        if event.kind is EventKind.MEMORY_INGESTED:
            meeting_id = event.details.get("meeting_id")
            if isinstance(meeting_id, str) and event.details.get("status") != "rejected":
                self.main_window.memory_ingested(meeting_id)
        if self._exit_intent:
            return
        if self._assistance and event.kind == EventKind.STATE_CHANGED:
            self._assistance.state_changed(event.state)
        if event.kind is EventKind.MEMORY_INGESTED:
            self.main_window.library.invalidate_catalog()
            self.main_window.refresh_intelligence()
        elif event.kind is EventKind.WORKER_COMPLETED:
            self._discover()
        elif event.kind is EventKind.STATE_CHANGED and event.state is ApplicationState.PREPARING:
            # Immutable events retain fast lifecycle transitions even if queued snapshot
            # delivery already sees a terminal state.
            self._epoch += 1

    def on_exit_started(self, callback: Callable[[], None]) -> None:
        self._on_exit_started = callback
        if self._exit_intent:
            callback()

    @Slot()
    def request_exit(self):
        if self._exit_intent:
            return
        if self._settings_dialog is not None and self._settings_dialog.deleting_library:
            # Keep the deletion acknowledgement alive until the worker returns.
            self._exit_after_library_deletion = True
            return
        if self._on_exit_started is not None:
            self._on_exit_started()
        self._exit_intent = True
        self._silence_timer.stop()
        self.silence_overlay.shutdown()
        self._hide_tray()
        self._dismiss_first_run()
        if self._settings_dialog is not None:
            self._settings_dialog.reject()
        self._epoch += 1
        self.main_window.shutdown_intelligence()
        self.main_window.library.shutdown()
        if self._assistance:
            self._assistance.shutdown()
        # Let the final catalog event enqueue its project assignment before closing jobs.
        self._defer_job_close = (
            self._capture_events_pending or self.controller.snapshot.has_active_work
        )
        if not self._defer_job_close:
            self.jobs.close()
        stoppable = {
            ApplicationState.PREPARING,
            ApplicationState.RECORDING,
            ApplicationState.PAUSED,
        }
        self._exit_started = True
        try:
            if self.controller.snapshot.state in stoppable:
                self.controller.stop_and_process()
        except InvalidApplicationCommand:
            # The capture worker can leave a stoppable state before stop takes its lock.
            if self.controller.snapshot.state in stoppable:
                raise
        finally:
            self._jobs_changed()

    def _check_exit(self):
        if not self._exit_started or self._quit_sent:
            return
        snapshot = self.controller.snapshot
        if (
            not self._capture_events_pending
            and not snapshot.has_active_work
            and snapshot.worker_complete
            and not self.jobs.busy
            and self.main_window.library.playback_settled
        ):
            self._quit_sent = True
            if self._defer_job_close:
                self.jobs.close()
            self.bridge.close()
            self.application.quit()


def create_desktop(
    application: QApplication,
    controller: ApplicationController,
    *,
    output_dir: Path,
    settings: QSettings | None = None,
    active_root: Path | None = None,
) -> HereDesktop:
    """Compose a real application controller with the visual adapter."""

    return HereDesktop(
        application,
        ApplicationUiAdapter(controller, output_dir, active_root=active_root),
        settings=settings,
    )


def application_instance(arguments: list[str]) -> QApplication:
    """Return the process QApplication with a precise type for composition roots."""

    existing = QApplication.instance()
    if existing is not None:
        return cast(QApplication, existing)
    return QApplication(arguments)
