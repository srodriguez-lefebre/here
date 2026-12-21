"""Single adapter boundary between Qt and :mod:`here.application`.

Widgets import application vocabulary only from this module. Keeping command
translation here prevents the visual layer from depending on capture,
transcription, persistence, or concrete controller implementations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from inspect import signature
from pathlib import Path
from threading import Event, Lock
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from here.application import (
    ApplicationController,
    ApplicationEvent,
    ApplicationSnapshot,
    ApplicationState,
    AudioLevel,
    EventKind,
    EventListener,
    HereApplicationController,
    SourceMode,
    StartRequest,
    Unsubscribe,
)
from here.application.composition import RootAdmission
from here.application.diagnostics import AudioDiagnosticsService
from here.application.library_usage import LibraryUsage, describe_library_usage
from here.application.migration import (
    MigrateDataRoot,
    MigrationProgress,
    MigrationResult,
    delete_relocated_meeting,
)
from here.application.processing import offline_recovery
from here.application.recovery import RecoveryService
from here.config.preferences import PreferencesService
from here.config.settings import require_provider_key, settings_operation
from here.intelligence.models import Coverage, ExtractionRequest, QuestionRequest
from here.intelligence.store import ProductCancellation, ProductIntelligence, ProductResult
from here.memory.database import LibraryError, open_library
from here.memory.models import (
    Citation,
    CitationTarget,
    MeetingDetail,
    MeetingPage,
    MeetingPatch,
    MeetingQuery,
    Participant,
    ReindexReport,
    SearchPage,
    SearchQuery,
    SettingsDeletionResult,
)
from here.memory.portability import (
    ExportResult,
    ImportReport,
    MarkdownExportResult,
    PortabilityService,
)
from here.memory.projects import ProjectStore, is_private
from here.memory.search import SearchService
from here.memory.service import MemoryService
from here.recording.control import OpenedSource
from here.recording.diagnostics import AudioDeviceInfo

if TYPE_CHECKING:
    from here.application.migration import LibraryDeletionResult
    from here.intelligence.store import ProductPresentation


class _MemoryBackend(Protocol):
    def resolve_citation(self, citation: Citation) -> CitationTarget: ...

    def get_meeting(self, meeting_id: str) -> MeetingDetail: ...

    def list_participants(self, meeting_id: str | None = None) -> tuple[Participant, ...]: ...

    def update_meeting(
        self, meeting_id: str, patch: MeetingPatch, expected_version: int
    ) -> MeetingDetail: ...


class _QueryBackend(Protocol):
    def list_meetings(self, query: MeetingQuery) -> MeetingPage: ...

    def search(self, query: SearchQuery) -> SearchPage | MeetingPage: ...


class _PortabilityBackend(Protocol):
    def export(
        self,
        ids: tuple[str, ...],
        destination: Path,
        include_audio: bool,
        progress: Callable[[int], None],
        cancellation: Callable[[], bool],
    ) -> ExportResult: ...

    def export_markdown(
        self, meeting_id: str, destination: Path, cancellation: Callable[[], bool]
    ) -> MarkdownExportResult: ...

    def export_selection_markdown(
        self,
        meeting_ids: tuple[str, ...],
        destination: Path,
        cancellation: Callable[[], bool],
        *,
        combined: bool,
    ) -> MarkdownExportResult: ...

    def import_archive(
        self, source: Path, progress: Callable[[int], None], cancellation: Callable[[], bool]
    ) -> ImportReport: ...


@runtime_checkable
class _MemoryOwner(Protocol):
    @property
    def memory_service(self) -> _MemoryBackend: ...


@runtime_checkable
class _CatalogRoot(Protocol):
    @property
    def data_dir(self) -> Path: ...


@runtime_checkable
class _MaintenanceBackend(Protocol):
    def reindex(self) -> ReindexReport: ...


class VisualController(Protocol):
    """Command names used by the presentation layer."""

    @property
    def snapshot(self) -> ApplicationSnapshot: ...

    @property
    def output_dir(self) -> Path: ...

    @property
    def source_label(self) -> str: ...

    def subscribe(self, listener: EventListener) -> Unsubscribe: ...

    def start_recording(self, source_mode: SourceMode = SourceMode.BOTH) -> None: ...

    def stop_and_process(self) -> None: ...

    def pause_recording(self) -> None: ...

    def resume_recording(self) -> None: ...

    def cancel_recording(self) -> None: ...

    def cancel_processing(self) -> None: ...

    def retry_processing(self) -> None: ...

    def discover_recovery(self): ...

    def retry_candidate(self, candidate): ...

    def available_devices(self) -> tuple[AudioDeviceInfo, ...]: ...

    def switch_device(self, source: str, device_id: int | None) -> tuple[OpenedSource, ...]: ...

    def diagnose(self, source: str, *, device_id: int | None = None): ...

    def resolve_citation(self, citation: Citation) -> CitationTarget: ...

    def list_meetings(self, query: MeetingQuery) -> MeetingPage: ...

    def search(self, query: SearchQuery) -> SearchPage | MeetingPage: ...

    def get_meeting(self, meeting_id: str) -> MeetingDetail: ...

    def list_participants(self, meeting_id: str | None = None) -> tuple[Participant, ...]: ...

    def update_meeting(self, meeting_id: str, patch: MeetingPatch, expected_version: int): ...

    def export_meetings(
        self,
        ids: tuple[str, ...],
        destination: Path,
        include_audio: bool,
        progress: Callable[[int], None],
        cancellation: Callable[[], bool],
    ) -> ExportResult: ...

    def export_meeting_markdown(
        self, meeting_id: str, destination: Path, cancellation: Callable[[], bool]
    ) -> MarkdownExportResult: ...

    def export_selection_markdown(
        self,
        meeting_ids: tuple[str, ...],
        destination: Path,
        cancellation: Callable[[], bool],
        *,
        combined: bool,
    ) -> MarkdownExportResult: ...

    def import_meetings(
        self, source: Path, progress: Callable[[int], None], cancellation: Callable[[], bool]
    ) -> ImportReport: ...


class ApplicationUiAdapter:
    """Translate visual intent into the stable application-core contract."""

    def __init__(
        self,
        controller: ApplicationController,
        output_dir: Path,
        *,
        diagnostics_service=None,
        recovery_service=None,
        memory_service: _MemoryBackend | None = None,
        search_service: _QueryBackend | None = None,
        active_root: Path | None = None,
        portability_service: _PortabilityBackend | None = None,
    ) -> None:
        self._controller = controller
        self._output_dir = output_dir
        self.capture_options: Callable[[], dict] = dict
        self._active_root = active_root
        self.projects: ProjectStore | None = None
        self.project_scope: str | None = None
        self._launch_lock = Lock()
        self._diagnostics = (
            diagnostics_service
            or getattr(controller, "diagnostics_service", None)
            or AudioDiagnosticsService()
        )
        if recovery_service is None:
            recovery_memory = memory_service
            if recovery_memory is None and isinstance(controller, HereApplicationController):
                recovery_memory = controller.memory_service
            catalog = recovery_memory if isinstance(recovery_memory, MemoryService) else None
            recovery_service = RecoveryService(output_dir, memory_service=catalog)
        self._recovery = recovery_service
        self._memory = memory_service
        self._search = search_service
        self._portability = portability_service
        try:
            backend = self._memory_backend()
        except LibraryError:
            backend = None
        self._product = ProductIntelligence(backend) if isinstance(backend, MemoryService) else None

    @contextmanager
    def _root_work(self, *, gate_timeout: float = 0.25) -> Iterator[None]:
        if self._active_root is None:
            yield
            return
        with RootAdmission().active_work(self._active_root, gate_timeout=gate_timeout):
            yield

    def _launch(self, operation: Callable[[], None], starting_state: ApplicationState) -> None:
        if self._active_root is None:
            operation()
            return

        with self._launch_lock:
            lifetime = ExitStack()
            started = Event()

            def release_after_completion(event: ApplicationEvent) -> None:
                if event.kind is EventKind.STATE_CHANGED and event.state is starting_state:
                    started.set()
                elif event.kind is EventKind.WORKER_COMPLETED and started.is_set():
                    with self._launch_lock:
                        # A previous observer may still be distributing its event.
                        # The current controller snapshot must confirm teardown.
                        if self.snapshot.worker_complete:
                            lifetime.close()

            try:
                lifetime.enter_context(self._root_work())
                lifetime.callback(self.subscribe(release_after_completion))
                operation()
            except BaseException:
                # A thread-start failure after publication can leave a live
                # worker. In that case only completion can release its lease.
                if not started.is_set() or self.snapshot.worker_complete:
                    lifetime.close()
                raise

    def _memory_backend(self) -> _MemoryBackend:
        # The controller's accepted R48 getter preserves injected/custom data roots.
        # Missing handoff is explicit; opening another default-root service is forbidden.
        backend = self._memory
        if backend is not None:
            return backend
        if isinstance(self._controller, _MemoryOwner):
            return self._controller.memory_service
        raise LibraryError("La biblioteca aún no está disponible. Reintentá más tarde.")

    @property
    def intelligence_available(self) -> bool:
        return self._product is not None

    def _intelligence_backend(self) -> ProductIntelligence:
        if self._product is None:
            raise LibraryError("La biblioteca aún no está disponible. Reintentá más tarde.")
        return self._product

    def open_projects(self) -> ProjectStore | None:
        if self._product is not None and self.projects is None:
            self.projects = ProjectStore(self._managed_memory().data_dir, self._root_work)
        return self.projects

    def _check_scope(self, ids: tuple[str, ...]):
        if self.project_scope and self.projects:
            if not ids or not set(ids) <= set(self.projects.ids(self.project_scope)):
                raise LibraryError("Volvé a elegir reuniones del proyecto actual.")

    def _check_sharing(self, ids: tuple[str, ...] | None) -> None:
        store = self.open_projects()
        if store is not None:
            data = store.members()
            if any(is_private(data[mid]) for mid in (data if ids is None else ids) if mid in data):
                raise LibraryError(
                    "Hay fragmentos privados. Exportá un recorte desde el reproductor."
                )

    def ask(
        self,
        request: QuestionRequest,
        cancellation: Event,
        *,
        progress: Callable[[Coverage], None] | None = None,
    ) -> ProductResult:
        with self._root_work():
            self._check_scope(request.meeting_ids)
            if request.mode == "provider":
                self._check_sharing(None if request.whole_library else request.meeting_ids)
            return self._intelligence_backend().ask(request, cancellation, progress=progress)

    def extract(
        self,
        request: ExtractionRequest,
        cancellation: Event,
        *,
        progress: Callable[[Coverage], None] | None = None,
    ) -> ProductResult:
        with self._root_work():
            self._check_scope((request.meeting_id,))
            if request.mode == "provider":
                self._check_sharing((request.meeting_id,))
            return self._intelligence_backend().extract(request, cancellation, progress=progress)

    @staticmethod
    def cancel_request(cancellation: Event) -> bool:
        if isinstance(cancellation, ProductCancellation):
            return cancellation.request_cancel()
        cancellation.set()
        return True

    def present_intelligence(self, result: ProductResult) -> ProductPresentation | None:
        with self._root_work():
            self._check_scope(result.source_meeting_ids)
            return self._intelligence_backend().present(result)

    def get_answer(self, answer_id: str) -> ProductResult | None:
        with self._root_work():
            answer = self._intelligence_backend().get_answer(answer_id)
            if answer is not None:
                self._check_scope(answer.source_meeting_ids)
            return answer

    def history(self) -> tuple[ProductResult, ...]:
        with self._root_work():
            rows = self._intelligence_backend().history()
            if self.projects and self.project_scope:
                members = set(self.projects.ids(self.project_scope))
                return tuple(
                    r for r in rows if r.source_meeting_ids and set(r.source_meeting_ids) <= members
                )
            return rows

    def _query_backend(self) -> _QueryBackend:
        if self._search is not None:
            return self._search
        memory = self._memory_backend()
        if not isinstance(memory, _CatalogRoot):
            raise LibraryError("El backend de consultas de biblioteca aún no está disponible.")
        reindexer = memory.reindex if isinstance(memory, _MaintenanceBackend) else None
        return SearchService(lambda: open_library(memory.data_dir), reindexer=reindexer)

    def list_meetings(self, query: MeetingQuery) -> MeetingPage:
        with self._root_work():
            return self._query_backend().list_meetings(query)

    def _managed_memory(self) -> MemoryService:
        memory = self._memory_backend()
        if not isinstance(memory, MemoryService):
            raise LibraryError("La biblioteca aún no está disponible. Reintentá más tarde.")
        return memory

    def library_disk_usage(self) -> LibraryUsage:
        with self._root_work():
            return describe_library_usage(self._managed_memory())

    def relocation_deletion_state(self) -> tuple[dict[str, int], tuple[str, ...]]:
        with self._root_work():
            memory = self._managed_memory()
            pending = set(memory.pending_native_deletions())
            preferences = PreferencesService().load()
            moves = preferences.retained_moves
            if not moves or moves[-1].destination.path != memory.data_dir:
                return {}, tuple(sorted(pending))
            counts: dict[str, int] = {}
            for move in moves:
                for meeting_id in move.meeting_fingerprints:
                    counts[meeting_id] = counts.get(meeting_id, 0) + 1
            pending.update(preferences.pending_relocated_deletions)
            return counts, tuple(sorted(pending))

    def delete_selected_meeting(self, meeting_id: str) -> SettingsDeletionResult:
        return delete_relocated_meeting(self._managed_memory(), meeting_id)

    def delete_library(self) -> LibraryDeletionResult:
        from here.application.migration import delete_library_data

        # The operation owns exclusive admission and checks the active root.
        return delete_library_data(self._managed_memory())

    def relocate_library(
        self,
        destination: Path,
        progress: Callable[[MigrationProgress], None],
        cancellation: Event,
    ) -> MigrationResult:
        operation = MigrateDataRoot(self._managed_memory(), admission=RootAdmission().relocation)
        return operation.run(destination, progress=progress, cancellation=cancellation)

    def search(self, query: SearchQuery) -> SearchPage | MeetingPage:
        with self._root_work():
            return self._query_backend().search(query)

    def resolve_citation(self, citation: Citation) -> CitationTarget:
        with self._root_work():
            return self._memory_backend().resolve_citation(citation)

    def get_meeting(self, meeting_id: str) -> MeetingDetail:
        with self._root_work():
            return self._memory_backend().get_meeting(meeting_id)

    def list_participants(self, meeting_id: str | None = None) -> tuple[Participant, ...]:
        with self._root_work():
            return self._memory_backend().list_participants(meeting_id)

    def update_meeting(self, meeting_id: str, patch: MeetingPatch, expected_version: int):
        with self._root_work():
            return self._memory_backend().update_meeting(meeting_id, patch, expected_version)

    def _portability_backend(self) -> _PortabilityBackend:
        if self._portability is not None:
            return self._portability
        memory = self._memory_backend()
        if not isinstance(memory, MemoryService):
            raise LibraryError("La portabilidad de la biblioteca aún no está disponible.")
        return PortabilityService(memory)

    def export_meetings(
        self,
        ids: tuple[str, ...],
        destination: Path,
        include_audio: bool,
        progress: Callable[[int], None],
        cancellation: Callable[[], bool],
    ) -> ExportResult:
        with self._root_work():
            self._check_sharing(ids)
            return self._portability_backend().export(
                ids, destination, include_audio, progress, cancellation
            )

    def export_meeting_markdown(
        self, meeting_id: str, destination: Path, cancellation: Callable[[], bool]
    ) -> MarkdownExportResult:
        with self._root_work():
            self._check_sharing((meeting_id,))
            return self._portability_backend().export_markdown(
                meeting_id, destination, cancellation=cancellation
            )

    def export_selection_markdown(
        self,
        meeting_ids: tuple[str, ...],
        destination: Path,
        cancellation: Callable[[], bool],
        *,
        combined: bool,
    ) -> MarkdownExportResult:
        with self._root_work():
            self._check_sharing(meeting_ids)
            return self._portability_backend().export_selection_markdown(
                meeting_ids, destination, cancellation, combined=combined
            )

    def import_meetings(
        self, source: Path, progress: Callable[[int], None], cancellation: Callable[[], bool]
    ) -> ImportReport:
        with self._root_work():
            return self._portability_backend().import_archive(source, progress, cancellation)

    @property
    def snapshot(self) -> ApplicationSnapshot:
        return self._controller.snapshot

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    @property
    def source_label(self) -> str:
        return "Micrófono + audio del sistema"

    def subscribe(self, listener: EventListener) -> Unsubscribe:
        return self._controller.subscribe(listener)

    def start_recording(self, source_mode: SourceMode = SourceMode.BOTH) -> None:
        options = self.capture_options()
        request = StartRequest(
            output_dir=self._output_dir,
            source_mode=source_mode,
            microphone_device_id=options.get("microphone_device_id"),
            system_device_id=options.get("system_device_id"),
            mode=options.get("mode", "live"),
            interval_seconds=options.get("interval_seconds", 300),
            glossary=options.get("glossary", ""),
        )
        self._launch(lambda: self._controller.start(request), ApplicationState.PREPARING)

    def stop_and_process(self) -> None:
        self._controller.stop()

    def pause_recording(self) -> None:
        self._controller.pause()

    def resume_recording(self) -> None:
        self._controller.resume()

    def cancel_recording(self) -> None:
        self._controller.cancel()

    def cancel_processing(self) -> None:
        self._controller.cancel()

    def retry_processing(self) -> None:
        self._launch(
            lambda: self._controller.retry(self.snapshot.session_dir),
            ApplicationState.PROCESSING,
        )

    def discover_recovery(self):
        with self._root_work():
            return self._recovery.discover()

    def retry_candidate(self, candidate):
        self._launch(lambda: self._retry_candidate(candidate), ApplicationState.PROCESSING)

    @settings_operation
    def _retry_candidate(self, candidate):
        if self.snapshot.has_active_work or not self.snapshot.worker_complete:
            raise RuntimeError("Espere a que termine la sesión actual.")
        if not candidate.can_retry:
            raise RuntimeError("Esta sesión no contiene audio recuperable.")
        if isinstance(self._recovery, RecoveryService) and self._recovery.stays_offline(candidate):
            with offline_recovery():
                self._controller.retry(self._recovery.materialize(candidate))
            return
        require_provider_key()
        self._controller.retry(self._recovery.materialize(candidate))

    def available_devices(self) -> tuple[AudioDeviceInfo, ...]:
        avail = getattr(self._diagnostics, "available_devices", None)
        if avail is not None:
            return tuple(avail(during_capture=self.snapshot.has_active_work))
        try:
            return tuple(self._diagnostics.devices())
        except RuntimeError:
            # Legacy diagnostics cannot take the hardware lease during capture.
            if self.snapshot.has_active_work:
                return ()
            raise

    def switch_device(self, source: str, device_id: int | None) -> tuple[OpenedSource, ...]:
        switch = getattr(self._controller, "switch_device", None)
        if switch is None:
            raise RuntimeError("Este modo no permite cambiar el dispositivo en vivo.")
        return tuple(switch(source, device_id))

    def diagnose(self, source: str, *, device_id: int | None = None):
        with self._root_work():
            if self.snapshot.has_active_work or not self.snapshot.worker_complete:
                raise RuntimeError("Espere a que termine la sesión actual.")
            if source == "devices":
                return self._diagnostics.devices()
            test: Callable[..., object] = self._diagnostics.test_signal
            if device_id is not None:
                try:
                    signature(test).bind(source, device_id=device_id)
                except (TypeError, ValueError):
                    pass  # Older diagnostics accept only the source.
                else:
                    return test(source, device_id=device_id)
            return test(source)


__all__ = [
    "ApplicationEvent",
    "ApplicationSnapshot",
    "ApplicationState",
    "ApplicationUiAdapter",
    "AudioLevel",
    "AudioDeviceInfo",
    "OpenedSource",
    "EventKind",
    "SourceMode",
    "VisualController",
]
