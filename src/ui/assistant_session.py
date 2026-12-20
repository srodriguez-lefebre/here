"""Bridge cumulative transcription updates to one project-scoped assistant."""

from __future__ import annotations

import os
import re
import stat
from collections import deque
from collections.abc import Callable
from pathlib import Path

from here import logging_setup
from here.config import paths
from here.intelligence.memory_review import recall
from here.intelligence.memory_review import spoken as _spoken
from here.memory.models import Citation, MeetingStatus
from here.ui.assistant_halo import HaloAssistant
from here.ui.bridge import BackgroundJobs
from here.ui.capture_options import LIVE_MODES, MODES
from here.ui.contract import ApplicationState, ApplicationUiAdapter
from here.ui.main_window import MainWindow
from PySide6.QtCore import QObject, Slot


def _new_text(previous: str, current: str) -> str:
    """Only forward new material, including when overlap edits the previous boundary."""
    if current.startswith(previous):
        return current[len(previous) :].strip()
    old = previous.split()
    new = current.split()
    if not new or len(new) <= len(old):
        return ""
    # In diarized output overlap reconciliation can replace a speaker or punctuation.
    # A shared tail is a safer boundary than replaying the full transcript.
    for size in range(min(12, len(old)), 1, -1):
        marker = old[-size:]
        for end in range(min(len(new), len(old) + 48), max(size - 1, len(old) - 48), -1):
            if new[end - size : end] == marker:
                return " ".join(new[end:])
    return " ".join(new[len(old) :])


def _context_file(relative: object) -> dict[str, str] | None:
    """Only explicitly linked Here Dev text files under the user's context directory."""
    if not isinstance(relative, str) or not re.fullmatch(
        r"[\w-][\w -]{0,59}/Contexto-[\w -]{1,80}\.txt", relative
    ):
        return None
    folder, name = relative.split("/")
    if folder.endswith(" ") or Path(folder).is_reserved():
        return None
    try:
        directory = Path.home()
        for part in ("Documents", "Here-Dev", folder):
            directory /= part
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return None
        path = directory / name
        info = path.lstat()
        limit = 64 * 1024
        if (
            not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or info.st_nlink != 1
            or info.st_size > limit
        ):
            return None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(opened, info) or opened.st_nlink != 1:
                return None
            data = stream.read(limit + 1)
        if len(data) > limit or b"\0" in data:
            return None
        return dict(context_file=name, text=data.decode("utf-8-sig"))
    except (OSError, UnicodeError):
        return None


def _context(adapter: ApplicationUiAdapter, project_id: str) -> list[dict]:
    """Read eligible active revisions and the project's optional local task file."""
    projects = adapter.projects
    if projects is None:
        return []
    entries: list[dict] = []
    members = projects.members(project_id) if hasattr(projects, "members") else {}
    for mid in projects.shareable_ids(project_id)[:40]:
        detail = adapter.get_meeting(mid)
        meeting = detail.meeting
        if meeting.status != MeetingStatus.COMPLETED or not meeting.active_revision_id:
            continue
        revision = next((r for r in detail.revisions if r.id == meeting.active_revision_id), None)
        if not revision or not revision.raw_text.strip():
            continue
        transcript = _spoken(revision.raw_text)
        index = members.get(mid, {}).get("memory_review")
        entries.append(
            dict(
                meeting_id=mid,
                title=meeting.title,
                started_at=meeting.started_at or meeting.created_at,
                text=transcript[:50000],
                memory=recall(transcript, revision.id, index),
            )
        )
    note = None
    if paths.is_development():
        note = _context_file(projects.project(project_id).get("halo_context_file"))
    allowed = set(projects.shareable_ids(project_id))
    entries = [entry for entry in entries if entry["meeting_id"] in allowed]
    if note:
        entries.append(note)
    return entries


def _citation(adapter: ApplicationUiAdapter, project_id: str, mid: str, quote: str):
    projects = adapter.projects
    if projects is None or mid not in projects.shareable_ids(project_id):
        return None
    detail = adapter.get_meeting(mid)
    for segment in detail.segments:
        if segment.revision_id == detail.meeting.active_revision_id and quote in segment.text:
            return Citation(mid, segment.revision_id, segment.id, quote=quote)
    if any(
        r.id == detail.meeting.active_revision_id and quote in r.raw_text for r in detail.revisions
    ):
        return mid
    return None


class AssistantSession(QObject):
    """GUI-thread state. All catalog access goes through tracked worker jobs."""

    def __init__(
        self,
        window: MainWindow,
        adapter: ApplicationUiAdapter,
        jobs: BackgroundJobs,
        assistant: HaloAssistant,
        restore: Callable[[], None],
    ):
        super().__init__(window)
        self.window = window
        self.adapter = adapter
        self.jobs = jobs
        self.assistant = assistant
        window.memory_hints = assistant.take_hints
        self.restore = restore
        self.confirmed = ""
        self.pending: deque[str] = deque(maxlen=64)
        self.loading: int | None = None
        self.navigating: int | None = None
        self.mode = ""
        self._start_logged = False
        self._confirmation_logged = False
        self._partial_logged = False
        self.active = False
        self.closed = False
        jobs.finished.connect(self._finished)
        assistant.evidenceRequested.connect(self._evidence)
        window.projectSelected.connect(self.select)
        window.library.assistantContextRevoked.connect(self.revoke)
        window.capture.assistant_button.clicked.connect(self.set_enabled)
        self.select(window.current_project_id)

    @Slot(str)
    def select(self, project_id: str) -> None:
        if self.closed:
            return
        if project_id != self.assistant.project:
            self._invalidate()
            self.assistant.set_project(project_id)
        self._update_button()

    @Slot()
    def _update_button(self) -> None:
        button = self.window.capture.assistant_button
        enabled = self.assistant.enabled
        button.setChecked(enabled)
        action = "Desactivar" if enabled else "Activar"
        button.setToolTip(f"{action} la asistencia en este proyecto")

    def assistance_active(self) -> bool:
        return self.assistant.enabled and not self.assistant.muted

    @Slot(bool)
    def set_enabled(self, checked: bool) -> None:
        self._change_preferences(checked)

    @Slot()
    def configure(self) -> None:
        self._change_preferences(None)

    def _change_preferences(self, checked: bool | None) -> None:
        if self.closed or self.assistant.dialog:
            self._update_button()
            return
        if self.window.current_project_id != self.assistant.project:
            self.select(self.window.current_project_id)
        enabled = self.assistant.enabled
        previous = self.assistant.prefs
        if checked is None:
            self.assistant.configure()
        else:
            self.assistant.set_enabled(checked)
        if paths.is_development() and not self.closed and enabled != self.assistant.enabled:
            logging_setup.halo_log(
                "assistance_changed", reason="active" if self.assistant.enabled else "disabled"
            )
        if previous != self.assistant.prefs:
            # Never process old speech under newly expanded permissions.
            self.pending.clear()
        self._update_button()
        if self.closed or not self.active:
            return
        if not self.assistant.enabled:
            self.revoke()
        elif not enabled:
            self._load()

    def _invalidate(self) -> None:
        self.loading = self.navigating = None
        self.pending.clear()

    @Slot()
    def revoke(self) -> None:
        self._invalidate()
        if not self.closed:
            self.assistant.set_context([])

    def reset_library(self) -> None:
        self._invalidate()
        self.confirmed = self.mode = ""
        self._start_logged = False
        self.active = False
        self.assistant.reset_library()
        self._update_button()

    def _load(self) -> None:
        project = self.assistant.project
        adapter = self.adapter
        if project and self.assistant.enabled:
            self.loading = self.jobs.submit("assistant-context", lambda: _context(adapter, project))

    def state_changed(self, state: ApplicationState) -> None:
        if self.closed:
            return
        if state in {
            ApplicationState.CANCELLED,
            ApplicationState.COMPLETED,
            ApplicationState.FAILED,
        }:
            self._start_logged = False
            self.confirmed = ""
            if state == ApplicationState.CANCELLED:
                self.revoke()
        if state == ApplicationState.PREPARING or (
            state == ApplicationState.RECORDING and not self.active
        ):
            self.confirmed = ""
            self.select(self.window.current_project_id)
            self.mode = self.window.capture.mode.currentData()
        if state == ApplicationState.RECORDING:
            if not self._start_logged:
                self._start_logged = True
                self._confirmation_logged = False
                self._partial_logged = False
                reason = "active" if self.assistant.enabled else "disabled"
                if self.mode not in LIVE_MODES:
                    reason = "not_live"
                mode = self.mode if isinstance(self.mode, str) and self.mode in MODES else None
                logging_setup.halo_log("session_start", reason=reason, mode=mode)
            if self.active:
                self.assistant.pause(False)
            elif self.mode in LIVE_MODES:
                self.active = True
                self.assistant.begin()
                self._load()
        elif state == ApplicationState.PAUSED:
            self.pending.clear()
            self.assistant.pause(True)
        elif self.active:
            self.active = False
            self._invalidate()
            self.assistant.end()

    @Slot(str, bool)
    def transcript(self, text: str, final: bool) -> None:
        if self.closed:
            return
        spoken = _spoken(text)
        delta = _new_text(self.confirmed, spoken)
        if final:
            self.confirmed = spoken
        if not self.active or not self.assistance_active() or self.assistant.paused or not delta:
            return
        if not self._confirmation_logged:
            if final:
                self._confirmation_logged = True
                logging_setup.halo_log("first_confirmed", mode=self.mode)
            elif paths.is_development() and not self._partial_logged:
                self._partial_logged = True
                logging_setup.halo_log("first_partial", mode=self.mode)
        if self.loading is not None:
            if final:
                self.pending.append(delta)
            return
        self.assistant.feed(delta, final=final)

    @Slot(str, str)
    def _evidence(self, mid: str, quote: str) -> None:
        project, adapter = self.assistant.project, self.adapter
        if not self.closed and project and quote:
            self.navigating = self.jobs.submit(
                "assistant-evidence", lambda: _citation(adapter, project, mid, quote)
            )

    def _finished(self, request, kind, value, error):
        if self.closed:
            return
        if kind == "assistant-context" and self.loading == request:
            self.loading = None
            if error:
                logging_setup.halo_log("worker_error", reason="context")
            self.assistant.set_context(value if not error else [])
            while self.pending:
                self.assistant.feed(self.pending.popleft())
        if kind == "assistant-evidence" and self.navigating == request:
            self.navigating = None
            if error or not value:
                self.revoke()
                return
            if self.assistant.dialog:
                self.assistant.dialog.reject()
            self.restore()
            if isinstance(value, Citation):
                self.window._open_citation(value)
            else:
                self.window.tabs.setCurrentWidget(self.window.library)
                self.window.library._open_detail(value)

    @Slot()
    def shutdown(self) -> None:
        if not self.closed:
            self.closed = True
            self._invalidate()
            self.assistant.shutdown()
