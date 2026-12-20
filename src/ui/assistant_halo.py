"""GUI-thread entry point. Workers never access Qt or call back into destroyed windows."""

import re
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic
from urllib.parse import urlsplit

from here import logging_setup
from here.config import paths
from here.intelligence import assistant_intent
from here.intelligence.assistant_local import Engine, is_urgent
from here.intelligence.assistant_types import CATEGORIES, Card, Preferences
from here.intelligence.memory_changes import Change
from here.intelligence.memory_signals import parse, relevant
from here.ui.assistant_card import Bubble
from here.ui.assistant_dialog import AssistantDialog, detail
from here.ui.assistant_preferences import load, project_file, save
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices
from PySide6.QtWidgets import QMenu, QMessageBox, QWidget


def _lookup(card: Card, prefs: Preferences, cancelled: Event) -> Card | None:
    from here.intelligence.assistant_remote import lookup

    return lookup(card, prefs, cancelled)


def _interpret(lines: tuple[str, ...], prefs: Preferences, cancel: Event) -> list[Change]:
    from here.intelligence.memory_semantic import interpret

    return interpret(lines, prefs, cancel)


def _key(card: Card) -> tuple[str, str]:
    kind = "web" if card.category in ("concepts", "search") and card.query else card.category
    if card.request_digest:
        return kind, card.request_digest
    value = " ".join((card.query or card.body).casefold().split())
    if card.context:
        value += "\n" + "\n".join((card.body, *card.context))
    return (kind, sha256(value.encode()).hexdigest())


def _card_log(event: str, card: Card, reason: str | None = None) -> None:
    # Even a deduplication key contains a digest of the question or response.
    category = card.category if card.category in CATEGORIES else None
    logging_setup.halo_log(event, category=category, reason=reason)


class HaloAssistant(QObject):
    evidenceRequested = Signal(str, str)

    def __init__(self, parent: QWidget, overlay: QWidget, data_dir: Path):
        super().__init__(parent)
        self.dialog: AssistantDialog | QMessageBox | None = None
        self.source_menu: QMenu | None = None
        self.host = parent
        self.root = data_dir
        self.project: str | None = None
        self.prefs = Preferences()
        self.history: list[Card] = []
        self.current: Card | None = None
        self.bubble = Bubble(overlay)
        self.bubble.action.connect(self._action)
        overlay.installEventFilter(self)
        self.engine = Engine()
        self.indexing: Future[None] | None = None
        self.active = self.paused = self.closed = self.muted = False
        self.local = ThreadPoolExecutor(1, "here-detector")
        self.remote = ThreadPoolExecutor(2, "here-lookup")
        self.work: deque[Future[tuple[list[Card], bool]]] = deque()
        self.pending: dict[Future[Card | None], tuple[float, Card, Event]] = {}
        self.limits: dict[str, tuple[deque[float], deque[float]]] = {}
        # For each proposed lookup remember which kinds of fact have
        # already been superseded by a later local update.
        self._batch: dict[str, set[str]] = {}
        self._inflight: dict[str, set[str]] = {}
        self._memory_job: tuple[Future[list[Change]], Event] | None = None
        self._hints: deque[Change] = deque(maxlen=180)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._send_changes)
        # Store only time and a status code alongside the digest.
        self.seen: dict[tuple[str, str], tuple[float, str]] = {}
        self.routes: dict[tuple[str, str], tuple[str, str]] = {}
        self.skipped: set[tuple[str, str]] = set()
        self.waiting: deque[Card] = deque(maxlen=12)
        self.last = -1000.0
        self._next_quiet_log = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._poll)
        self.buffer = ""
        self.stable = QTimer(self)
        self.stable.setSingleShot(True)
        self.stable.timeout.connect(self._flush)

    @property
    def enabled(self) -> bool:
        return self.prefs.enabled and not self.closed

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if (
            self.active
            and self.enabled
            and self.current
            and event.type() in (QEvent.Type.Show, QEvent.Type.Move, QEvent.Type.Resize)
        ):
            self.bubble.follow.start(0)
        return False

    def set_project(self, project_id: str) -> None:
        if self.closed or self.project == project_id:
            return
        self._clear()
        self._forget_history()
        self.skipped.clear()
        self.project = project_id
        self.prefs = load(project_file(self.root, project_id))
        self.engine = Engine()
        self.muted = False

    def reset_library(self) -> None:
        """Discard live evidence and permissions even when General stays selected."""
        if self.closed:
            return
        self.end()
        self._forget_history()
        self.skipped.clear()
        self.limits.clear()
        self.engine = Engine()
        self.project = "general"
        self.prefs = Preferences()
        self.muted = False

    def _forget_history(self) -> None:
        self._hints.clear()
        if self.source_menu:
            self.source_menu.close()
        if self.dialog:
            self.dialog.reject()
        self.history.clear()
        if self.indexing:
            self.indexing.cancel()
            self.indexing = None

    def _apply_preferences(self, prefs: Preferences) -> None:
        if prefs != self.prefs:
            self._clear()
            if not (prefs.enabled and prefs.ai and prefs.live_memory):
                self._hints.clear()
            if prefs.enabled and not self.prefs.enabled:
                self.muted = False
            self.prefs = prefs
            self.local.submit(
                self.engine.reset if not prefs.enabled else self.engine.forget_context
            )
        if not save(project_file(self.root, self.project or ""), prefs):
            QMessageBox.warning(
                self.host,
                "Asistente",
                "No pude guardar los cambios. Solo valen durante esta sesión.",
            )

    def set_enabled(self, enabled: bool) -> None:
        if not self.closed and self.project is not None and not self.dialog:
            if enabled and self.enabled and self.muted:
                # Resume a session-only mute without modifying project permissions.
                self.muted = False
                self.local.submit(self.engine.forget_prompt)
                return
            self._apply_preferences(replace(self.prefs, enabled=enabled))

    def configure(self) -> None:
        if self.closed:
            return
        if self.project is None:
            self.set_project("")
        project = self.project or ""
        dialog = AssistantDialog(self.host, self.prefs, self.history, self._source, self._vote)
        self.dialog = dialog
        if dialog.exec() and self.project == project and not self.closed:
            self._apply_preferences(dialog.preferences())
        self.dialog = None
        dialog.deleteLater()

    def set_context(self, entries: list[dict]) -> None:
        if self.closed:
            return
        self._clear()
        # Treat replacement as revocation, including for a now empty project.
        self._forget_history()
        self.engine = Engine()
        self.indexing = self.local.submit(self.engine.set_context, [dict(e) for e in entries])

    def begin(self) -> None:
        if self.closed:
            return
        self._clear()
        self._hints.clear()
        self.local.submit(self.engine.reset)
        self.history[:] = [replace(c, group="") for c in self.history]
        self.active = True
        self.muted = self.paused = False
        self._next_quiet_log = 0.0

    def feed(self, text: str, *, final: bool = True) -> None:
        if not self.enabled or not self.active or self.paused or self.muted:
            return
        if not final:
            # An incoming question can expedite the previous confirmed sentence.
            # Never send or retain recognition hypotheses.
            if (
                self.buffer
                and is_urgent(text, self.prefs)
                and not is_urgent(self.buffer, self.prefs)
            ):
                self._flush()
            return
        if not text.strip():
            return
        # Never attach an unrelated, unpunctuated preceding fragment to
        # a relevant one when preparing the opt-in remote request.
        self._queue_changes(text)
        if self.buffer and (
            is_urgent(text, self.prefs)
            and not is_urgent(self.buffer, self.prefs)
            or re.match(
                r"(?i)^(pendientes?|hay que|decidimos|acordamos|tenemos que|"
                r"queda pendiente|marcá|ya|listo|hecho|completado|(?:el|la) [\w -]{2,60} "
                r"(?:cuesta|sale|vale|salía|costaba))\b",
                text.strip(),
            )
        ):
            self._flush()
        self.buffer = (self.buffer + " " + text.strip()).strip()
        if self.buffer.endswith((".", "?", "!", ";")) or len(self.buffer) >= 500:
            self._flush()
        else:
            self.stable.start(120 if is_urgent(self.buffer, self.prefs) else 520)

    def _flush(self) -> None:
        self.stable.stop()
        if self.buffer:
            self.work.append(self.local.submit(self.engine.process_update, self.buffer, self.prefs))
            self.buffer = ""
            self.timer.start()

    def _queue_changes(self, text: str) -> None:
        p = self.prefs
        if not (p.enabled and p.ai and p.live_memory and p.requests):
            return
        for sentence in re.split(r"(?<=[.!?;])\s+|[\r\n]+", text):
            line = sentence.strip()
            if not relevant(line):
                continue
            if known := parse(line):
                kinds = {change.kind for change in known}
                if kinds.intersection(("open", "done", "cancel", "reopen")):
                    kinds.update(("open", "done", "cancel", "reopen", "commitment"))
                for newer in (*self._batch.values(), *self._inflight.values()):
                    newer.update(kinds)
                continue
            self._batch.pop(line, None)
            self._batch[line] = set()
            if len(self._batch) > 6:
                del self._batch[next(iter(self._batch))]
        if self._batch and not self._debounce.isActive() and not self._memory_job:
            self._debounce.start(1200)

    def _send_changes(self) -> None:
        p = self.prefs
        batch, self._batch = self._batch, {}
        lines = tuple(batch)
        if not (
            lines
            and self.active
            and self.enabled
            and not self.paused
            and not self.muted
            and p.ai
            and p.live_memory
            and not self.closed
        ):
            return
        _, requests = self.limits.setdefault(self.project or "", (deque(), deque()))
        now = monotonic()
        while requests and now - requests[0] >= 3600:
            requests.popleft()
        if len(requests) >= p.requests or len(self.pending) >= 2:
            return
        requests.append(now)
        cancel = Event()
        self._inflight = batch
        self._memory_job = (self.remote.submit(_interpret, lines, p, cancel), cancel)
        self.timer.start()

    def take_hints(self, project: str) -> tuple[Change, ...]:
        """Pass only completed interpretations to the local save job once."""
        hints = tuple(self._hints) if project == self.project else ()
        self._hints.clear()
        return hints

    def pause(self, paused: bool) -> None:
        if self.closed:
            return
        self.paused = paused
        if paused:
            self._clear()
            self.local.submit(self.engine.forget_prompt)

    def _clear(self) -> None:
        self._debounce.stop()
        self._batch.clear()
        self._inflight.clear()
        if self._memory_job:
            memory_future, cancel = self._memory_job
            cancel.set()
            memory_future.cancel()
            self._memory_job = None
        self._close_bubble_sources()
        self.buffer = ""
        self.stable.stop()
        self.timer.stop()
        for _, _, cancelled in self.pending.values():
            cancelled.set()
        for task in self.work:
            task.cancel()
        for future in self.pending:
            future.cancel()
        self.work.clear()
        self.pending.clear()
        self.waiting.clear()
        self.seen.clear()
        self.routes.clear()
        self.last = -1000.0
        self.current = None
        self.bubble.dismiss()

    def end(self) -> None:
        if not self.closed:
            self.active = False
            self._clear()
            self.local.submit(self.engine.reset)

    def shutdown(self) -> None:
        if self.closed:
            return
        self.end()
        self.closed = True
        self._forget_history()
        self.engine = Engine()
        self.local.shutdown(wait=False, cancel_futures=True)
        self.remote.shutdown(wait=False, cancel_futures=True)
        self.bubble.overlay.removeEventFilter(self)
        self.bubble.deleteLater()

    def _poll(self) -> None:
        if self._memory_job and self._memory_job[0].done():
            result, cancel = self._memory_job
            self._memory_job = None
            if not cancel.is_set() and not result.cancelled() and not result.exception():
                accepted = [c for c in result.result() if c.quote in self._inflight]
                accepted.sort(key=lambda c: tuple(self._inflight).index(c.quote))
                self._hints.extend(accepted)
                changes = [c for c in accepted if c.kind not in self._inflight[c.quote]]
                if changes:
                    refresh = bool(self.current and self.current.group == "tasks")
                    self.work.append(self.local.submit(self.engine.enrich, changes, refresh))
            self._inflight.clear()
            if self._batch:
                self._debounce.start(1200)
        while self.work and self.work[0].done():
            job = self.work.popleft()
            if job.exception():
                logging_setup.halo_log("worker_error", reason="detector")
                continue
            cards, changed = job.result()
            if changed:
                self._cancel_tasks()
                self.waiting = deque((c for c in self.waiting if not c.request_digest), maxlen=12)
                if self.current and self.current.request_digest:
                    self._action("close")
            if not cards and paths.is_development() and monotonic() >= self._next_quiet_log:
                self._next_quiet_log = monotonic() + 10
                logging_setup.halo_log("no_match")
            for card in cards:
                self._consider(card)
        for future, (deadline, card, cancelled) in list(self.pending.items()):
            if future.done() or monotonic() >= deadline:
                del self.pending[future]
                answer = None
                expired = monotonic() >= deadline
                if not expired and future.done() and not future.exception():
                    answer = future.result()
                    if answer and card.category == "questions" and card.query:
                        words = re.findall(r"\w+", answer.body.casefold())
                        if words == re.findall(r"\w+", card.query.casefold()):
                            answer = None
                    if answer is None:
                        _card_log("card_fallback", card, "no_result")
                else:
                    cancelled.set()
                    future.cancel()
                    _card_log("card_fallback", card, "timeout" if expired else "worker_error")
                if answer:
                    if card.intent:
                        # Resolve the original question to the final history/skip key.
                        self.routes[_key(card)] = _key(answer)
                    if card.intent == "classify" and (
                        answer.intent == "web" or answer.intent in assistant_intent.LOCAL
                    ):
                        self._route(answer)
                        continue
                    if card.context:
                        answer = replace(answer, context=(), query="", request_digest=_key(card)[1])
                    self._deliver(replace(answer, urgent=card.urgent))
                else:
                    self._fallback(card)
        if not self.work and not self.pending and not self._memory_job:
            self.timer.stop()

    def _cancel_tasks(self) -> None:
        for key, target in list(self.routes.items()):
            if target[0] == "tasks":
                self.routes.pop(key)
                self.seen.pop(key, None)
        for future, (_, pending, cancel) in list(self.pending.items()):
            if pending.context or pending.intent in ("tasks", "commitments"):
                cancel.set()
                future.cancel()
                del self.pending[future]
                self.seen.pop(_key(pending), None)

    def _consider(self, card: Card) -> None:
        p = self.prefs
        key = _key(card)
        if card.category not in p.categories:
            _card_log("card_suppressed", card, "category_disabled")
            return
        target = self.routes.get(key, key)
        if key in self.skipped or target in self.skipped:
            _card_log("card_suppressed", card, "skipped")
            return
        now = monotonic()
        seen_at, fallback = self.seen.get(key, (-1000.0, ""))
        if now - seen_at < (60 if card.query else 20):
            if card.query:
                if card.urgent:
                    if fallback:
                        self.seen[key] = (seen_at, "")
                        self._fallback(card, unavailable=fallback == "unavailable")
                        return
                    for future, (deadline, pending, cancel) in self.pending.items():
                        if _key(pending) in (key, target):
                            self.pending[future] = (deadline, replace(pending, urgent=True), cancel)
                            return
                    previous = next((c for c in reversed(self.history) if _key(c) == target), None)
                    if previous and not self.bubble.pin.isChecked():
                        self.waiting = deque(
                            (c for c in self.waiting if _key(c) != target), maxlen=12
                        )
                        self._present(previous)
                        return
                _card_log("card_suppressed", card, "duplicate")
                return
            if not card.group:
                _card_log("card_suppressed", card, "duplicate")
                return
        shown, requests = self.limits.setdefault(self.project or "", (deque(), deque()))
        for queue in (shown, requests):
            while queue and now - queue[0] >= 3600:
                queue.popleft()
        update = bool(
            card.group and any(c and c.group == card.group for c in [self.current, *self.waiting])
        )
        if not update:
            if len(shown) >= p.hourly:
                _card_log("card_suppressed", card, "card_limit")
                return
            if not card.urgent and now - self.last < (90, 25, 0)[p.intensity] and not card.group:
                _card_log("card_suppressed", card, "cooldown")
                return
            shown.append(now)
            self.last = now
        self.seen[key] = (now, "")
        self.routes.pop(key, None)
        if len(self.seen) > 256:
            oldest = next(iter(self.seen))
            self.routes.pop(oldest, None)
            del self.seen[oldest]
        if card.query:
            self._request(card)
            return
        self._deliver(card)

    def _route(self, result: Card) -> None:
        """Continue one intervention without consuming another card or reclassifying."""
        p = self.prefs
        if not (self.active and p.enabled and p.ai and "questions" in p.categories):
            return
        card = replace(result, intent="")
        if result.intent == "web":
            if p.web and card.category in p.categories and _key(card) not in self.skipped:
                self._request(card)
        elif assistant_intent.LOCAL.get(result.intent) in p.categories:
            future = self.local.submit(self.engine.recall_intent, result.intent)
            self.pending[future] = (monotonic() + 15, result, Event())

    def _request(self, card: Card) -> None:
        now = monotonic()
        requests = self.limits[self.project or ""][1]
        while requests and now - requests[0] >= 3600:
            requests.popleft()
        if len(requests) < self.prefs.requests and len(self.pending) + bool(self._memory_job) < 2:
            requests.append(now)
            cancelled = Event()
            future = self.remote.submit(_lookup, card, self.prefs, cancelled)
            self.pending[future] = (now + 15, card, cancelled)
            self.timer.start()
            return
        _card_log(
            "card_fallback",
            card,
            "request_limit" if len(requests) >= self.prefs.requests else "busy",
        )
        self._fallback(card, unavailable=True)

    def _fallback(self, card: Card, *, unavailable: bool = False) -> None:
        if card.category == "questions" and card.query:
            return
        # A failed guess should not interrupt the conversation. Only surface
        # the failure if asked directly, without repeating the network call.
        if not card.urgent and card.category in ("concepts", "search"):
            key = _key(card)
            if key in self.seen:
                self.seen[key] = (self.seen[key][0], "unavailable" if unavailable else "failed")
            return
        if card.context:
            digest = _key(card)[1]
            if not any(line.startswith("• ") for line in card.body.splitlines()):
                card = replace(card, title="Pendientes", body="No pude verificar los pendientes.")
            card = replace(card, context=(), query="", request_digest=digest)
        elif unavailable and card.category not in ("suggestions", "questions"):
            card = replace(card, body="Sin consulta disponible. Revisá el límite por hora.")
        self._deliver(card)

    def _deliver(self, card: Card) -> None:
        if _key(card) in self.skipped:
            _card_log("card_suppressed", card, "skipped")
            return
        if card.group:
            self.history[:] = [c for c in self.history if c.group != card.group]
            self.waiting = deque((c for c in self.waiting if c.group != card.group), maxlen=12)
        self.history.append(card)
        del self.history[:-100]
        if self.current and not (card.group and self.current.group == card.group):
            if self.bubble.pin.isChecked() or not card.urgent:
                self.waiting.append(card)
                _card_log("card_queued", card)
                return
        self._present(card)

    def _present(self, card: Card) -> None:
        self._close_bubble_sources()
        self.current = card
        self.bubble.present(card, self.prefs)
        _card_log("card_shown", card)

    def _close_bubble_sources(self) -> None:
        if self.source_menu and self.source_menu.parent() is self.bubble:
            self.source_menu.close()

    def _source(self, card: Card) -> None:
        from here.intelligence.assistant_remote import valid_url

        if card.url:
            if valid_url(card.url):
                QDesktopServices.openUrl(QUrl(card.url))
        elif card.consulted_urls:
            urls = [url for url in card.consulted_urls if valid_url(url)]
            if not urls:
                return
            if self.source_menu:
                self.source_menu.close()
            menu = QMenu(self.dialog or self.bubble)
            self.source_menu = menu
            menu.setStyleSheet(self.bubble.menu.styleSheet())
            menu.setToolTipsVisible(True)
            menu.addAction("Páginas consultadas · sin cita directa").setEnabled(False)
            menu.addSeparator().setEnabled(False)
            for url in urls:
                parsed = urlsplit(url)
                label = (parsed.hostname or "") + parsed.path.rstrip("/")[:42]
                action = menu.addAction(label.replace("&", "&&"))
                action.setToolTip(url)
                action.triggered.connect(
                    lambda checked=False, link=url: QDesktopServices.openUrl(QUrl(link))
                )

            def dismiss() -> None:
                if self.source_menu is menu:
                    self.source_menu = None
                menu.deleteLater()

            menu.aboutToHide.connect(dismiss)
            menu.popup(QCursor.pos())
        elif card.meeting_id and self.receivers("2evidenceRequested(QString,QString)"):
            self.evidenceRequested.emit(card.meeting_id, card.quote)
        else:
            message = QMessageBox(self.host)
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setText(detail(card))
            self.dialog = message
            message.exec()
            self.dialog = None
            message.deleteLater()

    def _vote(self, card: Card, value: int) -> None:
        for i, old in enumerate(self.history):
            if replace(old, feedback=0) == replace(card, feedback=0):
                updated = replace(old, feedback=value)
                self.history[i] = updated
                if old == self.current:
                    self.current = updated
                    self.bubble.set_vote(updated.feedback)

    def _action(self, key: str) -> None:
        card = self.current
        if not card:
            return
        if key == "pin":
            return
        if key == "source":
            self._source(card)
            return
        if key in ("yes", "no"):
            self._vote(card, 1 if key == "yes" else -1)
            return
        if key == "mute":
            self.muted = True
            self._clear()
            logging_setup.halo_log("muted")
            return
        if key == "skip":
            identity = _key(card)
            self.skipped.add(identity)
            self.waiting = deque((c for c in self.waiting if _key(c) != identity), maxlen=12)
            for future, (_, candidate, cancel) in list(self.pending.items()):
                if _key(candidate) == identity:
                    cancel.set()
                    future.cancel()
                    del self.pending[future]
        self._close_bubble_sources()
        self.current = None
        self.bubble.dismiss()
        if self.waiting:
            self._present(self.waiting.popleft())
