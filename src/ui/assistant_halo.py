"""GUI-thread entry point. Workers never access Qt or call back into destroyed windows."""

import re
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic, strftime
from typing import Any
from urllib.parse import urlsplit

from here import logging_setup
from here.config import paths
from here.intelligence import assistant_semantic as semantic
from here.intelligence.assistant_local import (
    Engine,
    _address,
    is_lead_in,
    is_urgent,
    resolve_completion,
)
from here.intelligence.assistant_local_numbers import spoken_numbers
from here.intelligence.assistant_notes import normalized
from here.intelligence.assistant_remote import (
    _SENSITIVE,
    _WEB,
    CredentialWindow,
    _private_summary_input,
    private_speech,
)
from here.intelligence.assistant_types import CATEGORIES, Card, Preferences, _TimingTrace
from here.intelligence.memory_changes import Change
from here.intelligence.memory_signals import parse, relevant
from here.memory.projects import clean_halo_contributions
from here.ui.assistant_card import Bubble
from here.ui.assistant_dialog import AssistantDialog, detail
from here.ui.assistant_preferences import load, project_file, save
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices
from PySide6.QtWidgets import QMenu, QMessageBox, QWidget

_DANGLING = frozenset(
    "por más menos dividido entre de del para con en a al el la los las un una sobre hacia".split()
)
_FACT_LEAD = re.compile(
    r"^(?:habria que saber|no se) (?:cual es|que es|cuanto es|que distancia hay)\b"
)


def _unfinished(text: str, prefs: Preferences) -> bool:
    if not text or text.endswith((".", "?", "!", ";")):
        return False
    if is_lead_in(text, prefs):
        return True
    # A trailing preposition alone cannot authorize sending the preceding statement.
    # Keep accents here: an affirmative “sí” is never an unfinished conditional.
    words = text.casefold().lstrip("¿¡").split()
    if not words:
        return False
    tail = words[-1]
    if prefs.conversation_context:
        return (
            tail in _DANGLING
            or tail in {"si", "que", "como", "o", "y", "ni", "sin", "mas"}
            or " ".join(words[-2:]) in {"cuál es", "cuánto es"}
        )
    phrase = " ".join(words)
    if tail in {"por", "más", "mas", "menos", "dividido", "entre"} and re.fullmatch(
        r"(?:(?:calcula|calculame|cuanto es) )?\d+(?:[.,]\d+)? (?:por|mas|menos|dividido|entre)",
        spoken_numbers(normalized(phrase)),
    ):
        return True
    if tail not in _DANGLING and not phrase.endswith(("cuál es", "cuánto es")):
        return False
    # The general urgency heuristic also accepts declarative “como” and “cuando”.
    return bool(
        text.startswith("¿")
        or is_lead_in(words[0], prefs)
        or re.match(
            r"^(?:(?:a|de|en|para|con|por|desde|hasta) )?"
            r"(?:cuánt[oa]s?|cuándo|dónde|cómo|qué|quién(?:es)?|cuál(?:es)?)\b",
            phrase,
        )
        or _FACT_LEAD.match(normalized(phrase))
    )


@dataclass(frozen=True)
class _Detection:
    cards: list[Card]
    changed: bool
    hints: dict[str, bool]
    received: float
    project_tasks: Card | None = None
    digest: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    speech: str = ""
    live_tasks: Card | None = None


def _ms(seconds: float) -> int:
    return round(max(0.0, seconds) * 1000)


def _detect(
    engine: Engine, text: str, prefs: Preferences, received: float, timing: _TimingTrace | None
) -> _Detection:
    # A PIN can follow a period or newline. Do not route its suffix as a new question.
    private = private_speech(text)
    started = monotonic() if timing else None
    try:
        cards, changed = engine.process_update(text, prefs, include_unresolved=not private)
    finally:
        if timing and started is not None:
            timing.local_ms = _ms(monotonic() - started)
    if private:
        cards = [card for card in cards if not card.query]
    # Earlier confirmations may still be waiting for the UI to display them.
    # Snapshot both scopes here and select the visible one in delivery order.
    live_update = any(c.group == "tasks" and not c.includes_prior for c in cards)
    passive = changed and not any(c.group == "tasks" for c in cards)
    project_tasks = engine.project_task_snapshot() if live_update or passive else None
    live_tasks = engine.project_task_snapshot(recall=False) if passive else None
    digest = engine.live_project_digest() if prefs.ai and prefs.project_context else ((), ())
    return _Detection(
        cards,
        changed,
        engine.project_memory_hints(),
        received,
        project_tasks,
        digest,
        text if prefs.ai and prefs.conversation_context and not private else "",
        live_tasks,
    )


def _cache_key(card: Card) -> tuple[str, str, str]:
    def clean(value: str) -> str:
        return " ".join(normalized(value).split()).strip(" ¿?!;.")

    return card.category, clean(card.query), clean(card.goal)


def _lookup(card: Card, prefs: Preferences, cancelled: Event) -> Card | None:
    from here.intelligence.assistant_remote import lookup

    if card._timing:
        return lookup(card, prefs, cancelled, timings=card._timing.lookup_ms)
    return lookup(card, prefs, cancelled)


def _interpret(lines: tuple[str, ...], prefs: Preferences, cancel: Event) -> list[Change]:
    from here.intelligence.memory_semantic import interpret

    return interpret(lines, prefs, cancel)


def _key(card: Card) -> tuple[str, str]:
    kind = "web" if card.category in ("concepts", "search") and card.query else card.category
    if card.request_digest:
        return kind, card.request_digest
    value = " ".join((card.query or card.body).casefold().split())
    if card.category in _WEB and card.query:
        value = "\n".join(_cache_key(card)[1:])
    if card.context:
        value += "\n" + "\n".join((card.body, *card.context))
    return (kind, sha256(value.encode()).hexdigest())


def _card_log(event: str, card: Card, reason: str | None = None) -> None:
    # Even a deduplication key contains a digest of the question or response.
    category = card.category if card.category in CATEGORIES else None
    logging_setup.halo_log(event, category=category, reason=reason)


@dataclass
class _TokenBucket:
    limit: int = 0
    capacity: int = 0
    tokens: float = 0.0
    updated: float = 0.0

    def refresh(self, now: float, limit: int, capacity: int) -> None:
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.limit / 3600)
        # Grant only the increase in burst size when a limit is raised.
        self.tokens = min(capacity, self.tokens + max(0, capacity - self.capacity))
        self.updated, self.limit, self.capacity = now, limit, capacity

    def available(self, *, reserve: bool = False) -> bool:
        if self.tokens < 1 - 1e-9:
            return False
        if reserve:
            self.tokens = max(0.0, self.tokens - 1)
        return True


class HaloAssistant(QObject):
    _NON_URGENT_BATCH_MS = 7000
    evidenceRequested = Signal(str, str)
    telemetryReset = Signal()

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
        self.remote = ThreadPoolExecutor(3, "here-lookup")
        self.work: deque[Future[_Detection] | Future[tuple[list[Card], bool]]] = deque()
        self.pending: dict[Future[Any], tuple[float, Card, Event]] = {}
        self._recent_turns: deque[tuple[float, str]] = deque(maxlen=24)
        self._recent_cards: deque[tuple[float, str, str]] = deque(maxlen=5)
        self._web_cache: dict[tuple[str, str, str], tuple[float, Card]] = {}
        self._budget_notified: set[str] = set()
        self._buckets: dict[str, tuple[_TokenBucket, _TokenBucket]] = {}
        self._recorded = 0.0
        self._recording_since: float | None = None
        self._session_contributions: list[dict[str, object]] = []
        self._groups: dict[str, tuple[float, dict[str, object]]] = {}
        self._non_urgent_batch: list[tuple[str, str]] = []
        self._batch_marker: tuple[Card, _Detection | None] | None = None
        self._batch_timer = QTimer(self)
        self._batch_timer.setSingleShot(True)
        self._batch_timer.timeout.connect(self._flush_batch)
        self._reset_stats()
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
        self._turn_partial_at: float | None = None
        self._partial_private = False
        self._buffer_timing: _TimingTrace | None = None
        self._detector_timings: dict[Future[Any], _TimingTrace] = {}
        self._credential_window = CredentialWindow()
        self._excerpt_window = CredentialWindow()
        self.stable = QTimer(self)
        self.stable.setSingleShot(True)
        self.stable.timeout.connect(self._flush)

    def _reset_stats(self) -> None:
        self._counts = dict.fromkeys(
            "phrases_received local_hits semantic_calls semantic_silent web_calls cache_hits "
            "cards_shown budget_blocked errors input_tokens output_tokens".split(),
            0,
        )
        self._trace: deque[dict[str, str]] = deque(maxlen=80)
        self._timings: deque[dict[str, object]] = deque(maxlen=80)
        self._totals: dict[str, tuple[int, int]] = {}
        self._latency = 0.0
        self._samples = 0
        self.telemetryReset.emit()

    def _sample(self, path: str, ms: int) -> None:
        total, count = self._totals.get(path, (0, 0))
        self._totals[path] = (total + ms, count + 1)

    def _average(self, path: str) -> float | None:
        total, count = self._totals.get(path, (0, 0))
        return total / count if count else None

    def _finish(
        self, timing: _TimingTrace | None, path: str, reason: str, *, shown: bool = False
    ) -> None:
        if not timing or timing.outcome or not paths.is_development():
            return
        now = monotonic()
        timing.path, timing.outcome = path, reason
        if shown:
            timing.shown_at = now
        if timing.batch_at is not None:
            timing.batch_seconds = now - timing.batch_at
        wait_ms = (
            _ms(timing.dispatched_at - timing.received_at + timing.batch_seconds)
            if timing.dispatched_at is not None
            else None
        )
        ui_ms = (
            _ms(timing.shown_at - timing.ready_at)
            if timing.shown_at is not None and timing.ready_at is not None
            else None
        )
        total_ms = _ms(now - timing.received_at)
        values = dict(
            stt_ms=timing.stt_ms,
            wait_ms=wait_ms,
            local_ms=timing.local_ms,
            semantic_ms=timing.semantic_ms,
            web_ms=timing.web_ms,
            compact_ms=timing.compact_ms,
            ui_ms=ui_ms,
            total_ms=total_ms,
        )
        from here.ui.dev_logs import format_ms, timing_breakdown

        self._timings.append(
            dict(
                time=strftime("%H:%M:%S"),
                excerpt=timing.excerpt,
                path=path,
                breakdown=timing_breakdown(values),
                total=format_ms(total_ms),
                **values,
            )
        )
        if path in ("Local", "Directo IA", "Web"):
            self._sample(path, total_ms)
        metadata: dict[str, Any] = {key: v for key, v in values.items() if v is not None}
        if timing.category in CATEGORIES:
            metadata["category"] = timing.category
        logging_setup.halo_log(
            "pipeline_timing",
            mode=timing.mode,
            reason=reason,
            elapsed_seconds=round(total_ms / 1000, 4),
            **metadata,
        )

    def _suppress(self, card: Card, reason: str) -> None:
        _card_log("card_suppressed", card, reason)
        self._finish(card._timing, "Omitida", reason)

    def _record(
        self,
        text: str,
        decision: str,
        detail: str = "",
        elapsed: float = 0,
        *,
        timing: _TimingTrace | None = None,
    ) -> None:
        if paths.is_development() and (
            (timing and timing.excerpt == "[privado]") or _private_summary_input(text)
        ):
            text = "[privado]"
            if timing:
                timing.excerpt = text
        self._trace.append(
            dict(
                time=strftime("%H:%M:%S"),
                excerpt=text[:60],
                decision=decision,
                detail=detail,
                duration=f"{elapsed * 1000:.0f} ms",
            )
        )

    def _usage(self, result: Card | semantic.SemanticOutcome | None, elapsed: float) -> None:
        self._latency += elapsed * 1000
        self._samples += 1
        if result:
            self._counts["input_tokens"] += result.input_tokens
            self._counts["output_tokens"] += result.output_tokens

    def _refresh_buckets(self) -> None:
        project = self.project or ""
        if project not in self._buckets:
            self._buckets[project] = (_TokenBucket(), _TokenBucket())
        cards, queries = self._buckets[project]
        hourly, requests = self.prefs.hourly, self.prefs.requests
        now = monotonic()
        cards.refresh(now, hourly, min(3, hourly))
        queries.refresh(now, requests, min(requests, max(8, requests // 6)))

    def _limits(self) -> tuple[deque[float], deque[float]]:
        self._refresh_buckets()
        limits = self.limits.setdefault(self.project or "", (deque(), deque()))
        now = monotonic()
        for queue in limits:
            while queue and now - queue[0] >= 3600:
                queue.popleft()
        if len(limits[1]) < self.prefs.requests:
            self._budget_notified.discard(self.project or "")
        return limits

    def telemetry_snapshot(self) -> dict:
        self._prune()
        counts = self._counts
        return dict(
            counts,
            avg_latency_ms=self._latency / max(1, self._samples),
            estimated_cost_usd=(counts["input_tokens"] * 0.4 + counts["output_tokens"] * 1.6) / 1e6,
            requests_used=len(self._limits()[1]),
            requests_limit=self.prefs.requests,
            intensity_label=("Discreta", "Equilibrada", "Súper activa")[self.prefs.intensity],
            trace=[row.copy() for row in self._trace],
            timings=[row.copy() for row in self._timings],
            avg_local_ms=self._average("Local"),
            avg_direct_ai_ms=self._average("Directo IA"),
            avg_web_ms=self._average("Web"),
            avg_stt_ms=self._average("STT"),
        )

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
        self._buckets.clear()
        self._budget_notified.clear()
        self.engine = Engine()
        self.project = "general"
        self.prefs = Preferences()
        self.muted = False

    def _forget_history(self) -> None:
        self._reset_stats()
        self._hints.clear()
        self._session_contributions.clear()
        self._groups.clear()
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
            self._limits()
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
        self._reset_stats()
        self._hints.clear()
        self.local.submit(self.engine.reset)
        self.history[:] = [replace(c, group="") for c in self.history]
        self._session_contributions.clear()
        self._groups.clear()
        self._recorded = 0.0
        self._recording_since = monotonic()
        self.active = True
        self.muted = self.paused = False
        self._next_quiet_log = 0.0

    def feed(self, text: str, *, final: bool = True) -> None:
        if not self.enabled or not self.active or self.paused or self.muted:
            return
        if not text.strip():
            return
        dev = paths.is_development()
        if not final:
            if dev:
                if self._turn_partial_at is None:
                    self._turn_partial_at = monotonic()
                self._partial_private |= _private_summary_input(text)
            # An incoming question can expedite the previous confirmed sentence.
            # Never send or retain recognition hypotheses.
            if (
                self.buffer
                and not _unfinished(self.buffer, self.prefs)
                and is_urgent(text, self.prefs)
                and not is_urgent(self.buffer, self.prefs)
            ):
                self._flush()
            return
        now = monotonic()
        first, self._turn_partial_at = self._turn_partial_at, None
        partial_private, self._partial_private = self._partial_private, False
        timing = None
        if dev:
            stt_ms = _ms(now - first) if first is not None and now - first <= 60 else None
            if stt_ms is not None:
                self._sample("STT", stt_ms)
            timing = _TimingTrace(now, "[privado]", stt_ms)
        # Never attach an unrelated, unpunctuated preceding fragment to
        # a relevant one when preparing the opt-in remote request.
        self._counts["phrases_received"] += 1
        wake_question = bool(_address(text.strip(), self.prefs) and ("?" in text or "¿" in text))
        blocked = self._credential_window.blocks(text, now=now, wake_question=wake_question)
        if timing:
            partial_private |= _private_summary_input(
                text, self._excerpt_window, wake_question=wake_question
            )
        if blocked or private_speech(text):
            self._flush()
            self.local.submit(self.engine.forget_prompt)
            self._finish(timing, "Omitida", "private_info")
            return
        if timing and not partial_private:
            timing.excerpt = text.strip()[:60]
        if self._non_urgent_batch and (
            is_urgent(text, self.prefs) or semantic._CUE.search(normalized(text))
        ):
            self._discard_batch()
        self._queue_changes(text)
        if self.buffer and not self.prefs.conversation_context:
            # Only the resolved card can cross this boundary. Never hand combined
            # speech to the detector, even if it could also match another intent.
            if _unfinished(self.buffer, self.prefs):
                card = resolve_completion(self.buffer + " " + text.strip(), self.prefs)
                if card:
                    self.stable.stop()
                    self.buffer = ""
                    timing = self._buffer_timing
                    self._buffer_timing = None
                    if timing:
                        if partial_private:
                            timing.excerpt = "[privado]"
                        timing.dispatched_at = monotonic()
                    job = self.local.submit(_Detection, [card], False, {}, monotonic())
                    if timing:
                        self._detector_timings[job] = timing
                    self.work.append(job)
                    self.timer.start()
                    return
            self._flush()
        elif (
            self.buffer
            and not _unfinished(self.buffer, self.prefs)
            and (
                is_urgent(text, self.prefs)
                and not is_urgent(self.buffer, self.prefs)
                or re.match(
                    r"(?i)^(pendientes?|hay que|decidimos|acordamos|tenemos que|"
                    r"queda pendiente|marcá|ya|listo|hecho|completado|(?:el|la) [\w -]{2,60} "
                    r"(?:cuesta|sale|vale|salía|costaba))\b",
                    text.strip(),
                )
            )
        ):
            self._flush()
        if not self.buffer:
            self._buffer_timing = timing
        self.buffer = (self.buffer + " " + text.strip()).strip()
        if self._buffer_timing and (partial_private or _private_summary_input(self.buffer)):
            self._buffer_timing.excerpt = "[privado]"
        if self.buffer.endswith((".", "?", "!", ";")) or len(self.buffer) >= 500:
            self._flush()
        else:
            self.stable.start(
                1500
                if _unfinished(self.buffer, self.prefs)
                else 120
                if is_urgent(self.buffer, self.prefs)
                else 520
            )

    def _flush(self) -> None:
        self.stable.stop()
        if self.buffer:
            dispatch = monotonic()
            timing, self._buffer_timing = self._buffer_timing, None
            if timing:
                timing.dispatched_at = dispatch
            job = self.local.submit(_detect, self.engine, self.buffer, self.prefs, dispatch, timing)
            if timing:
                self._detector_timings[job] = timing
            self.work.append(job)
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
            if _address(line, p):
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
        if not self._reserve_request():
            return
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
        if self.active and self.paused != paused:
            if paused:
                self._recorded = self._elapsed()
                self._recording_since = None
            else:
                self._recording_since = monotonic()
        self.paused = paused
        if paused:
            self._clear()
            self.local.submit(self.engine.forget_prompt)

    def _elapsed(self) -> float:
        if self._recording_since is None:
            return self._recorded
        return self._recorded + max(0.0, monotonic() - self._recording_since)

    def contributions(self, project_id: str) -> tuple[dict[str, object], ...]:
        """Snapshot of cards shown during the current or last recording."""
        if project_id != self.project:
            return ()
        return tuple(item.copy() for item in self._session_contributions)

    def _clear(self) -> None:
        self._turn_partial_at = None
        self._partial_private = False
        self._buffer_timing = None
        self._detector_timings.clear()
        self._discard_batch(suppressed=False)
        self._credential_window = CredentialWindow()
        self._excerpt_window = CredentialWindow()
        self._recent_turns.clear()
        self._recent_cards.clear()
        self._web_cache.clear()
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
            self._recorded = self._elapsed()
            self._recording_since = None
            self.active = False
            self._clear()
            self._reset_stats()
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

    def _refresh_tasks(self, snapshot: Card) -> None:
        """Update a visible list without a new intervention or another reading interval."""
        current = self.current
        if not current or current.group != "tasks" or current.request_digest:
            return
        updated = replace(current, title=snapshot.title, body=snapshot.body)
        if updated == current:
            return
        self.current = updated
        # The history and bubble each receive a copy without the in-flight trace.
        self.history[:] = [updated if c == current else c for c in self.history]
        remaining = self.bubble.expiry.remainingTime()
        self.bubble.present(updated, self.prefs)
        if remaining >= 0:
            self.bubble.expiry.start(remaining)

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
                    recall = bool(self.current and self.current.includes_prior)
                    self.work.append(
                        self.local.submit(self.engine.enrich, changes, refresh, recall)
                    )
            self._inflight.clear()
            if self._batch:
                self._debounce.start(1200)
        while self.work and self.work[0].done():
            job = self.work.popleft()
            timing = self._detector_timings.pop(job, None)
            if job.exception():
                self._finish(timing, "Error", "detector")
                self._counts["errors"] += 1
                logging_setup.halo_log("worker_error", reason="detector")
                continue
            detected = job.result()
            if isinstance(detected, _Detection):
                cards, changed = detected.cards, detected.changed
                if detected.live_tasks and self.current and self.current.group == "tasks":
                    # A passive edit can refresh an already open list, never open one.
                    snapshot = (
                        detected.project_tasks
                        if self.current.includes_prior
                        else detected.live_tasks
                    )
                    if snapshot:
                        self._refresh_tasks(snapshot)
                if detected.project_tasks and self.current and self.current.includes_prior:
                    full = detected.project_tasks
                    cards = [
                        replace(c, title=full.title, body=full.body, includes_prior=True)
                        if c.group == "tasks" and not c.includes_prior
                        else c
                        for c in cards
                    ]
            else:
                cards, changed = detected
                if cards and cards[0].group == "tasks":
                    self._refresh_tasks(cards[0])
                    cards = cards[1:]
            if changed:
                self._cancel_tasks()
                self._drop_waiting(lambda c: bool(c.request_digest))
                if self.current and self.current.request_digest:
                    self._action("close")
            matched = False
            for card in cards:
                if timing:
                    # One confirmation can produce multiple independent cards.
                    branch = replace(timing, category=card.category)
                    if card.query:
                        branch.mode = "web" if card.category in _WEB else "ai"
                        branch.path = "Web" if branch.mode == "web" else "Directo IA"
                    card = replace(card, _timing=branch)
                immediate = (
                    card.wake_directed
                    or card.urgent
                    or semantic._CUE.search(normalized(card.query or card.origin))
                )
                if immediate or card.category == "calculation":
                    self._discard_batch()
                if card.intent == "classify":
                    if self.prefs.ai and semantic.should_evaluate(
                        card.query, card.origin, self.prefs, directed=card.urgent
                    ):
                        detection = detected if isinstance(detected, _Detection) else None
                        if self.prefs.intensity == 2 and not immediate:
                            self._enqueue_batch(card, detection)
                        else:
                            self._consider(card, detection)
                        matched = True
                    else:
                        self._record(card.origin, "Sin sugerencia", timing=timing)
                else:
                    matched = True
                    if not card.query:
                        self._counts["local_hits"] += 1
                        self._record(card.origin, "Local", card.category, timing=card._timing)
                    self._consider(card)
            if (
                isinstance(detected, _Detection)
                and self.prefs.conversation_context
                and self.prefs.ai
            ):
                # Include quiet turns once, even when they produced no card.
                for sentence in re.split(r"(?<=[.!?;])\s+|[\r\n]+", detected.speech):
                    line = " ".join(sentence.split())
                    if semantic._safe(line, 260) and not private_speech(line):
                        self._recent_turns.append((detected.received, line))
                self._prune()
            if not matched:
                self._finish(timing, "Sin sugerencia", "not_helpful")
            if not matched and paths.is_development() and monotonic() >= self._next_quiet_log:
                self._next_quiet_log = monotonic() + 10
                logging_setup.halo_log("no_match")
        for future, (deadline, card, cancelled) in list(self.pending.items()):
            now = monotonic()
            if not future.done() and now < deadline:
                continue
            del self.pending[future]
            timing = card._timing
            if timing and timing.lookup_ms is not None:
                # Completed HTTP calls survive rejection, timeout and missing cards.
                measured = timing.lookup_ms.copy()
                timing.web_ms = measured.get("web_ms")
                timing.compact_ms = measured.get("compact_ms")
                if "semantic_ms" in measured:
                    timing.semantic_ms = (timing.semantic_ms or 0) + measured["semantic_ms"]
            if cancelled.is_set() or future.cancelled():
                self._finish(timing, "Omitida", "cancelled")
                continue
            elapsed = max(0.0, now - deadline + 15)
            if now >= deadline or future.exception():
                cancelled.set()
                future.cancel()
                self._counts["errors"] += 1
                reason = "timeout" if now >= deadline else "worker_error"
                self._record(card.query, "Error", reason, elapsed, timing=timing)
                self._finish(timing, "Error", reason)
                _card_log("card_fallback", card, reason)
                self._fallback(card)
                continue
            answer = future.result()
            if isinstance(answer, semantic.SemanticOutcome):
                self._route(card, answer, cancelled)
                continue
            local = card.intent not in ("", "web", "classify")
            if not local:
                self._usage(answer, elapsed)
            if not answer:
                self._record(card.query, "Sin resultado", card.category, elapsed, timing=timing)
                self._finish(timing, "Error", "no_result")
                if not local:
                    self._counts["errors"] += 1
                    _card_log("card_fallback", card, "no_result")
                    self._fallback(card)
                continue
            if local:
                answer = replace(answer, origin=card.origin)
                self.routes[_key(card)] = _key(answer)
            if card.context:
                answer = replace(answer, context=(), query="", request_digest=_key(card)[1])
            if timing:
                if not timing.lookup_ms:
                    if card.category in _WEB:
                        timing.web_ms, timing.compact_ms = answer.web_ms, answer.compact_ms
                    elif answer.semantic_ms is not None:
                        timing.semantic_ms = (timing.semantic_ms or 0) + answer.semantic_ms
                timing.category = answer.category
                answer = replace(
                    answer, _timing=None, semantic_ms=None, web_ms=None, compact_ms=None
                )
            if card.category in _WEB and (answer.url or answer.consulted_urls):
                key = _cache_key(card)
                self._web_cache[key] = (now, answer)
                if len(self._web_cache) > 24:
                    del self._web_cache[next(iter(self._web_cache))]
            self._record(
                card.query,
                "Local" if local else "Consulta",
                answer.category,
                elapsed,
                timing=timing,
            )
            self._accept(
                replace(
                    answer, urgent=card.urgent, wake_directed=card.wake_directed, _timing=timing
                )
            )
        if not self.work and not self.pending and not self._memory_job:
            self.timer.stop()

    def _discard_batch(self, *, suppressed: bool = True) -> None:
        if suppressed and self._batch_marker:
            self._finish(self._batch_marker[0]._timing, "Omitida", "cancelled")
        self._batch_timer.stop()
        self._non_urgent_batch.clear()
        self._batch_marker = None

    def _enqueue_batch(self, card: Card, detection: _Detection | None) -> None:
        if not self._non_urgent_batch:
            self._batch_timer.start(self._NON_URGENT_BATCH_MS)
        if card._timing:
            card._timing.batch_at = monotonic()
            if self._batch_marker and (previous := self._batch_marker[0]._timing):
                if self.prefs.conversation_context:
                    # A combined batch starts with its first eligible fragment.
                    if card._timing.excerpt == "[privado]":
                        previous.excerpt = "[privado]"
                    card = replace(card, _timing=previous)
                else:
                    self._finish(previous, "Omitida", "cancelled")
        self._batch_marker = card, detection
        batch = self._non_urgent_batch
        batch.append((card.query, card.origin))
        if self.prefs.conversation_context:
            if len(batch) >= 3 or sum(len(raw) for raw, _ in batch) >= 220:
                self._flush_batch()
        else:
            # Keep only the latest eligible turn, without restarting the clock.
            del batch[:-1]

    def _flush_batch(self) -> None:
        marker = self._batch_marker
        fragments = tuple(self._non_urgent_batch)
        self._discard_batch(suppressed=False)
        if not marker or self.muted or self.paused or not self.active:
            return
        card, detection = marker
        if card._timing and card._timing.batch_at is not None:
            card._timing.batch_seconds = monotonic() - card._timing.batch_at
            card._timing.batch_at = None
        if self.prefs.conversation_context:
            raw = ". ".join(query for query, _ in fragments)[:260].strip()
            card = replace(card, query=raw, origin=" ".join(s for _, s in fragments))
        if semantic.should_evaluate(card.query, card.origin, self.prefs, directed=False):
            self._consider(card, detection)
        else:
            self._finish(card._timing, "Omitida", "not_helpful")

    def _cancel_tasks(self) -> None:
        for key, target in list(self.routes.items()):
            if target[0] == "tasks":
                self.routes.pop(key)
                self.seen.pop(key, None)
        for future, (_, pending, cancel) in list(self.pending.items()):
            if pending.context or pending.intent in ("tasks", "commitments"):
                self._finish(pending._timing, "Omitida", "cancelled")
                cancel.set()
                future.cancel()
                del self.pending[future]
                self.seen.pop(_key(pending), None)

    def _consider(self, card: Card, detection: _Detection | None = None) -> None:
        p = self.prefs
        timing = card._timing
        key = _key(card)
        if card.category not in p.categories:
            self._suppress(card, "category_disabled")
            return
        target = self.routes.get(key, key)
        if key in self.skipped or target in self.skipped:
            self._suppress(card, "skipped")
            return
        now = monotonic()
        seen_at, fallback = self.seen.get(key, (-1000.0, ""))
        if not self._unmetered(card) and now - seen_at < (60 if card.query else 20):
            if card.query:
                if card.urgent:
                    if fallback:
                        self._finish(timing, "Omitida", "duplicate")
                        self.seen[key] = (seen_at, "")
                        self._fallback(card, unavailable=fallback == "unavailable")
                        return
                    for future, (deadline, pending, cancel) in self.pending.items():
                        if _key(pending) in (key, target):
                            self._finish(timing, "Omitida", "duplicate")
                            self.pending[future] = (
                                deadline,
                                replace(
                                    pending,
                                    urgent=True,
                                    wake_directed=pending.wake_directed or card.wake_directed,
                                ),
                                cancel,
                            )
                            return
                    previous = next((c for c in reversed(self.history) if _key(c) == target), None)
                    if previous and not self.bubble.pin.isChecked():
                        self._drop_waiting(lambda c: _key(c) == target)
                        if previous.category in _WEB and _cache_key(previous) in self._web_cache:
                            self._cache_hit(previous)
                        if timing:
                            timing.path = "Caché"
                            timing.category = previous.category
                            timing.ready_at = monotonic()
                            previous = replace(previous, _timing=timing)
                        self._present(previous)
                        return
                self._suppress(card, "duplicate")
                return
            if not card.group:
                self._suppress(card, "duplicate")
                return
        if card.intent == "classify":
            if not self._unmetered(card) and not self._card_budget():
                self._suppress(card, "card_limit")
                return
        elif not self._available(card, reserve=not card.query):
            return
        self.seen[key] = (now, "")
        self.routes.pop(key, None)
        if len(self.seen) > 256:
            oldest = next(iter(self.seen))
            self.routes.pop(oldest, None)
            del self.seen[oldest]
        if card.intent == "classify":
            self._prune()
            tasks, topics = (
                detection.digest if detection and p.ai and p.project_context else ((), ())
            )
            payload = semantic.SemanticInput(
                card.query,
                tuple(line for _, line in self._recent_turns) if p.conversation_context else (),
                tuple((kind, summary) for _, kind, summary in self._recent_cards),
                directed=card.wake_directed or "?" in card.origin or "¿" in card.origin,
                wake_directed=card.wake_directed,
                open_tasks=tasks,
                project_topics=topics,
                **(detection.hints if detection else {}),
            )
            self._request(card, payload)
        elif card.query:
            self._request(card)
        else:
            self._deliver(card)

    def _prune(self) -> None:
        now = monotonic()
        if not self.prefs.conversation_context:
            self._recent_turns.clear()
        while self._recent_turns and now - self._recent_turns[0][0] >= 90:
            self._recent_turns.popleft()
        while self._recent_cards and now - self._recent_cards[0][0] >= 600:
            self._recent_cards.popleft()
        for key, (stamp, _) in list(self._web_cache.items()):
            if now - stamp >= 600:
                del self._web_cache[key]

    def _unmetered(self, card: Card | None) -> bool:
        p = self.prefs
        return bool(card and card.wake_directed and p.enabled and p.ai and p.requests > 0)

    def _card_budget(self, *, reserve: bool = False) -> bool:
        shown, _ = self._limits()
        bucket, _ = self._buckets[self.project or ""]
        if len(shown) >= self.prefs.hourly or not bucket.available(reserve=reserve):
            return False
        if reserve:
            self.last = monotonic()
            shown.append(self.last)
        return True

    def _available(self, card: Card, *, reserve: bool = False) -> bool:
        now = monotonic()
        if card.category not in self.prefs.categories:
            self._suppress(card, "category_disabled")
            return False
        if _key(card) in self.skipped:
            self._suppress(card, "skipped")
            return False
        if card.group and any(c and c.group == card.group for c in [self.current, *self.waiting]):
            return True
        if self._unmetered(card):
            return True
        if not self._card_budget():
            self._suppress(card, "card_limit")
            return False
        if (
            not card.group
            and not card.urgent
            and now - self.last < (120, 45, 0)[self.prefs.intensity]
        ):
            self._suppress(card, "cooldown")
            return False
        return not reserve or self._card_budget(reserve=True)

    def _accept(self, card: Card) -> None:
        if self._available(card, reserve=True):
            self._deliver(card)

    def _route(self, marker: Card, result: semantic.SemanticOutcome, cancel: Event) -> None:
        p = self.prefs
        timing = marker._timing
        if timing:
            timing.semantic_ms = _ms(result.elapsed_seconds)
        if (
            cancel.is_set()
            or not (self.active and self.enabled and p.ai and "questions" in p.categories)
            or self.paused
            or self.muted
        ):
            self._finish(timing, "Omitida", "cancelled")
            return
        self._usage(result, result.elapsed_seconds)
        logging_setup.halo_log(
            "semantic_evaluated",
            reason=result.reason,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            elapsed_seconds=result.elapsed_seconds,
        )
        if timing and result.reason == "private_info":
            timing.excerpt = "[privado]"
        self._record(
            marker.query, result.action, result.reason, result.elapsed_seconds, timing=timing
        )
        if result.action == "silent":
            self._counts["semantic_silent"] += 1
            if result.reason in ("api_error", "invalid_response", "timeout"):
                self._counts["errors"] += 1
                self._finish(timing, "Error", result.reason)
            else:
                self._finish(timing, "Silencio IA", result.reason)
            logging_setup.halo_log("semantic_silent", reason=result.reason)
            return
        if result.action == "local_recall":
            if timing:
                timing.path = "Local"
            logging_setup.halo_log("semantic_routed", reason="routed_local")
            job = self.local.submit(
                self.engine.recall_intent, result.local_target, result.local_topic
            )
            self.pending[job] = (
                monotonic() + 15,
                replace(marker, intent=result.local_target),
                cancel,
            )
            return
        if not result.card:
            self._finish(timing, "Error", "no_result")
            return
        card = replace(
            result.card,
            _timing=timing,
            origin="OpenAI · " + marker.origin
            if result.action == "direct_answer"
            else marker.origin,
            urgent=marker.urgent or result.card.urgent,
            wake_directed=marker.wake_directed,
        )
        self.routes[_key(marker)] = _key(card)
        if timing:
            timing.category = card.category
        if result.action == "web_search":
            if timing:
                timing.path, timing.mode = "Web", "web"
            logging_setup.halo_log("semantic_routed", reason="routed_web")
            if p.web and self._available(card):
                self._request(card)
            elif not p.web:
                self._finish(timing, "Omitida", "permission_denied")
        elif result.action == "direct_answer":
            logging_setup.halo_log("semantic_routed", reason="direct_answer")
            if re.findall(r"\w+", normalized(card.body)) != re.findall(
                r"\w+", normalized(marker.query)
            ):
                self._accept(card)
            else:
                self._finish(timing, "Omitida", "already_answered")

    def _reserve_request(self, card: Card | None = None) -> bool:
        _, requests = self._limits()
        unmetered = self._unmetered(card)
        if not unmetered and len(requests) >= self.prefs.requests:
            self._blocked(card)
            return False
        if len(self.pending) + bool(self._memory_job) >= 3:
            if card:
                self._finish(card._timing, "Omitida", "busy")
                _card_log("card_fallback", card, "busy")
                self._fallback(card, unavailable=True)
            return False
        if unmetered:
            return True
        _, bucket = self._buckets[self.project or ""]
        if not bucket.available(reserve=True):
            if card:
                self._finish(card._timing, "Omitida", "request_limit")
            return False
        requests.append(monotonic())
        return True

    def _blocked(self, card: Card | None) -> None:
        if card:
            self._finish(card._timing, "Omitida", "request_limit")
            _card_log("card_fallback", card, "request_limit")
        else:
            logging_setup.halo_log("card_fallback", reason="request_limit", mode="ai")
        self._counts["budget_blocked"] += 1
        self._record(
            card.query if card else "Memoria en vivo",
            "Bloqueada",
            "Cupo horario",
            timing=card._timing if card else None,
        )
        project = self.project or ""
        if (
            self.prefs.requests
            and project not in self._budget_notified
            and not any(c.intent == "budget_notice" for c in self.waiting)
        ):
            notice = Card(
                "questions",
                "Cupo horario alcanzado",
                f"Límite de {self.prefs.requests} consultas por hora alcanzado. "
                "Halo sigue activo en modo local.",
                urgent=True,
                intent="budget_notice",
            )
            if self.current and self.bubble.pin.isChecked():
                self._enqueue_card(notice, first=True)
            else:
                self._present(notice)
        if card is None:
            return
        if not self.prefs.requests or card.context or card.category == "suggestions":
            self._fallback(card, unavailable=True)
        elif not card.urgent and card.category in ("concepts", "search"):
            self._fallback(card, unavailable=True)

    def _cache_hit(self, card: Card) -> None:
        self._counts["cache_hits"] += 1
        _card_log("cache_hit", card)
        self._record(card.query, "Caché", card.category, timing=card._timing)

    def _request(self, card: Card, payload: semantic.SemanticInput | None = None) -> None:
        self._prune()
        if card.category in _WEB:
            for job, (deadline, pending, cancel) in self.pending.items():
                if _cache_key(pending) == _cache_key(card):
                    self._finish(card._timing, "Omitida", "duplicate")
                    if card.urgent:
                        self.pending[job] = (
                            deadline,
                            replace(
                                pending,
                                urgent=True,
                                wake_directed=pending.wake_directed or card.wake_directed,
                            ),
                            cancel,
                        )
                    return
        if card.category in _WEB and (cached := self._web_cache.get(_cache_key(card))):
            self._cache_hit(card)
            if card._timing:
                card._timing.path = "Caché"
            self._accept(
                replace(
                    cached[1],
                    _timing=card._timing,
                    urgent=card.urgent,
                    origin=card.origin,
                    wake_directed=card.wake_directed,
                )
            )
            return
        if not self._reserve_request(card):
            return
        now = monotonic()
        cancelled = Event()
        future: Future[Any]
        if payload:
            self._counts["semantic_calls"] += 1
            future = self.remote.submit(semantic.evaluate, payload, self.prefs, cancelled)
        else:
            if card.category in _WEB:
                self._counts["web_calls"] += 1
            if card._timing:
                card._timing.lookup_ms = {}
            future = self.remote.submit(_lookup, card, self.prefs, cancelled)
        self.pending[future] = (now + 15, card, cancelled)
        self.timer.start()

    def _fallback(self, card: Card, *, unavailable: bool = False) -> None:
        if card.category == "questions" and card.query:
            return
        # A failed guess should not interrupt the conversation. Only surface
        # the failure if asked directly, without repeating the network call.
        if card.category in _WEB and card.wake_directed:
            topic = _cache_key(card)[:2]
            if any(
                key[:2] == topic and monotonic() - stamp < 60
                for key, (stamp, _) in self._web_cache.items()
            ):
                return
        if card.category in _WEB and not card.wake_directed:
            key = _key(card)
            if key in self.seen:
                self.seen[key] = (self.seen[key][0], "unavailable" if unavailable else "failed")
            return
        if card.context:
            digest = _key(card)[1]
            if not any(line.startswith("• ") for line in card.body.splitlines()):
                if not card.wake_directed:
                    return
                card = replace(card, title="Pendientes", body="No pude verificar los pendientes.")
            card = replace(card, context=(), query="", request_digest=digest)
        elif not card.wake_directed:
            return
        elif unavailable and card.category not in ("suggestions", "questions"):
            card = replace(card, body="Sin consulta disponible. Revisá el límite por hora.")
        self._accept(card)

    def _drop_waiting(self, drop: Callable[[Card], bool]) -> None:
        retained: deque[Card] = deque(maxlen=self.waiting.maxlen)
        for card in self.waiting:
            if drop(card):
                self._finish(card._timing, "Omitida", "cancelled")
            else:
                retained.append(card)
        self.waiting = retained

    def _enqueue_card(self, card: Card, *, first: bool = False) -> None:
        if len(self.waiting) == self.waiting.maxlen:
            displaced = self.waiting[-1 if first else 0]
            self._finish(displaced._timing, "Omitida", "queue_overflow")
        if first:
            self.waiting.appendleft(card)
        else:
            self.waiting.append(card)

    def _deliver(self, card: Card) -> None:
        if card._timing:
            card._timing.ready_at = monotonic()
        if _key(card) in self.skipped:
            self._suppress(card, "skipped")
            return
        if card.group:
            self.history[:] = [c for c in self.history if c.group != card.group]
            self._drop_waiting(lambda c: c.group == card.group)
        self.history.append(replace(card, _timing=None) if card._timing else card)
        del self.history[:-100]
        if self.current and not (card.group and self.current.group == card.group):
            if self.bubble.pin.isChecked() or not card.urgent:
                self._enqueue_card(card)
                _card_log("card_queued", card)
                return
        self._present(card)

    def _record_contribution(self, card: Card) -> None:
        elapsed = self._elapsed()
        cleaned = clean_halo_contributions(
            [
                dict(
                    category=card.category,
                    title=card.title,
                    body=card.body,
                    url=card.url,
                    quote=card.quote,
                    trigger=card.origin,
                    offset_seconds=round(elapsed, 1),
                )
            ]
        )
        if not cleaned:
            return
        entry = cleaned[0]
        entry.setdefault("url", "")
        previous = self._groups.get(card.group)
        if previous and elapsed - previous[0] <= 5:
            entry["offset_seconds"] = previous[1]["offset_seconds"]
            previous[1].clear()
            previous[1].update(entry)
            entry = previous[1]
        else:
            self._session_contributions.append(entry)
            if len(self._session_contributions) > 100:
                removed = self._session_contributions.pop(0)
                self._groups = {k: v for k, v in self._groups.items() if v[1] is not removed}
        if card.group:
            self._groups[card.group] = (elapsed, entry)

    def _present(self, card: Card) -> None:
        timing = card._timing
        if timing:
            card = replace(card, _timing=None)
        self._close_bubble_sources()
        self.current = card
        if card.intent == "budget_notice":
            self._budget_notified.add(self.project or "")
            self.bubble.present(card, self.prefs)
            logging_setup.halo_log("budget_notice", reason="request_limit")
            return
        self._record_contribution(card)
        self._counts["cards_shown"] += 1
        if (
            not card.meeting_id
            and not card.quote
            and not card.context
            and (
                card.category in ("calculation", "conversion")
                or card.category in _WEB
                and (card.url or card.consulted_urls)
                or card.category == "questions"
                and (card.origin == "OpenAI" or card.origin.startswith("OpenAI · "))
            )
            and not _SENSITIVE.search(card.body)
        ):
            self._recent_cards.append(
                (monotonic(), card.category, " ".join(card.body.split())[:140])
            )
        self.bubble.present(card, self.prefs)
        if timing:
            reason = {"Web": "routed_web", "Directo IA": "direct_answer", "Caché": "cache_hit"}.get(
                timing.path, "routed_local" if timing.semantic_ms is not None else "helpful"
            )
            self._finish(timing, timing.path, reason, shown=True)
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
            heading = (
                "Páginas citadas"
                if card.multiple_citations
                else "Páginas consultadas · sin cita directa"
            )
            menu.addAction(heading).setEnabled(False)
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
            self._drop_waiting(lambda c: _key(c) == identity)
            for future, (_, candidate, cancel) in list(self.pending.items()):
                if _key(candidate) == identity:
                    self._finish(candidate._timing, "Omitida", "skipped")
                    cancel.set()
                    future.cancel()
                    del self.pending[future]
        self._close_bubble_sources()
        self.current = None
        self.bubble.dismiss()
        # A pinned bubble may have held the notice past the rolling-hour boundary.
        if self.waiting and self.waiting[0].intent == "budget_notice":
            if len(self._limits()[1]) < self.prefs.requests:
                self.waiting.popleft()
        if self.waiting:
            self._present(self.waiting.popleft())
