"""Bounded per-recording state. Never put project evidence into lookup prompts."""

import re
from collections.abc import Iterable
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from time import monotonic
from typing import Iterator

from here.intelligence.assistant_local_numbers import numerical, spoken_numbers
from here.intelligence.assistant_notes import Notes, task_request
from here.intelligence.assistant_notes import normalized as _norm
from here.intelligence.assistant_opportunities import (
    concept,
    constraints_in,
    fact_subject,
    opportunity,
    public_fact,
    rain_period,
)
from here.intelligence.assistant_types import Card, Preferences
from here.intelligence.memory_changes import Change
from here.intelligence.memory_review import TargetedChange
from here.intelligence.memory_signals import parse
from here.intelligence.memory_state import Memory

_TASK_META = frozenset(
    "tarea tareas pendiente pendientes compromiso compromisos trabajo proyecto reunion charla "
    "quedan queda falta faltan hacer cerrar resolver abiertas abiertos".split()
)
_PRICE = re.compile(
    r"(?:(?:el|la|un|una|precio de|precio del) )?([\w -]{2,70}?)"
    r"(?: cuesta | salia | costaba | sale | vale | esta a | a |: | se cotiza a | es de )"
    r"(?:(?:aproximadamente|mas o menos|unos|unas|casi|alrededor de|como|tipo) )?"
    r"(?:(usd|ars|uyu|eur|dolares|pesos|euros|us\$|\$) *)?"
    r"(\d{1,12}(?:[.,]\d{1,3})?)"
    r"(?: *(usd|ars|uyu|eur|dolares|pesos|euros))?( .{1,90})?"
)
_QUESTION = (
    r"^(?:(?:a|de|en|para|con|por|desde|hasta) )?"
    r"(?:cuantos?|cuantas?|cuando|donde|como|que|quien(?:es)?|cual(?:es)?)\b"
)
_COMMAND = r"^(?:busca(?:me)?|averigua(?:me)?|investiga(?:me)?|consulta(?:me)?)\s+"
_PRICE_LEAD = re.compile(r"^(?:(?:bueno|bien|eh|ahora|entonces)\b[, ]+|si,\s*)+")
_RAIN = re.compile(
    r"\b(?:va a llover|llovera|llueve (?:hoy|mañana|esta mañana|esta tarde|esta noche)|"
    r"(?:hay|habra|probabilidad de) lluvias?)\b"
)
_SENSITIVE = re.compile(
    r"[@:/\\]|www\.|https?|clave|contrase[nñ]a|token|password|secreto|privad|tarjeta|dni|\d{6}"
)


_CLOCK = re.compile(r"(?:que hora (?:es|tenemos)|me decis la hora)(?: ahora| local)?(?: en (.+))?$")


def _now() -> datetime:
    return datetime.now()


def _private_record(text: str) -> bool:
    from here.intelligence.assistant_remote import private_speech

    # A labelled contract reference is an atomic key for local matching only.
    # Outbound requests and contribution storage still screen the unmodified text.
    local = re.sub(r"\bcontrato \d{1,5}(?:-\d{1,5})+\b", "contrato", text, flags=re.I)
    return private_speech(local)


def _sentences(text: str) -> Iterator[str]:
    for sentence in re.split(r"(?<=[.!?;])\s+|[\r\n]+", text):
        if sentence.strip():
            yield sentence.strip()


def _address(text: str, prefs: Preferences) -> int:
    name = _norm(prefs.wake.strip())
    if not name:
        return 0
    pattern = (
        r"(?:here|jir|hir|jier|hier|jiar|jer|jere|heer)" if name == "here" else re.escape(name)
    )
    match = re.match(rf"^[¿¡\s]*(?:(?:che|hola|hey|ey)[ ,]+)?{pattern}(?!\w)[ ,:¿!]*", _norm(text))
    return match.end() if match else 0


def is_lead_in(text: str, prefs: Preferences) -> bool:
    """Only a wake word or a bare command can wait for its argument."""
    offset = _address(text, prefs)
    rest = _norm(text[offset:]).strip(" ¿¡,:")
    return bool(
        (offset and not rest)
        or rest in ("cuanto es", "calcula", "calculame")
        or re.fullmatch(_COMMAND, rest + " ")
    )


def is_urgent(text: str, prefs: Preferences) -> bool:
    text = text.strip()
    return bool(
        _address(text, prefs)
        or _CLOCK.fullmatch(_norm(text.strip(" ¿?!;.")))
        or "?" in text
        or "cuanto es " in _norm(text)
        or "¿" in text
        or (
            re.match(_QUESTION, _norm(text))
            and not _norm(text).startswith(("que lindo ", "que linda "))
            # Preserve the accent distinction for declarative subordinate clauses.
            and not re.match(r"^(?:como|cuando) (?:el|la|los|las) ", text.casefold())
        )
        or re.match(_COMMAND, _norm(text))
    )


def _candidate(raw: str, trigger: bool) -> Card | None:
    from here.intelligence.assistant_remote import _SENSITIVE as remote_sensitive

    if remote_sensitive.search(raw):
        return None
    # Never send a preceding comment captured before an opening question mark.
    question = raw.rsplit("¿", 1)[-1].strip()
    if not question or _SENSITIVE.search(_norm(question)):
        return None
    if trigger and (len(question) > 220 or not re.fullmatch(r"[\w ,+%'-]+", question)):
        return None
    return Card("questions", "Pregunta abierta", "", query=question, intent="classify")


def _price(sentence: str, *indexes: dict) -> tuple[tuple[str, str, str], Decimal] | None:
    if len(sentence) > 240:
        return None
    statement = _PRICE_LEAD.sub("", _norm(sentence.strip(".! ")))
    m = _PRICE.fullmatch(spoken_numbers(statement))
    if not m or (m[2] and m[4]):
        return None
    product, prefix, amount, suffix, context = m.groups()
    unit = prefix or suffix
    product = product.strip()
    if not unit:
        # Unrecognized trailing words might themselves denote another currency.
        if context:
            return None
        units = {u for index in indexes for name, u, _ in index if name == product}
        if len(units) != 1:
            return None
        unit = units.pop()
    unit = {"dolares": "usd", "us$": "usd", "euros": "eur"}.get(unit, unit)
    if re.search(r"\b(?:no|quizas|antes|ayer|si|tal vez)\b", product):
        return None
    # A three-digit tail is a thousands separator in local price notation.
    amount = re.sub(r"[.,](?=\d{3}$)", "", amount)
    return (product.strip(), unit, context or ""), Decimal(amount.replace(",", "."))


def _query(value: str) -> str:
    value = value.strip(" ,¿?.!")
    if (
        not value
        or len(value) > 110
        or len(value.split()) > 12
        or _SENSITIVE.search(_norm(value))
        or not re.fullmatch(r"[\w +%-]+", value)
    ):
        return ""
    return value


def _online(category: str, title: str, query: str, prefs: Preferences) -> Card:
    safe = _query(query)
    if not safe:
        body = "Probá con un tema corto, sin datos privados."
    elif not prefs.web:
        body = "Para consultar fuentes, activá la búsqueda web en los ajustes."
    else:
        body = f"No pude verificar «{safe}»."
    return Card(category, title, body, query=safe if prefs.web else "")


def resolve_completion(text: str, prefs: Preferences) -> Card | None:
    """Resolve a split expression without ever creating a semantic candidate."""
    if len(text) > 500 or list(_sentences(text)) != [text]:
        return None
    raw = text[_address(text, prefs) :].strip(" ¿?!;.")
    clean = _norm(raw)
    answer = numerical(re.sub(_COMMAND, "", clean))
    if answer and answer.category in ("calculation", "conversion"):
        return replace(answer, urgent=True, origin=text)
    if prefs.web and not _SENSITIVE.search(clean):
        subject = fact_subject(raw, False)
        if subject and (fact := public_fact(subject)):
            category, query = fact
            title = "Distancia" if category == "search" else "Concepto"
            return replace(
                _online(category, title, query, prefs),
                urgent=is_urgent(text, prefs),
                origin=text,
                wake_directed=bool(_address(text, prefs)),
            )
    return None


class Engine:
    def __init__(self) -> None:
        self._project = Notes()
        self._baseline = Memory()
        self._prices: dict[tuple[str, str, str], tuple[Decimal, str, str, str]] = {}
        self._evidence: list[tuple[str, str, str]] = []
        self.reset()

    def reset(self) -> None:
        """Start a recording with the same project index but no live evidence."""
        self._live: dict[tuple[str, str, str], tuple[Decimal, str, str, str]] = {}
        self._notes = Notes(self._project)
        self._memory = self._baseline.copy()
        self.forget_prompt()

    def forget_prompt(self) -> None:
        self._topic = ""
        self._constraints: tuple[str, ...] = ()
        self._listening = False
        self._fact_until = 0.0

    def forget_context(self) -> None:
        self.forget_prompt()
        self._notes.candidates.clear()

    def set_context(self, entries: list[dict]) -> None:
        self._project = Notes()
        self._baseline = Memory()
        self._prices.clear()
        self._evidence.clear()
        meetings = [e for e in entries if not e.get("context_file")]
        for entry in entries:
            if name := entry.get("context_file"):
                lines = _sentences(entry["text"][:65536])
                self._replay_records(((s, ()) for s in lines), f"Archivo · {name}", "")
        for entry in sorted(meetings, key=lambda e: e["started_at"])[-40:]:
            title = " ".join(entry["title"].split())[:64] or entry["meeting_id"]
            source = f"Proyecto · {title}"
            records = entry.get("memory")
            if records is None:
                records = ((s, ()) for s in _sentences(entry["text"]))
            self._replay_records(records, source, entry["meeting_id"])
            for sentence in _sentences(entry["text"][:50000]):
                if "?" in sentence or "¿" in sentence:
                    continue
                if parsed := _price(sentence):
                    key, amount = parsed
                    self._prices[key] = (amount, sentence, entry["meeting_id"], entry["title"])

        self._evidence = self._evidence[-500:]
        self._prices = dict(list(self._prices.items())[-500:])
        self.reset()

    def _replay_records(
        self, records: Iterable[tuple[str, tuple[Change, ...]]], source: str, mid: str
    ) -> None:
        from here.intelligence.assistant_remote import credential_transition

        # Historical records have sentence boundaries but no reliable turn timestamps.
        remaining = 0
        for sentence, hints in records:
            step = credential_transition(sentence, remaining > 0)
            if step == "start":
                remaining = 4
                continue
            if step == "fragment":
                continue
            if step == "hold":
                remaining -= 1
                continue
            remaining = 0
            if not _private_record(sentence) and len(sentence) <= 400:
                self._replay(sentence, source, mid, hints)

    def _replay(self, sentence: str, source: str, mid: str, hints: tuple[Change, ...]) -> None:
        if (
            mid
            and re.search(
                r"\b(?:decidimos|acordamos|resolvimos|queda pendiente|hay que)\b", _norm(sentence)
            )
            and "?" not in sentence
            and "¿" not in sentence
        ):
            title = source.removeprefix("Proyecto · ")
            self._project.index(sentence, mid, title)
            self._evidence.append((sentence, mid, title))
        changes = parse(sentence)
        targets = [h for h in hints if isinstance(h, TargetedChange)]
        applied = False
        for hint in targets:
            applied |= self._baseline.apply(hint, self._project, source, mid)
        closures = ("done", "cancel", "reopen")
        if applied:
            changes = [c for c in (*changes, *hints) if c.kind not in closures]
        elif not any(c.kind in closures for c in changes):
            self._project.index_task(sentence, source, mid)
        if not applied and not changes:
            changes = [h for h in hints if not isinstance(h, TargetedChange)]
        for change in changes:
            self._baseline.apply(change, self._project, source, mid)

    def enrich(
        self, changes: list[Change], refresh: bool = False, recall: bool = False
    ) -> tuple[list[Card], bool]:
        """Apply additional grounded interpretations on the same worker as speech."""
        updated = False
        prior = tuple(self._notes.prior)
        for change in changes:
            if not parse(change.quote):
                updated |= self._memory.apply(change, self._notes)
        if updated and refresh:
            return [self._notes._pending(recall=recall or prior != tuple(self._notes.prior))], True
        return [], updated

    def process_update(
        self,
        text: str,
        prefs: Preferences,
        *,
        include_unresolved: bool = False,
        recall: bool = False,
    ) -> tuple[list[Card], bool]:
        """Tell the UI about silent changes, including completion during a lookup."""
        before = (
            tuple(self._notes.tasks),
            tuple(self._notes.candidates.values()),
            tuple(self._notes.prior),
        )
        cards = self.process(text, prefs, include_unresolved=include_unresolved, recall=recall)
        after = (
            tuple(self._notes.tasks),
            tuple(self._notes.candidates.values()),
            tuple(self._notes.prior),
        )
        return cards, before != after

    def project_task_snapshot(self, *, recall: bool = True) -> Card:
        """Capture the full list on the same worker as the live task update."""
        return self._notes._pending(recall=recall)

    def consolidation_context(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Bounded task and fact labels without meeting metadata or evidence quotes."""
        tasks = tuple(self._notes.prior)[:40]
        facts = tuple(
            f"{change.subject} {change.value}".strip()
            for change, _ in reversed(self._memory.facts.values())
        )
        return tasks, facts[:25]

    def live_project_digest(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Only task titles and topic keys. The host must check live consent and privacy."""
        from here.intelligence.assistant_remote import private_speech

        def labels(items: tuple[str, ...], limit: int) -> tuple[str, ...]:
            result: dict[str, str] = {}
            for item in items:
                if not item.isprintable() or private_speech(item):
                    continue
                label = " ".join(item.split())
                if 0 < len(label) <= limit:
                    result.setdefault(_norm(label), label)
                if len(result) == 15:
                    break
            return tuple(result.values())

        tasks = (*self._notes.tasks, *self._notes.prior)
        topics = (
            *(c.subject for c, _ in reversed(self._memory.facts.values()) if c.kind == "decision"),
            *(key[0] for index in (self._live, self._prices) for key in reversed(index)),
            *reversed(self._notes.previous),
            *reversed(self._project.previous),
        )
        return labels(tasks, 120), labels(topics, 60)

    def project_memory_hints(self) -> dict[str, bool]:
        notes = self._notes
        return {
            "has_project_tasks": bool(notes.tasks or notes.prior or notes.candidates),
            "has_project_decisions": bool(
                notes.decisions or notes.previous or self._memory.facts or self._evidence
            ),
            "has_project_prices": bool(self._live or self._prices),
        }

    def _topic_card(self, intent: str, topic: str) -> Card | None:
        ignored = set("el la los las de del en con para un una sobre".split())
        terms = set(re.findall(r"\w+", topic)) - ignored
        if topic and not terms:
            return None

        def matches(value: str) -> bool:
            return terms.issubset(re.findall(r"\w+", _norm(value)))

        def cited(category: str, quote: str, mid: str) -> Card:
            title = "En el proyecto" if mid else "En esta charla"
            return Card(category, title, quote, quote=quote, meeting_id=mid, topic=topic)

        kinds = {
            "decisions": ("decision", "date", "owner", "budget"),
            "commitments": ("commitment",),
            "budget": ("budget",),
            "project_search": ("decision", "date", "owner", "budget", "commitment"),
        }
        for change, mid in reversed(self._memory.facts.values()):
            if change.kind in kinds.get(intent, ()) and matches(change.quote):
                category = {"commitment": "tasks", "budget": "questions"}.get(
                    change.kind, "decisions"
                )
                return cited(category, change.quote, mid)
        if intent in ("decisions", "project_search"):
            for notes in (self._notes, self._project):
                for _, quote, mid, _ in reversed(notes.previous.values()):
                    if matches(quote):
                        return cited("decisions", quote, mid)
            for quote, mid, _ in reversed(self._evidence):
                if matches(quote) and re.search(
                    r"\b(?:decidimos|acordamos|resolvimos)\b", _norm(quote)
                ):
                    return cited("questions", quote, mid)
        if intent in ("prices", "project_search"):
            for index in (self._live, self._prices):
                for (product, _, _), (_, quote, mid, _) in reversed(index.items()):
                    if matches(product):
                        return cited("prices", quote, mid)
        if intent in ("tasks", "project_search"):
            items = [s for s in (*self._notes.tasks, *self._notes.prior) if matches(s)]
            if items:
                quote = mid = ""
                if len(items) == 1 and items[0] in self._notes.prior:
                    quote, mid = self._project.task_sources.get(items[0], ("", ""))
                return Card(
                    "tasks",
                    f"Pendientes · {len(items)}",
                    "\n".join(f"• {s}" for s in items),
                    topic=topic,
                    quote=quote,
                    meeting_id=mid,
                )
            if intent == "tasks":
                return self._topic_card("commitments", topic)
            for quote, mid, _ in reversed(self._evidence):
                if matches(quote):
                    return cited("questions", quote, mid)
        return None

    def recall_intent(self, intent: str, topic: str = "") -> Card | None:
        """Read current evidence on the local worker, without re-entering detection."""
        topic = _norm(topic.strip())
        if intent in ("tasks", "commitments"):
            terms = " ".join(t for t in re.findall(r"\w+", topic) if t not in _TASK_META)
            if intent == "commitments" and not terms:
                if commitments := self._memory.recall("que compromisos asumimos"):
                    return commitments
            if terms and (match := self._topic_card(intent, terms)):
                return match
            return self._notes._pending(recall=True)
        if topic or intent in ("prices", "project_search"):
            match = self._topic_card(intent, topic)
            if (
                not match
                and intent == "project_search"
                and re.search(r"\b(?:tareas?|pendientes?)\b", topic)
            ):
                return self._notes._pending(recall=True)
            return match
        question = {
            "decisions": "que decidimos",
            "budget": "cual es el presupuesto",
        }.get(intent)
        return self._memory.recall(question) if question else None

    def process(
        self,
        text: str,
        prefs: Preferences,
        *,
        include_unresolved: bool = False,
        recall: bool = False,
    ) -> list[Card]:
        if not (
            prefs.enabled and prefs.ai and prefs.meeting_context and "tasks" in prefs.categories
        ):
            self._notes.candidates.clear()
        if not prefs.enabled:
            return []
        # Never extract tasks from sibling clauses of a sensitive turn.
        if _private_record(text):
            self.forget_prompt()
            first = next(_sentences(text), "")
            offset = _address(first, prefs)
            if (
                not offset
                or _private_record(first)
                or not re.match(_COMMAND, _norm(first[offset:]))
            ):
                return []
            # A complete, independently addressed lookup may precede private speech.
            text = first
        cards: list[Card] = []
        previous_marker = None
        for sentence in _sentences(text):
            prior, previous_marker = previous_marker, None
            offset = _address(sentence, prefs)
            if offset and not prefs.conversation_context:
                cards = [c for c in cards if c.intent != "classify" or c.wake_directed]
            directed = bool(offset or self._listening)
            raw = sentence[offset:].strip(" ¿?!;.")
            self._listening = directed and not raw
            if not raw:
                self._fact_until = 0.0
                if directed:
                    cards.append(Card("questions", "Here", "Te escucho.", urgent=True))
                continue
            requested = task_request(raw)
            trigger = directed or requested or is_urgent(sentence, prefs)
            detected = list(self._detect(raw, sentence, prefs, trigger, directed))
            if include_unresolved and not detected and (candidate := _candidate(raw, trigger)):
                detected.append(candidate)
            for card in detected:
                if (
                    not directed
                    and card.category in ("weather", "exchange", "search", "places", "concepts")
                    and not card.query
                ):
                    continue
                if card.group == "tasks":
                    if not (directed or requested):
                        for i, previous in enumerate(cards):
                            if previous.group == "tasks" and not previous.context:
                                snapshot = self.project_task_snapshot(
                                    recall=previous.includes_prior
                                )
                                cards[i] = replace(
                                    previous, title=snapshot.title, body=snapshot.body
                                )
                        continue
                    if recall and not card.includes_prior:
                        card = self._notes._pending(recall=True)
                    recall = card.includes_prior
                if card.group:
                    cards = [old for old in cards if old.group != card.group]
                card = replace(
                    card,
                    urgent=trigger or card.category in ("calculation", "conversion", "dates"),
                    origin=sentence,
                    wake_directed=directed,
                )
                if card.intent == "classify":
                    from here.intelligence.assistant_semantic import should_evaluate

                    if not prefs.conversation_context and not should_evaluate(
                        card.query, sentence, prefs, directed=directed
                    ):
                        cards.append(card)
                        continue
                    if prior and not directed and not prior.wake_directed:
                        combined = f"{prior.query}. {card.query}"
                        cards.pop()
                        if len(combined) <= 260 and not _SENSITIVE.search(_norm(combined)):
                            card = replace(
                                card,
                                query=combined,
                                origin=f"{prior.origin} {sentence}",
                                urgent=prior.urgent or trigger,
                                wake_directed=prior.wake_directed or directed,
                            )
                        elif prior.urgent and not trigger:
                            card = prior
                    previous_marker = card
                cards.append(card)
        # A later sentence in the same chunk can supersede a pending query.
        return [
            c for c in cards if not c.context or c.context == tuple(self._notes.candidates.values())
        ]

    def _detect(
        self, raw: str, sentence: str, prefs: Preferences, trigger: bool, directed: bool
    ) -> Iterator[Card]:
        text = _norm(raw)
        prior_constraints = self._constraints
        self._constraints = tuple(constraints_in(raw)) if prefs.ai else ()
        # A final can end at "habría que saber cuál es la". Remember only
        # the deadline for one continuation, never the preceding transcript.
        now = monotonic()
        continuing = now < self._fact_until
        self._fact_until = 0.0
        if clock := _CLOCK.fullmatch(text):
            if clock[1] and clock[1] != _norm(prefs.city):
                yield _online("search", "Hora local", raw, prefs)
            else:
                yield Card("dates", "Hora local", _now().strftime("%H:%M"))
            return
        if answer := self._memory.recall(text):
            yield answer
            return
        changes = parse(sentence)
        previous_tasks = (tuple(self._notes.tasks), tuple(self._notes.prior))
        for change in changes:
            # Explicit live tasks use the existing list builder below.
            if change.kind != "open" or text.startswith("habria que "):
                self._memory.apply(change, self._notes)
        if previous_tasks != (tuple(self._notes.tasks), tuple(self._notes.prior)):
            yield self._notes._pending(recall=previous_tasks[1] != tuple(self._notes.prior))
            return
        subject = None
        fact = None
        if prefs.web and not _SENSITIVE.search(text):
            subject = fact_subject(raw, continuing)
            if subject:
                fact = public_fact(subject)
        # Honor explicit tasks and decisions even if they quote a question.
        # "Hay que saber ..." itself can instead be the lead-in to a lookup.
        if not (text.startswith("hay que saber ") and (fact or subject == "")):
            use_context = (
                prefs.ai
                and prefs.meeting_context
                and "tasks" in prefs.categories
                and not _SENSITIVE.search(text)
            )
            if note := self._notes.process(raw, sentence, self._project, use_context=use_context):
                yield note
                return
        if subject == "":
            self._fact_until = now + 5.0
            return
        if fact and (fact[0] != "concepts" or directed or not prefs.ai):
            category, query = fact
            if category in prefs.categories:
                self._topic = query
                title = "Distancia" if category == "search" else "Concepto"
                yield _online(category, title, query, prefs)
            return
        if re.fullmatch(
            r"(?:como (?:andas|estas|va|te va|andan)(?: todos)?|que tal(?: todo)?|"
            r"que haces|todo bien|me escuchan|se escucha|si|no|dale|ok|gracias|hola|"
            r"entendido|verdad|viste|no es cierto)",
            text,
        ):
            return
        if card := numerical(text):
            yield card
            return
        if not trigger and (parsed := _price(sentence, self._live, self._prices)):
            key, amount = parsed
            previous = self._live.get(key, self._prices.get(key))
            if not previous or amount != previous[0]:
                self._live[key] = (amount, sentence, "", "esta charla")
                if len(self._live) > 500:
                    del self._live[next(iter(self._live))]
                if previous:
                    before, quote, meeting, _ = previous
                    product, unit, context = key
                    if unit != "pesos":
                        unit = unit.upper()
                    old = str(before).replace(".", ",")
                    new = str(amount).replace(".", ",")
                    yield Card(
                        "prices",
                        f"{product[:1].upper()}{product[1:]} · ¿Cambió el precio?",
                        f"Antes {old} {unit}  →  Ahora {new} {unit}{context}",
                        quote=quote,
                        meeting_id=meeting,
                    )
            return
        if m := re.match(
            r"^que (decidimos|acordamos|queda pendiente)(?: sobre| de| para)?(?: (.+))?$", text
        ):
            topic = m[2] or ""
            for quote, meeting, title in reversed(self._evidence):
                normalized = _norm(quote)
                if m[1] in normalized and (
                    not topic or re.search(rf"\b{re.escape(topic)}\b", normalized)
                ):
                    yield Card(
                        "questions",
                        "En el proyecto",
                        f"{title} · «{quote}»",
                        quote=quote,
                        meeting_id=meeting,
                    )
                    return
            if directed:
                yield Card("questions", "En el proyecto", "No encontré una cita para esa pregunta.")
            return
        if re.search(
            r"\bno (?:voy a salir|salimos|queremos salir|quiero salir|vamos a salir)\b", text
        ):
            return
        if topic := concept(raw):
            self._topic = topic
        options = replace(prefs, web=False) if prefs.ai and not directed else prefs
        if hint := opportunity(raw, options, prior_constraints):
            if _query(hint.query):
                yield hint
            return
        location = " ".join(prefs.city.replace(",", " ").split())
        rain = _RAIN.search(text)
        if rain or re.search(r"\b(?:clima|pronostico|voy a salir|salimos a caminar)\b", text):
            if prefs.city and (prefs.web or trigger):
                query = f"clima {location}"
                if rain:
                    # Send only the configured city and a fixed forecast window.
                    when = rain_period(text)
                    if when == "ayer":
                        return
                    query += " lluvia " + (when or "hoy")
                card = _online("weather", "Clima", query, prefs)
                if rain and card.query:
                    card = replace(card, body="No pude confirmar si va a llover.")
                yield card
            elif trigger:
                yield Card("weather", "Clima", "Indicá tu ciudad en los ajustes.")
            return
        if m := re.match(_COMMAND, text):
            topic = raw[m.end() :]
            if _norm(topic) in ("esto", "eso", "mas", "mas sobre eso"):
                topic = self._topic
            yield _online("search", "Búsqueda", topic, prefs)
            return
        if prefs.ai and not directed:
            if trigger and (candidate := _candidate(raw, True)):
                yield candidate
            return
        if re.search(r"\b(?:tipo de cambio|cotizacion|cuanto (?:esta|vale) el dolar)\b", text):
            currency = re.search(r"\b(?:dolar(?: blue| mep| oficial)?|euro|real|usd|eur)\b", text)
            region = re.search(
                r"\b(?:uruguay|argentina|chile|brasil|mexico|uyu|ars|clp|brl)\b", text
            )
            area = region[0] if region else location
            if currency and not area:
                yield Card("exchange", "Tipo de cambio", "Indicá la región o moneda de destino.")
            elif currency:
                yield _online(
                    "exchange", "Tipo de cambio", f"cotización {currency[0]} en {area}", prefs
                )
            else:
                yield Card("exchange", "Tipo de cambio", "¿Qué moneda querés consultar?")
            return
        if re.match(r"^(?:donde (?:comer|cenar|almorzar)|recomendame |lugares para )", text):
            topic = raw.removeprefix("recomendame ")
            yield _online("places", "Lugares", f"{topic} {location}", prefs)
            return
        if m := re.match(
            r"^(?:que es|que significa|defini|explicame) (?:(?:un|una|el|la) )?", text
        ):
            self._topic = _query(raw[m.end() :])
            yield _online("concepts", "Concepto", self._topic, prefs)
            return
        if m := re.match(r"^(?:hablemos del?|estamos hablando del?|el tema es) ", text):
            self._topic = _query(raw[m.end() :])
        if trigger:
            if prefs.ai and (candidate := _candidate(raw, True)):
                yield candidate
