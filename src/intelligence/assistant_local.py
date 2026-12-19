"""Bounded per-recording state. Never put project evidence into lookup prompts."""

import re
from dataclasses import replace
from decimal import Decimal
from typing import Iterator

from here.intelligence.assistant_local_numbers import numerical
from here.intelligence.assistant_types import Card, Preferences

_PRICE = re.compile(
    r"(?:(?:el|la|un|una|precio de|precio del) )?([\w -]{2,70}?)"
    r"(?: cuesta | sale | vale | esta a | a |: | se cotiza a | es de )"
    r"(?:(usd|ars|eur|dolares|pesos|euros|us\$|\$) *)?"
    r"(\d{1,12}(?:[.,]\d{1,3})?)"
    r"(?: *(usd|ars|eur|dolares|pesos|euros))?( .{1,90})?"
)
_QUESTION = r"^(?:cuanto[s]?|cuanta[s]?|cuando|donde|como|que|quien|por que|cual)\b"
_COMMAND = r"^(?:busca(?:me)?|averigua(?:me)?|investiga(?:me)?|consulta(?:me)?)\s+"
_SENSITIVE = re.compile(
    r"[@:/\\]|www\.|https?|clave|contrasena|token|password|secreto|privad|tarjeta|dni|\d{6}"
)
_LISTS = (
    ("tasks", "Pendientes", r"pendientes?|hay que|tenemos que|tengo que|falta|queda pendiente"),
    ("decisions", "Decisiones", r"decision|decidimos|acordamos|resolvimos|quedamos en"),
)


def _norm(text: str) -> str:
    return text.lower().translate(str.maketrans("áéíóúü", "aeiouu"))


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


def is_urgent(text: str, prefs: Preferences) -> bool:
    text = text.strip()
    return bool(
        _address(text, prefs)
        or "?" in text
        or "¿" in text
        or (
            re.match(_QUESTION, _norm(text))
            and not _norm(text).startswith(("que lindo ", "que linda "))
        )
        or re.match(_COMMAND, _norm(text))
    )


def _price(sentence: str) -> tuple[tuple[str, str, str], Decimal] | None:
    m = _PRICE.fullmatch(_norm(sentence.strip(".! ")))
    if not m or bool(m[2]) == bool(m[4]):
        return None
    product, prefix, amount, suffix, context = m.groups()
    unit = prefix or suffix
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


class Engine:
    def __init__(self) -> None:
        self._prices: dict[tuple[str, str, str], tuple[Decimal, str, str, str]] = {}
        self._evidence: list[tuple[str, str, str]] = []
        self.reset()

    def reset(self) -> None:
        """Start a recording with the same project index but no live evidence."""
        self._live: dict[tuple[str, str, str], tuple[Decimal, str, str, str]] = {}
        self._lists: dict[str, list[str]] = {"tasks": [], "decisions": []}
        self._topic = ""
        self._listening = False

    def forget_prompt(self) -> None:
        self._topic = ""
        self._listening = False

    def set_context(self, entries: list[dict]) -> None:
        self._prices.clear()
        self._evidence.clear()
        self.reset()
        for entry in sorted(entries, key=lambda e: e["started_at"])[-40:]:
            for sentence in _sentences(entry["text"][:50000]):
                if 0 < len(sentence) <= 400 and re.search(
                    r"\b(?:decidimos|acordamos|resolvimos|queda pendiente|hay que)\b",
                    _norm(sentence),
                ):
                    self._evidence.append((sentence, entry["meeting_id"], entry["title"]))
                if parsed := _price(sentence):
                    key, amount = parsed
                    self._prices[key] = (amount, sentence, entry["meeting_id"], entry["title"])

        self._evidence = self._evidence[-500:]

    def process(self, text: str, prefs: Preferences) -> list[Card]:
        if not prefs.enabled:
            return []
        cards: list[Card] = []
        for sentence in _sentences(text):
            offset = _address(sentence, prefs)
            directed = bool(offset or self._listening)
            raw = sentence[offset:].strip(" ¿?!;.")
            self._listening = directed and not raw
            if not raw:
                if directed:
                    cards.append(Card("questions", "Here", "Te escucho.", urgent=True))
                continue
            trigger = directed or is_urgent(sentence, prefs)
            for card in self._detect(raw, sentence, prefs, trigger):
                if card.group:
                    cards = [old for old in cards if old.group != card.group]
                cards.append(replace(card, urgent=trigger, origin=sentence))
        return cards

    def _detect(self, raw: str, sentence: str, prefs: Preferences, trigger: bool) -> Iterator[Card]:
        text = _norm(raw)
        for category, title, pattern in _LISTS:
            if m := re.match(rf"^(?:{pattern})[: ,]+", text):
                items = self._lists[category]
                for item in re.split(r", |\s+y\s+(?=[a-z]+(?:ar|er|ir)\b)", raw[m.end() :]):
                    if item.strip() and item not in items:
                        items.append(item[:250])
                del items[:-40]
                if items:
                    yield Card(
                        category,
                        f"{title} · {len(items)}",
                        "\n".join(f"• {i}" for i in items),
                        group=category,
                    )
                return
        if card := numerical(text):
            yield card
            return
        if not trigger and (parsed := _price(sentence)):
            key, amount = parsed
            previous = self._live.get(key, self._prices.get(key))
            if not previous or amount != previous[0]:
                self._live[key] = (amount, sentence, "", "esta charla")
                if len(self._live) > 500:
                    del self._live[next(iter(self._live))]
                if previous:
                    _, quote, meeting, title = previous
                    yield Card(
                        "prices",
                        "¿Cambió el precio?",
                        f"{sentence}\nEn {title}: «{quote}»",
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
            yield Card("questions", "En el proyecto", "No encontré una cita para esa pregunta.")
            return
        if re.search(r"\b(?:clima|pronostico|va a llover|voy a salir|salimos a caminar)\b", text):
            if prefs.city and (prefs.web or trigger):
                yield _online("weather", "Clima", f"clima {prefs.city}", prefs)
            elif trigger:
                yield Card("weather", "Clima", "Indicá tu ciudad en los ajustes.")
            return
        if re.search(r"\b(?:tipo de cambio|cotizacion|cuanto (?:esta|vale) el dolar)\b", text):
            currency = re.search(r"\b(?:dolar(?: blue| mep| oficial)?|euro|real|usd|eur)\b", text)
            if currency:
                yield _online(
                    "exchange", "Tipo de cambio", f"cotización {currency[0]} en ARS", prefs
                )
            else:
                yield Card("exchange", "Tipo de cambio", "¿Qué moneda querés consultar?")
            return
        if re.match(r"^(?:donde (?:comer|cenar|almorzar)|recomendame |lugares para )", text):
            topic = raw.removeprefix("recomendame ")
            yield _online("places", "Lugares", f"{topic} {prefs.city}", prefs)
            return
        if m := re.match(
            r"^(?:que es|que significa|defini|explicame) (?:(?:un|una|el|la) )?", text
        ):
            self._topic = _query(raw[m.end() :])
            yield _online("concepts", "Concepto", self._topic, prefs)
            return
        if m := re.match(_COMMAND, text):
            topic = raw[m.end() :]
            if _norm(topic) in ("esto", "eso", "mas", "mas sobre eso"):
                topic = self._topic
            yield _online("search", "Búsqueda", topic, prefs)
            return
        if m := re.match(r"^(?:hablemos de|estamos hablando de|el tema es) ", text):
            self._topic = _query(raw[m.end() :])
        if trigger:
            yield Card(
                "questions",
                "Pregunta abierta",
                f"¿{raw}?\nPodés dejarla como pendiente para retomarla.",
                query=_query(raw) if prefs.ai else "",
            )
        elif re.search(
            r"\b(?:no sabemos|no esta claro|nadie sabe|falta definir|no decidimos)\b", text
        ):
            yield Card(
                "suggestions",
                "Para destrabarlo",
                "¿Quién puede confirmarlo y para cuándo?",
                query=_query(raw) if prefs.ai else "",
            )
