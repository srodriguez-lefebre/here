"""Replay changes against local project evidence, in the order they were said."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from here.intelligence.assistant_notes import Notes, normalized
from here.intelligence.assistant_types import Card
from here.intelligence.memory_changes import Change
from here.intelligence.memory_review import TargetedChange
from here.intelligence.memory_signals import _COMPLETION, _OPEN, _statement, parse

_IGNORE = set(
    "el la los las a al de del para por en con un una lo se le ya ayer hoy antes "
    "despues finalmente esta quedo que falta hay mi nos y es".split()
)
_ACTIONS = re.compile(
    r"\b(?:(confirm|revis|envi|entreg|imprim|reserv|firm|compr|llam|pag|prepar|prob|ped|"
    r"mand|cerr|termin|complet|hac|resolv|arregl|coordin|habl|gestion|sac|sub|actualiz|"
    r"pas|dej|solicit|agend|contact)(?:ar|er|ir|u?e|i|o|amos|imos|aron|ieron|ad[oa]s?|id[oa]s?)"
    r"|hice|hizo|hicimos|hech[oa]s?|resuelt[oa]s?|listos?)\b"
)
_GENERIC = {"cerr", "termin", "complet", "hac", "resolv", "dej", "qued", "list", "hech", "pas"}
_SYNONYMS = ({"envi", "mand"}, {"ped", "solicit"}, {"reserv", "agend"}, {"llam", "contact"})


def _terms(value: str) -> set[str]:
    return {
        w
        for w in re.findall(r"\w+", normalized(value))
        if w not in _IGNORE and not _ACTIONS.fullmatch(w)
    }


def _action(value: str) -> str:
    generic = ""
    for match in _ACTIONS.finditer(normalized(value)):
        stem = match[1] or ("resolv" if match[0].startswith("resuelt") else "hac")
        if stem not in _GENERIC:
            return stem
        generic = generic or stem
    return generic


def _compatible_action(verb: str, action: str) -> bool:
    return (
        not verb
        or not action
        or verb in _GENERIC
        or action in _GENERIC
        or verb == action
        or any({verb, action} <= group for group in _SYNONYMS)
    )


_OBLIGATION = re.compile(
    r"\b(?:hay que|habria que|tengo que|tenemos que|debo|deben?|faltan?|quedan? por|"
    r"pendientes?|voy a|vamos a)\b"
)
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—―−", "-"))
_INCIDENTAL_TIME = re.compile(
    r"(?<![\w/-])(?:a las \d{1,2}(?::\d{2})?(?: ?(?:am|pm|hs?|horas?))?|"
    r"\d{1,2}:\d{2}|(?:el |para el )?\d{1,2} de "
    r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|"
    r"octubre|noviembre|diciembre)(?: (?:de|del) \d{4})?)(?![\w/-])",
    re.I,
)
_IDENTIFIER = re.compile(r"\b(?=[a-z0-9/-]*\d)[a-z0-9]+(?:[/-][a-z0-9]+)*\b")
_MORNING = re.compile(r"\b(?:esta|a la|de la|por la) mañana\b")
_FUTURE_DATE = re.compile(r"\b(?:pasado mañana|mañana|que viene|entrante|proxim[oa]s?)\b")
_FUTURE_RELATIVE = re.compile(r"\b(?:despues|luego|pronto|en breve)\b")
_WEEKDAY = r"(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo)"
_PAST_TIME = re.compile(
    rf"\b(?:ya|ayer|recien|hace un rato|(?:el {_WEEKDAY}|la semana|el mes) pasad[oa])\b"
)
_DAY_START = re.compile(rf"^el {_WEEKDAY}\b")
_DEADLINE = re.compile(
    rf"\bpara (?:pasado mañana|mañana|(?:el |la )?(?:{_WEEKDAY}|semana|mes) (?:que viene|entrante)"
    rf"|(?:el |la )?proxim[oa] (?:{_WEEKDAY}|semana|mes))$"
)
_STATUS = {
    "done": re.compile(
        r"\b(?:(?:qued[oó]|quedaron|está|están|fue|fueron|he|ha|hemos|han|ya|"
        r"dimos por|damos por|salieron|sali[oó])\s+"
        r"(?:resuelt|cerrad|hech|terminad|completad|confirmad|enviad|mandad|entregad|"
        r"revisad|firmad|pagad|impres|pedid|reservad|preparad|probad|list|encaminad)[oa]s?|"
        rf"salieron|sali[oó]|hice|hicimos|hizo|{_COMPLETION})\b",
        re.I,
    ),
    "cancel": re.compile(r"\b(?:cancel|descart|no hace falta\b|suspend|anul)", re.I),
    "reopen": re.compile(r"\b(?:reabr|volv|otra vez\b|de nuevo\b|pendiente)", re.I),
}


def _overlap(left: set[str], right: set[str]) -> bool:
    return not left.isdisjoint(right) or any(
        min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))
        for a in left
        for b in right
    )


def _missing_qualifier(text: str, other: set[str]) -> bool:
    """Keep names exact but allow descriptive variants like café/cafetera."""
    words = re.findall(r"\w+", text)
    names = {normalized(w) for w in words[1:] if w[0].isupper()}
    qualified = re.findall(r"\b(?:de|del|para)\s+(?:(?:el|la|los|las)\s+)?(\w+)", normalized(text))
    # A passive or unprefixed completion may have no parsed object. Check
    # modifiers immediately following the shared noun in either description.
    keys = [normalized(word) for word in words]
    adjacent = {
        modifier
        for noun, modifier in zip(keys, keys[1:])
        if noun in other
        and modifier not in {"fue", "fueron", "estan", "quedaron", "ha", "han", "salio", "salieron"}
    }
    qualifiers = (names | set(qualified) | adjacent) & _terms(text)
    return any(w in names or not _overlap({w}, other) for w in qualifiers - other)


def _object_text(text: str) -> str:
    """Keep compound IDs intact and ignore incidental times in object comparisons."""
    return _INCIDENTAL_TIME.sub(" ", text.translate(_DASHES))


def _identifiers(text: str) -> set[str]:
    return set(_IDENTIFIER.findall(normalized(text)))


def _prospective(raw: str) -> bool:
    text = normalized(raw)
    # The caller has already verified the completion predicate.
    if _PAST_TIME.search(text):
        return False
    if _MORNING.search(text):
        # A daypart can also qualify a future date ("mañana por la mañana").
        timing = _MORNING.sub(" ", _DEADLINE.sub("", text))
        return bool(_FUTURE_DATE.search(timing))
    if _FUTURE_DATE.search(text) or _FUTURE_RELATIVE.search(text):
        # Only a trailing deadline can qualify an already completed action.
        deadline = _DEADLINE.search(text)
        if not deadline:
            return True
        before = text[: deadline.start()]
        if _FUTURE_DATE.search(before) or _FUTURE_RELATIVE.search(before):
            return True
        return not (
            re.search(r"\b(?:hice|hizo|salieron)\b", before)
            or any(m[0].startswith(("fue ", "fueron ")) for m in _STATUS["done"].finditer(before))
            or any(
                raw[m.end() - 1] in "éíóÉÍÓ" or m[0].endswith(("aron", "ieron"))
                for m in _ACTIONS.finditer(before)
            )
        )
    return bool(_DAY_START.match(text) and re.search(r"\b\w+(?:amos|imos)\b", text))


def _compatible_object(target: set[str], reported: set[str]) -> bool:
    """Allow a shorter description but not competing modifiers of the same object."""

    def covered(words: set[str], other: set[str]) -> bool:
        return all(_overlap({word}, other) for word in words)

    return covered(target, reported) or covered(reported, target)


def valid_targeted_closure(quote: str, subject: str, target: str, kind: str = "done") -> bool:
    """Require affirmative evidence about the requested action and its object."""
    raw = _statement(quote)
    if not raw or kind not in _STATUS:
        return False
    # A stressed noun such as café is not evidence of a past-tense action.
    past_action = kind == "done" and any(
        match[0].endswith(("e", "i", "amos", "imos", "aron", "ieron"))
        or raw[match.end() - 1].lower() == "ó"
        for match in _ACTIONS.finditer(normalized(raw))
    )
    if not past_action and not _STATUS[kind].search(raw):
        return False
    # "No hace falta" is an explicit cancellation, not an outstanding obligation.
    intent = normalized(raw)
    if kind == "done" and _prospective(raw):
        return False
    if kind == "cancel":
        intent = intent.replace("no hace falta", "")
    if kind != "reopen" and _OBLIGATION.search(intent):
        return False
    parsed = parse(quote)
    if kind != "reopen" and (_OPEN.match(raw) or any(c.kind == "open" for c in parsed)):
        return False
    if kind == "done" and (_STATUS["cancel"].search(raw) or _STATUS["reopen"].search(raw)):
        return False
    action = _action(target)
    if any(not _compatible_action(_action(text), action) for text in (quote, subject)):
        return False
    quote, target = _object_text(quote), _object_text(target)
    if _identifiers(quote) != _identifiers(target):
        return False
    objects, evidence = _terms(target), _terms(quote)
    if not _overlap(objects, evidence):
        return False
    if _missing_qualifier(target, evidence) and _missing_qualifier(quote, objects):
        return False
    return all(
        _compatible_object(objects, terms)
        for c in parsed
        if c.kind == "done" and (terms := _terms(_object_text(c.subject)))
    )


def _match(subject: str, choices: list[str], quote: str = "") -> str | None:
    """Prefer an exact object. Never close two tasks on the same weak cue."""
    subject = _object_text(subject)
    words = _terms(subject)
    if not words:
        return None
    verb = _action(subject) or _action(quote)
    ids = _identifiers(subject)
    possible = [
        s
        for s in choices
        if words <= _terms(candidate := _object_text(s)) and ids == _identifiers(candidate)
    ]
    if verb and verb not in _GENERIC:
        strict = [s for s in possible if _action(s) == verb]
        if strict:
            possible = [s for s in strict if _terms(_object_text(s)) == words] or strict
        elif len(possible) == 1:
            # A synonym may confirm a unique object, never break a tie.
            action = _action(possible[0])
            if not _compatible_action(verb, action):
                return None
    return possible[0] if len(possible) == 1 else None


@dataclass
class Memory:
    facts: dict[tuple[str, str], tuple[Change, str]] = field(default_factory=dict)
    closed: dict[str, str] = field(default_factory=dict)

    def copy(self) -> Memory:
        return Memory(self.facts.copy(), self.closed.copy())

    def apply(self, change: Change, notes: Notes, source: str = "", mid: str = "") -> bool:
        """Return whether this changed the list of open items."""
        kind, subject = change.kind, change.subject.strip(" .")
        if not subject:
            return False
        target = change.target if isinstance(change, TargetedChange) else ""
        if isinstance(change, TargetedChange) and (
            not target.strip()
            or kind not in ("done", "cancel", "reopen")
            or not valid_targeted_closure(change.quote, subject, target, kind)
        ):
            return False
        if kind in ("done", "cancel"):
            if target and target not in notes.tasks and target not in notes.prior:
                return False
            commitments = {
                item.subject: k for k, (item, _) in self.facts.items() if k[0] == "commitment"
            }
            resolved = target if target in commitments else None
            if not target:
                resolved = _match(subject, list(commitments), change.quote)
            if resolved:
                del self.facts[commitments[resolved]]
            key = target or _match(
                subject, [*notes.tasks, *notes.prior, *notes.candidates], change.quote
            )
            if not key:
                return False
            owner = notes.prior.pop(key, "")
            if key in notes.tasks:
                notes.tasks.remove(key)
            notes.candidates.pop(key, None)
            self.closed[key] = owner
            if len(self.closed) > 80:
                del self.closed[next(iter(self.closed))]
            if not source:
                notes.completed += 1
            return True
        if kind in ("open", "reopen"):
            if kind == "reopen":
                previous = target or _match(subject, list(self.closed))
                if not previous or previous not in self.closed:
                    return False
                subject = previous
                source = self.closed.pop(previous) or source
            if any(normalized(s) == normalized(subject) for s in (*notes.tasks, *notes.prior)):
                return False
            if source:
                notes.index_task("Pendiente: " + subject, source)
            else:
                notes.tasks.append(subject[:250])
                del notes.tasks[:-40]
            return True

        topic = normalized(subject) if kind == "commitment" else " ".join(sorted(_terms(subject)))
        fact_key = (kind, topic or normalized(subject))
        self.facts.pop(fact_key, None)
        self.facts[fact_key] = (change, mid)
        if len(self.facts) > 160:
            del self.facts[next(iter(self.facts))]
        return False

    def recall(self, text: str) -> Card | None:
        kind = ""
        topic = ""
        if re.fullmatch(r"(?:que|cuales) (?:decidimos|acordamos|decisiones tomamos)", text):
            kind = "decision"
        elif re.fullmatch(r"que compromisos (?:asumimos|tenemos|quedan|hay)", text):
            kind = "commitment"
        elif re.fullmatch(
            r"(?:cual es|cuanto (?:es|era|quedo|tenemos de)|en cuanto quedo)"
            r" (?:el )?presupuesto(?: (?:final|actual))?",
            text,
        ):
            kind = "budget"
        elif m := re.fullmatch(
            r"quien (?:se encarga|es (?:el |la )?responsable|quedo a cargo) del? (.+)", text
        ):
            kind, topic = "owner", m[1]
        elif m := re.fullmatch(
            r"(?:cuando (?:es|queda|quedo|era)|para cuando (?:queda|quedo|es)|"
            r"cual es la fecha de) (.+)",
            text,
        ):
            kind, topic = "date", m[1]
        elif m := re.fullmatch(r"que (?:decidimos|acordamos) (?:sobre|para) (.+)", text):
            kind, topic = "decision", m[1]
        if not kind:
            return None
        results = [
            record
            for (category, key), record in self.facts.items()
            if category == kind and (not topic or _terms(topic) <= _terms(key))
        ]
        if not results:
            return None
        change, mid = results[-1]
        if kind in ("decision", "commitment") and not topic:
            title = "Decisiones" if kind == "decision" else "Compromisos"
            return Card(
                "decisions" if kind == "decision" else "tasks",
                title,
                "\n".join(f"• {item.quote}" for item, _ in results[-12:]),
                quote=change.quote if len(results) == 1 else "",
                meeting_id=mid if len(results) == 1 else "",
            )
        return Card(
            "questions",
            "En el proyecto" if mid else "En esta charla",
            change.quote,
            quote=change.quote,
            meeting_id=mid,
        )
