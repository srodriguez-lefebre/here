"""Local action items from the current recording and its project snapshot."""

import re
from dataclasses import replace

from here.intelligence.assistant_types import Card
from here.intelligence.memory_signals import task_items, uncertain

_TASK = re.compile(
    r"^(?:pendientes?|tarea:|hay que|tenemos que|tengo que|falta|queda pendiente)[: ,]+"
)
_ASSIGNED = re.compile(
    r"^(?!(?:no|si|quizas|nadie|quien|que|cuando|como|donde) )"
    r"[a-zñ]+(?: [a-zñ]+)? (?:debe(?:ra)?|tiene que|se encarga de|se ocupa de) "
    r"([a-zñ]+(?:ar|er|ir) .+)$"
)
_DONE = re.compile(
    r"^(?:marca(?:me)? como (?:hecho|listo|completado)[: ,]+|"
    r"(?:(?!(?:no|si|quizas?|tampoco|nunca) )[a-zñ]+ )?ya (?:se )?|"
    r"listo[, :]+|hecho[: ,]+|completado[: ,]+|termine de "
    r"|terminamos de )(.+)$"
)
_IMPLICIT_TASK = re.compile(
    r"^(?:(?:yo )?me (?:encargo|ocupo|comprometo) (?:de |a )|"
    r"(?:[a-zñ]+ ){1,2}se (?:encarga de|ocupa de|compromete a) |"
    r"(?:(?:yo )?voy a |(?:nosotros )?vamos a )(?=enviar|llamar|revisar|preparar|"
    r"reservar|confirmar|pedir|entregar|presentar|comprar|cotizar|actualizar)|"
    r"nos (?:queda|falta) (?:por )?|"
    r"(?:queda|quedo) (?:por|en) )"
    r"([a-zñ]+(?:ar|er|ir) .+)$"
)
_DUE = re.compile(
    r" (?:para )?(?:hoy|ma[ñn]ana|el (?:lunes|martes|miercoles|jueves|viernes|sabado|domingo))$"
)
_TIME_WORDS = set(
    "hoy mañana pasado lunes martes miercoles jueves viernes sabado domingo enero febrero marzo "
    "abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
)
_DECISION = re.compile(r"^(?:decision|decidimos|acordamos|resolvimos|quedamos en)[: ,]+")
_REMINDER = re.compile(
    r"^(?:(?:eh|bueno|bien|che|no|si),\s*)*"
    r"(?:(?:no (?:me acuerdo|recuerdo)|recordame|decime) (?:de )?)?"
    r"(?:cuando|cuanto)(?:,\s*(?:cuando|cuanto))? (?:es|era|sera|queda|quedo|va a ser) "
    r"(.{2,65})$"
)
# Only strip conversational starts for full task questions. Never change
# the original wording of a commitment or search for mentions mid-sentence.
_RECALL_START = re.compile(
    r"^(?:(?:che|bueno|bien|despues|entonces|no,)[, ]+¿?){0,3}"
    r"(?:(?:no se|no recuerdo|no me acuerdo|recordame|decime)[, ]+¿?(?:si )?){0,2}"
    r"(?:que,? (?=que ))?"
)
_RECALL = re.compile(
    r"(?:(?:que|cuanto) (?:mas )?(?:nos )?(?:falta(?: cerrar| hacer| resolver)?"
    r"|(?:queda|resta)(?: pendiente| (?:por )?(?:hacer|cerrar|resolver))?)"
    r"|(?:que |cuales son (?:las |los ))(?:tareas?(?: o los pendientes)?|pendientes?)"
    r"(?: (?:que )?(?:nos )?(?:quedan?|faltan|restan|tenemos|hay)"
    r"(?: pendientes?| (?:por |para )?(?:trabajar|hacer|cerrar|resolver))?)?"
    r"|hay algo mas (?:para|por) (?:hacer|cerrar|resolver)"
    r"|(?:hay|tenemos|nos queda) (?:algun |algo |un )?pendiente"
    r"|que (?:tenemos|quedo|nos quedo) pendiente"
    r"|(?:nos )?queda algo (?:pendiente|por (?:hacer|cerrar|resolver))"
    r"|(?:hay|tenemos|nos quedan) pendientes)"
    r"(?: (?:en |de |para )?(?:esta|la) (?:reunion|charla)| hoy| por esta parte)?$"
)


def normalized(text: str) -> str:
    return text.lower().translate(str.maketrans("áéíóúü", "aeiouu"))


def task_details_supported(line: str, fragments: tuple[str, ...]) -> bool:
    """Reject conspicuous unsupported names, calendar terms and numbers on one task.

    This is a conservative precheck, not a semantic verification of attribution.
    """
    details = set()
    for token in re.findall(r"\w+", line):
        word = normalized(token)
        if token[0].isupper() or word in _TIME_WORDS or any(c.isdigit() for c in token):
            details.add(word)
    return any(details.issubset(re.findall(r"\w+", normalized(s))) for s in fragments)


def decision_key(item: str) -> tuple[str, str] | None:
    """Only compare explicit assignments with a common subject and action."""
    item = normalized(item).strip(". ")
    if m := re.fullmatch(r"(usar|elegir|comprar|contratar|poner) (.{1,50}) para (.{2,65})", item):
        return (m[1] + " para " + m[3], m[2])
    if m := re.fullmatch(
        r"(?:que )?(.{2,65}?) (?:va a ser|sera|queda|es|va a quedar) (.{1,50})", item
    ):
        return (m[1], m[2])
    if m := re.fullmatch(
        r"(.{2,65}) (el (?:lunes|martes|miercoles|jueves|viernes|sabado|domingo)"
        r"|a las \d{1,2}(?::\d{2})?)",
        item,
    ):
        return (m[1], m[2])
    return None


def task_request(raw: str) -> bool:
    text = normalized(raw)
    return bool(
        _RECALL.fullmatch(_RECALL_START.sub("", text, count=1))
        or re.match(
            r"^(?:pendientes?:|tarea:|marca(?:me)? como (?:hecho|listo|completado)\b)", text
        )
    )


def _done_forms(task: str) -> set[str]:
    verb, _, obj = normalized(task).partition(" ")
    stem = verb[:-2]
    if not verb.endswith(("ar", "er", "ir")):
        return set()
    forms = {
        stem + s
        for s in (("e", "amos", "o", "ado") if verb.endswith("ar") else ("i", "imos", "io", "ido"))
    }
    forms.update(
        {
            "hacer": ("hice", "hicimos", "hecho"),
            "pedir": ("pedi", "pedimos", "pidio"),
            "cerrar": ("cerre", "cerramos"),
            "escribir": ("escrito",),
            "pagar": ("pague",),
            "reservar": ("reserve",),
        }.get(verb, ())
    )
    return {f"{form} {obj}".strip() for form in forms}


class Notes:
    def __init__(self, project: "Notes | None" = None) -> None:
        self.tasks: list[str] = []
        self.prior: dict[str, str] = project.prior.copy() if project else {}
        self.task_sources: dict[str, tuple[str, str]] = {}
        self.candidates: dict[str, str] = {}
        self.completed = 0
        self.decisions: dict[str, str] = {}
        self.previous: dict[str, tuple[str, str, str, str]] = {}

    def index(self, sentence: str, meeting: str, title: str) -> None:
        if m := _DECISION.match(normalized(sentence)):
            if pair := decision_key(sentence[m.end() :]):
                self.previous[pair[0]] = (pair[1], sentence, meeting, title)
                if len(self.previous) > 500:
                    del self.previous[next(iter(self.previous))]

    def _close(self, text: str, done: str) -> bool:
        matched = []
        for item in [*self.tasks, *self.prior]:
            action = normalized(item)
            if owner := _ASSIGNED.fullmatch(action):
                action = owner[1]
            if (
                done in _done_forms(_DUE.sub("", action))
                or done in _done_forms(action)
                or (not text.startswith("ya ") and done == action)
            ):
                matched.append(item)
        if len(matched) != 1:
            return False
        item = matched[0]
        if item in self.prior:
            del self.prior[item]
        else:
            self.tasks.remove(item)
        return True

    def index_task(self, sentence: str, source: str, meeting: str = "") -> None:
        """Replay explicit statements in order, without treating questions as work."""
        raw = sentence.strip(" !;.")
        text = normalized(raw)
        if "?" in sentence or "¿" in sentence or _RECALL.fullmatch(_RECALL_START.sub("", text)):
            return
        if done := _DONE.match(text):
            if not uncertain(raw):
                self._close(text, done[1])
            return
        if task := _TASK.match(text):
            items = task_items(raw[task.end() :], explicit=text.startswith(("pendiente", "tarea:")))
        elif _ASSIGNED.fullmatch(text) and not uncertain(raw):
            items = [raw]
        else:
            return
        for item in items:
            if not item or len(item) > 250:
                continue
            previous = next((s for s in self.prior if normalized(s) == normalized(item)), None)
            if previous:
                del self.prior[previous]
                self.task_sources.pop(previous, None)
            if meeting:
                self.task_sources[item] = (sentence, meeting)
            self.prior[item] = source
            if len(self.prior) > 40:
                oldest = next(iter(self.prior))
                del self.prior[oldest]
            self.task_sources = {k: v for k, v in self.task_sources.items() if k in self.prior}

    def _pending(self, *, recall: bool = False) -> Card:
        groups: dict[str, list[str]] = {}
        if recall:
            for item, source in self.prior.items():
                groups.setdefault(source, []).append(item)
        title = f"Pendientes · {len(self.tasks) + (len(self.prior) if recall else 0)}"
        if self.completed:
            title += f"   /   {self.completed} resuelto" + ("s" if self.completed != 1 else "")
        lines = [f"• {item}" for item in self.tasks]
        for source, items in groups.items():
            lines.append(source)
            lines.extend(f"• {item}" for item in items)
        body = "\n".join(lines)
        empty = "No tengo pendientes abiertos en esta reunión."
        if recall:
            empty = "No tengo pendientes registrados en la reunión ni en el proyecto."
        return Card("tasks", title, body or empty, group="tasks", includes_prior=recall)

    def process(
        self, raw: str, sentence: str, project: "Notes", *, use_context: bool = False
    ) -> Card | None:
        text = normalized(raw)
        if _RECALL.fullmatch(_RECALL_START.sub("", text, count=1)):
            card = self._pending(recall=True)
            if use_context and self.candidates:
                return replace(
                    card, query="¿Qué pendientes quedan?", context=tuple(self.candidates.values())
                )
            return card
        if reminder := _REMINDER.fullmatch(text):
            # Only a decision with the requested subject can answer a reminder.
            # A newer task mentioning that subject is not a replacement agreement.
            topic = reminder[1]
            previous = self.previous.get(topic) or project.previous.get(topic)
            if previous:
                _, quote, meeting, source = previous
                return Card(
                    "questions",
                    "En el proyecto" if meeting else "En esta charla",
                    f"{source} · «{quote}»",
                    quote=quote,
                    meeting_id=meeting,
                )
        if "?" in sentence or "¿" in sentence:
            return None
        if m := _DONE.match(text):
            if uncertain(raw):
                return None
            done = m[1]
            for task in list(self.candidates):
                if done == task or done in _done_forms(task):
                    del self.candidates[task]
            prior_count = len(self.prior)
            if self._close(text, done):
                self.completed += 1
                return self._pending(recall=len(self.prior) != prior_count)
        if m := _TASK.match(text):
            for item in task_items(
                raw[m.end() :], explicit=text.startswith(("pendiente", "tarea:"))
            ):
                item = item.strip()[:250]
                if item and normalized(item) not in map(normalized, self.tasks):
                    self.candidates.pop(_DUE.sub("", normalized(item)), None)
                    for prior in list(self.prior):
                        if normalized(item) == normalized(prior):
                            del self.prior[prior]
                    self.tasks.append(item)
            del self.tasks[:-40]
            return self._pending()
        if (
            use_context
            and len(raw) <= 160
            and raw.isprintable()
            and not uncertain(raw)
            and not re.search(r"\b(?:no|quizas|tampoco|tal vez|si)\b", text)
            and (match := _IMPLICIT_TASK.fullmatch(text))
        ):
            task = _DUE.sub("", match[1])
            if task not in {_DUE.sub("", normalized(item)) for item in self.tasks}:
                self.candidates[task] = raw
                if len(self.candidates) > 8:
                    del self.candidates[next(iter(self.candidates))]
        if m := _DECISION.match(text):
            item = raw[m.end() :][:250]
            pair = decision_key(item)
            key = pair[0] if pair else normalized(item)
            previous = self.previous.get(key, project.previous.get(key))
            self.decisions[key] = item
            if len(self.decisions) > 40:
                del self.decisions[next(iter(self.decisions))]
            quote = meeting = ""
            title = f"Decisiones · {len(self.decisions)}"
            body = "\n".join(f"• {value}" for value in self.decisions.values())
            if pair:
                self.index(sentence, "", "esta charla")
                if previous and previous[0] != pair[1]:
                    _, quote, meeting, source = previous
                    title = "¿Cambió la decisión?"
                    body += f"\nEn {source}: «{quote}»"
            return Card(
                "decisions", title, body, group="decisions", quote=quote, meeting_id=meeting
            )
        return None
