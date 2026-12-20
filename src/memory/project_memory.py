"""Local extractive memory. Each result retains its unmodified source sentence."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import islice

from here.intelligence.assistant_local_numbers import spoken_numbers

TEMPLATES = {
    "General": "Temas\nDecisiones\nTareas\nBloqueos\nCambios",
    "Seguimiento": "Decisiones\nTareas\nBloqueos",
    "Entrevista": "Preguntas\nRespuestas\nTemas",
    "Ideas": "Propuestas\nPreguntas\nTareas",
    "Personal": "Temas\nPendientes",
    "Técnica": "Bloqueos\nCambios\nDecisiones",
}
_GROUPS = {
    "Decisión": "decisión decisiones decidimos decidieron acordamos acuerdo aprobado aprobamos",
    "Tarea": "debe deberá deben hay-que tarea tareas pendiente pendientes encarga encargó falta "
    "responsable responsables plazo plazos asignamos compromiso entregaré enviaré",
    "Bloqueo": "bloqueo bloquea bloqueado bloqueada bloqueos traba frena impide problema obstáculo",
    "Cambio": "cambio cambios cambiamos modificamos reemplazamos postergamos actualizamos",
    "Propuesta": "propuesta propuestas idea ideas podríamos propongo proponemos sugerencia",
    "Pregunta": "pregunta preguntas dudas",
    "Tema": "tema temas respuestas",
}
_CONCEPTS = [
    *_GROUPS.values(),
    "dinero costo costos precio precios cuesta presupuesto gasto gastos importe valor tarifa",
    "tiempo fecha fechas vencimiento entrega cronograma calendario cuándo",
    "reunión encuentro charla llamada cita",
    "equipo gente personas participantes integrantes",
    "cliente comprador usuario consumidor",
    "error falla bug defecto incidente",
    "lanzamiento publicación despliegue release",
    "seguridad privacidad confidencialidad",
]
_STOP = set(
    "a al ante con cuando de del desde donde el ella en entre es esta este esto estos fue ha "
    "hay la las lo los mas me mi muy no nos o para por que quien se si sin sobre son su sus te "
    "un una unas unos y ya como cual cuanto acerca cuales eso esa vamos tambien tiene "
    "tener ahora todo entonces asi ahi cada algo pero puede bien todos les quiero saber".split()
)
_GREETING = re.compile(
    r"^(?:[¡¿!?,.\s]*)(?:hola(?:\s+a\s+tod[ao]s)?|buen(?:os)?\s+d[ií]as?|buenas"
    r"(?:\s+(?:tardes|noches))?|c[oó]mo\s+(?:andan|est[aá]n|est[aá]s|va)|"
    r"me\s+(?:escuchan|oyen)|qu[eé]\s+tal|todo\s+bien|gracias|bienvenid[oa]s?)"
    r"(?=$|[\s.,!?:;])[,.:;!?\s]*",
    re.I,
)


def _normalize(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text.casefold())
        if not unicodedata.combining(char)
    )


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", _normalize(text))


def _sentences(text: str):
    for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", text.strip()):
        sentence = sentence.strip()
        while match := _GREETING.match(sentence):
            sentence = sentence[match.end() :]
        if len(re.sub(r"\W", "", sentence)) >= 3:
            yield sentence


_TITLE_LEAD = re.compile(
    r"^(?:(?:bueno|bien|eh+|este(?=,)|ta|entonces|dale|a ver|vamos a empezar|"
    r"probando(?: otra cosa)?|prueba de (?:audio|sonido|micrófono))(?=[,.\s]|$)[,.\s]*)+",
    re.I,
)
_CALCULATION = re.compile(
    r"(?:^|\bcuanto (?:es|son|da|seria) |\bcalcula(?:me)? )"
    r"\d+(?:[.,]\d+)?\s*(?:por|sobre|entre|mas|menos|dividido(?: por)?|[+*/x-])\s*\d"
)
_TOPIC_LEAD = re.compile(
    r"^(?:no (?:se|recuerdo|me acuerdo) )?(?:cual|como|cuando|cuanto|que) "
    r"(?:era|es|son|sera|fue) (?:(?:el|la|los|las) )?"
)


def auto_title(text: str) -> str:
    """Rank early topic phrases locally, including while the transcript is growing."""
    candidates: list[tuple[str, set[str]]] = []
    frequency: Counter[str] = Counter()
    calculations = 0
    # This also runs on the GUI thread for each confirmed fragment.
    for sentence in islice(_sentences(text[:6000]), 32):
        phrase = _TITLE_LEAD.sub("", sentence.strip(" .!?¿¡")).strip(" ,¿¡")
        normalized = _normalize(phrase)
        numbers = spoken_numbers(normalized)
        if _CALCULATION.search(numbers):
            calculations += 1
            continue
        if match := _TOPIC_LEAD.match(normalized):
            phrase = phrase[match.end() :]
            numbers = numbers[match.end() :]
        terms = {w for w in re.findall(r"[^\W\d_]{4,}", numbers) if w not in _STOP}
        if not terms or normalized.endswith((" y", " o", " de", " que")):
            continue
        candidates.append((phrase, terms))
        frequency.update(terms)

    if not candidates:
        return "Cálculos" if calculations else ""

    def score(item: tuple[str, set[str]]) -> float:
        phrase, terms = item
        repeated = sum(min(frequency[word] - 1, 3) for word in terms)
        focus = 1 if _kind(phrase) in ("Decisión", "Tarea", "Bloqueo") else 0
        lead = 0.5 if re.match(r"(?i)^(?:revisemos|hablemos|tratemos|analicemos)\b", phrase) else 0
        return repeated / math.sqrt(len(terms)) + focus + lead - max(0, len(phrase) - 60) / 40

    phrase, _ = max(candidates, key=score)
    if calculations >= 2 and calculations * 3 >= len(candidates):
        # Combine a recurring activity with topics actually present in the transcript.
        subjects = "costos precios presupuesto entrega clima ventas gastos inversión plazos".split()
        topics = sorted(subjects, key=lambda s: frequency[_normalize(s)], reverse=True)
        topics = [s for s in topics if _normalize(s) in frequency]
        if len(topics) >= 2:
            return f"Cálculos, {topics[0]} y {topics[1]}"
        if topics:
            return "Cálculos y " + topics[0]
        return "Cálculos y consultas"
    title = phrase[:1].upper() + phrase[1:]
    return title if len(title) <= 80 else title[:79].rsplit(" ", 1)[0] + "…"


def auto_tags(text: str) -> list[str]:
    counts = Counter(
        word
        for sentence in _sentences(text)
        for word in _words(sentence)
        if len(word) > 3 and word not in _STOP
    )
    return [word for word, _ in counts.most_common(5)]


_KINDS = {
    word: kind for kind, group in _GROUPS.items() for word in _words(group) if word not in _STOP
}


def _kind(sentence: str) -> str:
    words = _words(sentence)
    if sentence.endswith("?"):
        return "Pregunta"
    if re.search(
        r"\b(hay que|tiene[n]? que|me encargo|queda a cargo|voy a)\b", _normalize(sentence)
    ):
        return "Tarea"
    return next((_KINDS[word] for word in words if word in _KINDS), "Tema")


def summarize(text: str) -> str:
    sentences = list(dict.fromkeys(_sentences(text)))
    priority = sorted(range(len(sentences)), key=lambda i: _kind(sentences[i]) == "Tema")
    return " ".join(sentences[i] for i in sorted(priority[:4]))


@dataclass(frozen=True)
class Evidence:
    meeting_id: str
    revision_id: str
    segment_id: str | None
    date: str
    title: str
    text: str
    kind: str
    start_ms: int | None
    ordinal: int

    @property
    def assignment(self) -> str:
        if self.kind != "Tarea":
            return ""
        owner = re.search(
            r"^([A-ZÁÉÍÓÚÑ][\w-]+(?: [A-ZÁÉÍÓÚÑ][\w-]+)?) "
            r"(?:debe|deberá|tiene que|se encarga de)\b",
            self.text,
        )
        due = re.search(
            r"\b(?:para |antes de[l ]+|el )?(?:lunes|martes|miércoles|jueves|viernes|"
            r"sábado|domingo|mañana|hoy|\d{1,2}/\d{1,2}(?:/\d{2,4})?)\b",
            self.text,
            re.I,
        )
        fields = []
        if owner and owner.group(1).casefold() not in _STOP | {"él", "alguien", "usted"}:
            fields.append("A cargo · " + owner.group(1))
        if due:
            fields.append("Plazo · " + due.group())
        return "   /   ".join(fields)

    @property
    def source(self) -> str:
        parts = [self.date[:10] or "Sin fecha", self.title or self.meeting_id]
        if self.segment_id is not None:
            parts.append(f"Fragmento {self.ordinal + 1}")
        if self.start_ms is not None:
            minutes, seconds = divmod(self.start_ms // 1000, 60)
            parts.append(f"{minutes:02d}∶{seconds:02d}")
        return "  ·  ".join(filter(None, parts))


def _visible(segment, marks) -> bool:
    if not marks:
        return True
    start, end = segment.start_ms, segment.end_ms
    if start is None or end is None or not 0 <= start < end:
        return False
    for mark in marks:
        try:
            left, right = float(mark["start"]), float(mark["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if not (0 <= left < right and math.isfinite(right)):
            return False
        if left * 1000 < end and right * 1000 > start:
            return False
    return True


def _concepts(glossary: str) -> dict[str, str]:
    groups = {
        word: str(i) + "-concept"
        for i, group in enumerate(_CONCEPTS)
        for word in _words(group)
        if word not in _STOP
    }
    for line in glossary.splitlines():
        if re.search(r"[=:]", line):
            terms = [word for word in _words(line) if word not in _STOP]
            if terms:
                key = groups.get(terms[0], terms[0])
                groups.update(dict.fromkeys(terms, key))
    return groups


def collect(store, project_id: str) -> list[Evidence]:
    """Materialize active, project-scoped passages. Never fall back across redactions."""
    rows: list[Evidence] = []
    for metadata, detail in store.iter_project(project_id):
        meeting = detail.meeting
        identity = meeting.id
        active = meeting.active_revision_id
        if not active:
            continue
        private = [mark for mark in metadata.get("highlights", []) if mark.get("private")]
        title = meeting.title if not private else ""
        date = meeting.started_at or ""
        segments = [item for item in detail.segments if item.revision_id == active]
        for segment in segments:
            if _visible(segment, private):
                for sentence in _sentences(segment.text):
                    rows.append(
                        Evidence(
                            identity,
                            active,
                            segment.id,
                            date,
                            title,
                            sentence,
                            _kind(sentence),
                            segment.start_ms,
                            segment.ordinal,
                        )
                    )
        if not segments and not private:
            for revision in detail.revisions:
                if revision.id == active:
                    for sentence in _sentences(revision.raw_text):
                        rows.append(
                            Evidence(
                                identity,
                                active,
                                None,
                                date,
                                title,
                                sentence,
                                _kind(sentence),
                                None,
                                0,
                            )
                        )
    return sorted(rows, key=lambda row: (row.date, row.meeting_id, row.ordinal))


def search(rows: list[Evidence], question: str, glossary: str) -> list[Evidence]:
    """Rank by inverse document frequency over local concepts and glossary aliases."""
    concepts = _concepts(glossary)

    def terms(text):
        return {concepts.get(w, w) for w in _words(text) if w not in _STOP}

    query = terms(question)
    matches = [(row, query & terms(row.text)) for row in rows]
    counts = Counter(word for _, common in matches for word in common)
    scores = {word: 1 + math.log(len(rows) / count) for word, count in counts.items()}
    ranked = sorted(
        ((row, sum(scores[w] for w in common)) for row, common in matches if common),
        key=lambda pair: (pair[1], pair[0].date),
        reverse=True,
    )
    return [row for row, _ in ranked]


def digest(rows: list[Evidence], project: dict) -> list[Evidence]:
    """Pick representative excerpts per meeting in the requested section order."""
    template = project.get("template") or project.get("goal") or "General"
    if template == "General":
        template = project.get("goal", "General")
    if template == "Trabajo":
        template = "General"
    template = TEMPLATES.get(template, template)
    kinds = list(dict.fromkeys(_KINDS[word] for word in _words(template) if word in _KINDS))
    if not kinds:
        matches = search(rows, template, project.get("glossary", ""))
        if matches:
            return matches
        kinds = list(_GROUPS)
    seen: set[tuple[str, str]] = set()
    selected = []
    for kind in kinds:
        for row in rows:
            key = (row.meeting_id, row.kind)
            if row.kind == kind and key not in seen:
                selected.append(row)
                seen.add(key)
    covered = {row.meeting_id for row in selected}
    for row in rows:
        if row.meeting_id not in covered:
            selected.append(row)
            covered.add(row.meeting_id)
    return selected
