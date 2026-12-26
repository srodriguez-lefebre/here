"""Conservative Spanish meeting changes from one confirmed sentence at a time."""

import re

from here.intelligence.memory_changes import Change

_SENSITIVE = re.compile(
    r"@|://|www\.|\\|\b(?:sk-|password|token|secret\w*|contrase[ñn]a|clave|api[_ -]?key|"
    r"dni|tarjeta|privad[oa]s?)\b|(?:\d[ -]?){9}",
    re.I,
)
_UNCERTAIN = re.compile(
    r"^(?:pasado )?ma[ñn]ana\s+ya\b|"
    r"[?¿]|\b(?:si|quiz[aá]s?|tal vez|podr[ií]amos|podr[ií]a|supongamos|"
    r"capaz(?: que)?|probablemente|posiblemente|puede que|creo que|supongo que|"
    r"a lo mejor|deber[ií]a|"
    r"tampoco|nunca|no(?! hace falta\b))\b|^(?:qu[eé]|cu[aá]l|cu[aá]ndo|qui[eé]n|c[oó]mo)\b",
    re.I,
)
_OPEN = re.compile(
    r"^(?:hay que|habr[ií]a que|tenemos que|tengo que|falta|queda pendiente|pendientes?|tarea:)"
    r"[: ,]+(.+)$",
    re.I,
)
_ACTION = r"(?:ir|[a-záéíóúñ]+(?:ar|er|ir))(?:me|te|se|les?|nos)?(?:l[oa]s?)?\b"
_NAME = r"[a-záéíóúñ]+(?: [a-záéíóúñ]+)?"
_ARTICLE = r"(?:(?:el|la|los|las) )?"
_COMPLETION = (
    r"(?:(?:imprim|ped)(?:[ií]|imos)|(?:mand|envi|confirm|revis|reserv|prob|prepar|firm|"
    r"llam|cerr|termin|complet)(?:[eé]|amos)|(?:pag|entreg)(?:u[eé]|amos))"
)
_PAST = rf"(?:{_COMPLETION}|[a-záéíóúñ]+(?:é|í|ó|amos|imos|aron|ieron)|hice|hizo|hecho|listo)"
_DATE = (
    r"(?:(?:el |para el )?(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)"
    r"|hoy|ma[ñn]ana|pasado ma[ñn]ana|\d{1,2}/\d{1,2}(?:/\d{2,4})?)"
)
_SIGNAL = re.compile(
    r"\b(?:acordamos|decidimos|resolvimos|confirmad[oa]s?|terminad[oa]s?|pendientes?|"
    r"cancelamos|descartamos|reabrimos|se encarga|se ocupa|me comprometo|se compromete|"
    r"responsable|coordina|se hace cargo|presupuesto|fecha de entrega|se pospuso|se adelant[oó]|"
    r"se posterg[oó]|dimos por|cerramos|completamos|resuelt[oa]s?|ya est[aá] listo|"
    rf"cerrad[oa]s?|{_COMPLETION}|ya,?\s+(?:lo |la |se )?"
    r"(?:hice|hicimos|resolvimos|qued[oó]|terminamos))\b",
    re.I,
)


def uncertain(sentence: str) -> bool:
    return bool(_UNCERTAIN.search(sentence))


def _statement(sentence: str) -> str:
    raw = sentence.strip(" .!;")
    if not raw or not raw.isprintable() or uncertain(raw) or _SENSITIVE.search(raw):
        return ""
    if re.search(r"\b(?:hay|habr[ií]a) que saber\b", raw, re.I):
        return ""
    return raw


def relevant(sentence: str) -> bool:
    """Allow a short ambiguous change signal as well as a locally parsed statement."""
    if len(sentence) > 240:
        return False
    raw = _statement(sentence)
    return bool(raw and (_SIGNAL.search(raw) or _parse(raw, sentence)))


def parse(sentence: str) -> list[Change]:
    raw = _statement(sentence)
    return _parse(raw, sentence) if raw else []


def task_items(value: str, *, explicit: bool) -> list[str]:
    """Split action lists only at a new infinitive; keep object lists together."""
    items = []
    for part in re.split(rf"(?:,\s+|\s+y\s+)(?={_ACTION})", value, flags=re.I):
        item = re.sub(r",\s*(?:o sea|eh|bueno|este)$", "", part.strip(), flags=re.I)
        if not explicit:
            if not re.match(rf"{_ACTION}(?:\s+\w|$)", item, re.I):
                continue
            # A dangling subordinate clause does not identify an action or object.
            if re.fullmatch(
                rf"{_ACTION} (?:c[oó]mo|si|que(?: (?:voy|vamos|hay|es))?|el|la|los|las|un|una)",
                item.partition(",")[0],
                re.I,
            ):
                continue
        if item:
            items.append(item)
    return items


def _parse(raw: str, quote: str) -> list[Change]:
    def change(kind: str, subject: str, value: str = "") -> list[Change]:
        return [Change(kind, subject, value, quote)]

    def match(pattern: str) -> re.Match[str] | None:
        return re.fullmatch(pattern, raw, re.I)

    if m := _OPEN.fullmatch(raw):
        items = task_items(m[1], explicit=raw.lower().startswith(("pendiente", "tarea:")))
        return [Change("open", item, "", quote) for item in items]
    if m := match(r"(?:volvemos a abrir|reabrimos|volvi[oó] a quedar pendiente) (.+)"):
        return change("reopen", m[1])
    if m := match(r"(?:cancelamos|descartamos|ya no hace falta|no hace falta) (.+)"):
        return change("cancel", m[1])
    if m := match(r"(.+?) (?:(?:finalmente|ya) )?no hace falta(?: [a-záéíóúñ]+)?"):
        return change("cancel", m[1])
    if m := match(r"(.+?) (?:ya )?qued[oó] cancelad[oa]"):
        return change("cancel", m[1])
    if m := match(
        r"(.+?) (?:ya )?(?:qued[oó]|est[aá]) "
        r"(?:confirmad|hech|list|terminad|resuelt|completad|enviad|revisad|cerrad)[ao]s?"
    ):
        return change("done", m[1])
    # Keep the verb when two different actions concern the same object.
    if m := match(rf"(.+?) ya (?:lo|la|los|las) ({_PAST})(?: ayer| hoy)?"):
        return change("done", f"{m[2]} {m[1]}")
    if m := match(rf"(?:{_NAME} )?ya,?\s+(?:se |lo |la |los |las )?({_PAST}(?: .+|,.+))"):
        parts = re.split(rf"(?:,\s+| y (?:tambi[eé]n )?)(?:ya,?\s+)?(?={_PAST} )", m[1], flags=re.I)
        # A bare pronoun and verb do not identify an object to close.
        return [Change("done", part, "", quote) for part in parts if " " in part]
    if m := match(r"(?:acordamos|decidimos|resolvimos) que (.+)"):
        # Keep the complete quote and the same topic as a later correction.
        raw = m[1]
        agreement = True
    else:
        agreement = False
    if m := match(
        rf"{_ARTICLE}(presupuesto(?: (?:de|para) .+?)?) "
        r"(?:es de|es|qued[oó] en|pas[oó] (?:de .+? )?a|subi[oó] a|baj[oó] a) "
        r"((?:(?:USD|UYU|\$) *)?\d[\d.,]*(?: (?:pesos|d[oó]lares|euros|USD|UYU))?)"
    ):
        return change("budget", m[1].lower(), m[2])
    if m := match(
        rf"{_ARTICLE}(?:fecha de )?(.+?) (?:es|ser[aá]|se pas[oó] al?|queda para) ({_DATE})"
    ):
        return change("date", m[1], m[2])
    if agreement and (m := match(rf"{_ARTICLE}(.+?) (?:es|ser[aá]|queda|va a ser) (.+)")):
        return change("decision", m[1], m[2])
    if m := match(
        rf"(?:decidimos|acordamos|resolvimos) (?:usar|elegir|comprar|poner|contratar) "
        rf"(.+?) para {_ARTICLE}(.+)"
    ):
        return change("decision", m[2], m[1])
    if m := match(rf"{_ARTICLE}responsable de {_ARTICLE}(.+?) es ({_NAME})"):
        return change("owner", m[1], m[2])
    if m := match(rf"(?:yo )?me (?:comprometo a|encargo de|ocupo de) ({_ACTION} .+)"):
        return change("commitment", m[1], "yo")
    if m := match(
        rf"({_NAME}) (?:se compromete a|debe(?:r[aá])?|tiene que|se encarga de|se ocupa de) "
        rf"({_ACTION} .+)"
    ):
        return change("commitment", m[2], m[1])
    if m := match(rf"({_NAME}) (?:se encarga de|se ocupa de) {_ARTICLE}(.+)"):
        return change("owner", m[2], m[1])
    return []
