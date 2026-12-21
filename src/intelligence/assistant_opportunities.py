"""Passive cues. Only public terms and coarse problem classes leave this detector."""

import re
from unicodedata import normalize

from here.intelligence.assistant_types import Card, Preferences

# Unlike a direct request, a casual mention is not permission to search for
# arbitrary names, projects or addresses. Match locally against public terms.
_TOPICS = (
    "composición del agua",
    "botón de arrepentimiento",
    "derecho de arrepentimiento",
    "derecho de retracto",
    "defensa del consumidor",
    "protección de datos",
    "firma electrónica",
    "firma digital",
    "facturación electrónica",
    "interés compuesto",
    "interés simple",
    "tasa efectiva anual",
    "costo financiero total",
    "inflación",
    "economía circular",
    "huella de carbono",
    "inteligencia artificial",
    "aprendizaje automático",
    "código abierto",
    "comercio electrónico",
    "accesibilidad web",
    "experiencia de usuario",
    "prueba de concepto",
    "punto de equilibrio",
    "margen bruto",
    "valor agregado",
    "retorno de inversión",
    "flujo de caja",
    "capital de trabajo",
    "blockchain",
    "criptomonedas",
    "open banking",
    "IVA",
    "IRPF",
    "monotributo",
)
_INTEREST = re.compile(
    r"\b(?:estaria bueno (?:saber|entender|conocer|investigar|averiguar)|"
    r"me (?:interesa|intriga|gustaria saber|da curiosidad)|tengo curiosidad|"
    r"no (?:entiendo|me queda claro|se como funciona)|habria que (?:investigar|averiguar)|"
    r"quiero (?:entender|saber)|me pregunto|tengo dudas sobre)\b"
)
_PLACES = (
    ("bares", r"bares|bar|tomar algo|tomar una cerveza|tomar unos tragos"),
    ("cafeterías", r"cafeteria|tomar un cafe|merendar"),
    ("pizzerías", r"pizzeria|comer pizza"),
    ("restaurantes", r"restaurantes?|cenar|almorzar|comer afuera"),
)
_NEIGHBORHOODS = (
    "Punta Carretas",
    "Pocitos",
    "Cordón",
    "Carrasco",
    "Parque Rodó",
    "Malvín",
    "Buceo",
    "Ciudad Vieja",
    "Tres Cruces",
)
# The model gets a normalized description of the obstacle, never the transcript.
_OBSTACLES = (
    (
        r"atrasad[oa]s?|no llegamos (?:a|al|con)|se (?:atrasa|demora)|se nos viene encima",
        "Cómo recuperar tiempo ante una demora en la entrega",
        "Separá lo imprescindible de lo que puede esperar y acordá cuándo revisar el avance.",
    ),
    (
        r"fuera de presupuesto|no alcanza (?:la plata|el presupuesto)|se nos va de presupuesto",
        "Cómo reducir costos sin perder lo esencial",
        "Compará el costo de recortar el alcance con el de hacer la entrega en etapas.",
    ),
    (
        r"no nos ponemos de acuerdo|no logramos decidir|no sabemos (?:si elegir|cual elegir)",
        "Cómo elegir entre alternativas sin consenso",
        "Definan qué pesa más para elegir y comparen las opciones con ese criterio.",
    ),
    (
        r"dependemos de|estamos (?:trabados|bloqueados)|seguimos esperando (?:que|la confirmacion)",
        "Cómo avanzar mientras falta una confirmación externa",
        "Identificá qué se puede adelantar y acordá cuándo volver a consultar.",
    ),
    (
        r"se repite (?:el|este) (?:problema|error)|volvio a fallar|sigue fallando",
        "Cómo diagnosticar una falla recurrente",
        "Anotá los pasos que provocan la falla y qué cambió desde la última vez que funcionó.",
    ),
)


def _fold(value: str) -> str:
    return normalize("NFD", value.casefold()).translate(dict.fromkeys(map(ord, "\u0301\u0308")))


_PUBLIC_TOPICS = {_fold(topic): topic for topic in _TOPICS}
_CITIES = {
    _fold(city): city
    for city in (
        "Artigas",
        "Canelones",
        "Colonia del Sacramento",
        "Durazno",
        "Florida",
        "Fray Bentos",
        "Maldonado",
        "Melo",
        "Mercedes",
        "Minas",
        "Montevideo",
        "Paysandú",
        "Punta del Este",
        "Rivera",
        "Rocha",
        "Salto",
        "San José de Mayo",
        "Tacuarembó",
        "Treinta y Tres",
        "Trinidad",
    )
}
_NEED = re.compile(
    r"\b(?:no se|no tengo claro|no me acuerdo|(?:habria que|hay que|necesito|necesitamos|"
    r"estaria bueno|me gustaria|quiero) saber|me pregunto),? "
)
_NEGATED_NEED = re.compile(
    r"\b(?:no (?:habria que|hay que|necesito|necesitamos|estaria bueno|me gustaria|"
    r"quiero|me interesa|busques)|ya (?:se|sabemos)|no hace falta)\b"
)
_QUESTION_LEAD = re.compile(r"^(?:cual es|que es|que significa|como funciona) ")
_DISTANCE = re.compile(
    r"^(?:(?:que )?distancia(?: que)?(?: hay)?|cuantos (?:kilometros|km) hay) "
    r"(?:(por carretera|en linea recta) )?((?:entre|de) .+)$"
)


def fact_subject(raw: str, continuing: bool) -> str | None:
    """Return a possible public subject. An empty string marks an unfinished cue."""
    text = " ".join(_fold(raw).split())
    if len(text) > 240 or _NEGATED_NEED.search(text):
        return None
    if cue := _NEED.search(text):
        text = text[cue.end() :].lstrip("¿")
    elif (
        not continuing
        and not _QUESTION_LEAD.match(text)
        and not text.startswith(
            ("que distancia hay ", "cuantos kilometros hay ", "cuantos km hay ")
        )
    ):
        return None
    text = _QUESTION_LEAD.sub("", text)
    return re.sub(r"^(?:el|la|un|una)(?: |$)", "", text)


def public_fact(subject: str) -> tuple[str, str] | None:
    """Build the entire query from known public names, never from the surrounding speech."""
    if re.fullmatch(r"composi(?:cion|tion) (?:quimica )?del agua(?: a nivel quimico)?", subject):
        subject = "composicion del agua"
    if topic := _PUBLIC_TOPICS.get(subject):
        return "concepts", topic
    match = _DISTANCE.fullmatch(subject)
    if not match:
        return None
    # A spoken correction must contain both endpoints again.
    route = re.split(r"\b(?:perdon|quise decir|mejor dicho)[, ]+", match[2])[-1]
    mode = match[1] or "por carretera"
    for suffix in ("por carretera", "en linea recta"):
        if route.endswith(" " + suffix):
            mode = suffix
            route = route.removesuffix(" " + suffix)
    start, separator = ("entre ", " y ") if route.startswith("entre ") else ("de ", " a ")
    if not route.startswith(start):
        return None
    # A city name may itself contain " y " (Treinta y Tres).
    for name, city in _CITIES.items():
        prefix = start + name + separator
        if route.startswith(prefix) and (other := _CITIES.get(route[len(prefix) :])):
            if city != other:
                kind = "en línea recta" if mode == "en linea recta" else "por carretera"
                return "search", f"distancia {kind} {city} a {other}"
    return None


def _mentions(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(_fold(phrase))}\b", text))


def concept(raw: str) -> str:
    text = _fold(raw)
    if not _INTEREST.search(text) or _NEGATED_NEED.search(text):
        return ""
    return next((topic for topic in _TOPICS if _mentions(text, topic)), "")


def _places(text: str, city: str) -> str:
    if not re.search(
        r"\b(?:estaria bueno|podriamos|tengo ganas|vamos a|queremos|quiero|voy a|"
        r"me gustaria|pinta|salimos a|tenemos ganas|busco)\b",
        text,
    ):
        return ""
    kind = next((label for label, pattern in _PLACES if re.search(rf"\b(?:{pattern})\b", text)), "")
    if not kind:
        return ""
    location = " ".join(city.replace(",", " ").split())
    for neighborhood in _NEIGHBORHOODS:
        if _mentions(text, neighborhood):
            location = f"{neighborhood} Montevideo Uruguay"
            break
    if not location or not all(c.isalpha() or c == " " for c in location):
        return ""
    if re.search(r"\b(?:hoy de noche|esta noche|hoy a la noche)\b", text):
        kind += " abiertas esta noche" if kind.endswith("ías") else " abiertos esta noche"
    return f"{kind} {location}"


def constraints_in(raw: str) -> list[str]:
    text = _fold(raw)
    return [
        label
        for label, pattern in (
            ("tiempo", r"plazos?|fechas?|tiempo|demora|entrega"),
            ("costo", r"costos?|presupuesto|dinero|plata|gastos?"),
            ("calidad", r"errores?|fallas?|calidad|pruebas"),
            ("capacidad", r"recursos|personal|equipo|capacidad"),
            ("alcance", r"alcance|requisitos|funcionalidades"),
        )
        if re.search(rf"\b(?:{pattern})\b", text)
    ]


def rain_period(text: str) -> str:
    """Resolve a normalized Spanish day or daypart without sharing surrounding speech."""
    # Mask dayparts before matching “mañana” as a date, including Rioplatense
    # “de mañana”. An explicit day takes precedence in “mañana por la tarde”.
    part = re.compile(r"\b(?:esta|la|de) (mañana|tarde|noche)\b")
    day = re.search(r"\b(?:pasado mañana|mañana|ayer)\b", part.sub("", text))
    if day:
        return day[0]
    if period := part.search(text):
        return "esta " + period[1]
    return "hoy" if re.search(r"\bhoy\b", text) else ""


def opportunity(raw: str, prefs: Preferences, previous: tuple[str, ...] = ()) -> Card | None:
    if not prefs.enabled:
        return None
    text = _fold(raw)
    if re.search(
        r"\b(?:no quiero|no vamos|no me interesa|no estaria bueno|no tengo ganas)\b", text
    ):
        return None
    if prefs.web:
        if "places" in prefs.categories and (query := _places(text, prefs.city)):
            return Card(
                "places", "Dónde salir", "No pude verificar lugares y horarios.", query=query
            )
        if "concepts" in prefs.categories and (topic := concept(raw)):
            return Card(
                "concepts", "Para entenderlo mejor", f"No pude verificar «{topic}».", query=topic
            )
    if prefs.ai and "suggestions" in prefs.categories:
        # Combine independent signals without including names, figures or quotes.
        if re.search(r"\b(?:preocupa|riesgo|complicado|problema|dificil|duda|temo)\b", text):
            current = constraints_in(raw)
            constraints = list(dict.fromkeys([*current, *previous])) if current else []
            if len(constraints) >= 2:
                tradeoff = " y ".join(constraints[:2])
                return Card(
                    "suggestions",
                    "Para comparar opciones",
                    f"Definí un mínimo aceptable para cada criterio de {tradeoff}.",
                    query=f"Cómo equilibrar {tradeoff} en un proyecto con restricciones",
                )
        for pattern, prompt, hint in _OBSTACLES:
            if re.search(rf"\b(?:{pattern})\b", text):
                return Card("suggestions", "Para destrabarlo", hint, query=prompt)
    return None
