"""Contracts shared by local detectors, optional lookup and presentation."""

from dataclasses import dataclass

MAX_HOURLY_CARDS = 60
DURATION_RANGE = (3, 30)
READING_MULTIPLIERS = (0.0, 1.0, 1.5, 2.0)

CATEGORIES = (
    "calculation",
    "dates",
    "conversion",
    "tasks",
    "decisions",
    "questions",
    "suggestions",
    "prices",
    "weather",
    "places",
    "concepts",
    "exchange",
    "search",
)


@dataclass(frozen=True)
class Preferences:
    enabled: bool = False
    wake: str = "Here"
    city: str = ""
    web: bool = False
    ai: bool = False
    categories: tuple[str, ...] = CATEGORIES
    intensity: int = 1
    hourly: int = 24
    requests: int = 4
    duration_seconds: int = 8
    reading_multiplier: float = 1.0


@dataclass(frozen=True)
class Card:
    category: str
    title: str
    body: str
    group: str = ""
    quote: str = ""
    meeting_id: str = ""
    url: str = ""
    query: str = ""
    urgent: bool = False
    feedback: int = 0
    origin: str = ""
    # Half-open Python character offsets in body, all pointing to the verified url.
    source_spans: tuple[tuple[int, int], ...] = ()
