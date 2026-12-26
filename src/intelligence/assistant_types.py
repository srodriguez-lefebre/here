"""Contracts shared by local detectors, optional lookup and presentation."""

from dataclasses import dataclass, field

MAX_HOURLY_CARDS = 60
MAX_HOURLY_REQUESTS = 600
READING_SECONDS = {"short": 4, "medium": 6, "long": 10}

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
    reading_time: str = "medium"
    meeting_context: bool = False
    live_memory: bool = False
    conversation_context: bool = False
    final_memory_ai: bool = False
    project_context: bool = False


@dataclass(slots=True)
class _TimingTrace:
    """Dev-only measurements for one decision, detached before caching or display."""

    received_at: float
    excerpt: str
    stt_ms: int | None = None
    dispatched_at: float | None = None
    batch_at: float | None = None
    batch_seconds: float = 0.0
    lookup_ms: dict[str, int] | None = None
    local_ms: int | None = None
    semantic_ms: int | None = None
    web_ms: int | None = None
    compact_ms: int | None = None
    ready_at: float | None = None
    shown_at: float | None = None
    path: str = "Local"
    category: str | None = None
    mode: str = "local"
    outcome: str = ""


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
    # Only for in-flight, explicitly enabled task recall. Never persisted.
    context: tuple[str, ...] = ()
    request_digest: str = ""
    # Pages shown as a list. Never attribute the entire text to one of them.
    consulted_urls: tuple[str, ...] = ()
    # Internal routing only. Never render a pending classification.
    intent: str = ""
    goal: str = ""
    topic: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    wake_directed: bool = False
    includes_prior: bool = False
    multiple_citations: bool = False
    semantic_ms: int | None = field(default=None, compare=False, repr=False)
    web_ms: int | None = field(default=None, compare=False, repr=False)
    compact_ms: int | None = field(default=None, compare=False, repr=False)
    _timing: _TimingTrace | None = field(default=None, compare=False, repr=False)
