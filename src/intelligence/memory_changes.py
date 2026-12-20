"""Changes grounded in a single confirmed utterance."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Change:
    kind: str
    subject: str
    value: str
    quote: str
