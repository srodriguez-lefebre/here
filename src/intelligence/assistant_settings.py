"""Project-local consent. No transcript, citations or request content on disk."""

import json
import stat
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from here.intelligence.assistant_types import (
    CATEGORIES,
    MAX_HOURLY_CARDS,
    MAX_HOURLY_REQUESTS,
    READING_SECONDS,
    Preferences,
)


def project_file(root: Path, project: str) -> Path:
    return root / ("assistant-" + sha256(project.encode()).hexdigest() + ".json")


def read_preferences(path: Path, *, strict_io: bool = False) -> Preferences | None:
    """Keep unavailable settings optional for display, but retry an interrupted erasure."""
    try:
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or info.st_nlink != 1
            or info.st_size > 8192
        ):
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        defaults = asdict(Preferences())
        # Only an explicit, current setting can enable automatic requests.
        if type(data.setdefault("project_context", False)) is not bool:
            return None
        if data["project_context"] and data.keys() != defaults.keys():
            return None
        if type(data.setdefault("final_memory_ai", False)) is not bool:
            return None
        if data["final_memory_ai"] and data.keys() != defaults.keys():
            return None
        if data.get("conversation_context") and data.keys() != defaults.keys():
            return None
        if type(data.setdefault("conversation_context", False)) is not bool:
            return None
        if "live_memory" in data and type(data["live_memory"]) is not bool:
            return None
        if data.get("live_memory") and data.keys() != defaults.keys():
            return None
        data.setdefault("live_memory", False)
        # Accept only complete known schemas. Do not fill missing consent flags.
        original = defaults.keys() - {"reading_time", "meeting_context"}
        legacy = data.keys() == original
        if legacy:
            data["reading_time"] = defaults["reading_time"]
        elif data.keys() == original | {"duration_seconds", "reading_multiplier"}:
            seconds = data.pop("duration_seconds")
            scale = data.pop("reading_multiplier")
            if type(seconds) is not int or not 3 <= seconds <= 30:
                return None
            if type(scale) not in (int, float) or scale not in (0, 1, 1.5, 2):
                return None
            data["reading_time"] = (
                "short" if seconds <= 5 else "medium" if seconds <= 10 else "long"
            )
        elif data.keys() not in (defaults.keys(), defaults.keys() - {"meeting_context"}):
            return None
        data.setdefault("meeting_context", False)
        if not isinstance(data["reading_time"], str) or data["reading_time"] not in READING_SECONDS:
            return None
        if any(type(data[key]) is not bool for key in ("enabled", "web", "ai", "meeting_context")):
            return None
        for key, low, high in (
            ("intensity", 0, 2),
            ("hourly", 1, 120 if legacy else MAX_HOURLY_CARDS),
            ("requests", 0, MAX_HOURLY_REQUESTS),
        ):
            if type(data[key]) is not int or not low <= data[key] <= high:
                return None
        data["hourly"] = min(data["hourly"], MAX_HOURLY_CARDS)
        if not isinstance(data["categories"], list) or any(
            name not in CATEGORIES for name in data["categories"]
        ):
            return None
        for key, limit in (("wake", 32), ("city", 80)):
            if not isinstance(data[key], str) or len(data[key]) > limit:
                return None
            data[key].encode()
        data["categories"] = tuple(data["categories"])
        return Preferences(**data)
    except (FileNotFoundError, ValueError, RecursionError):
        return None
    except OSError:
        if strict_io:
            raise
        return None
