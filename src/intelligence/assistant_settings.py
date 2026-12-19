"""Project-local consent. No transcript, citations or request content on disk."""

import json
import stat
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from here.intelligence.assistant_types import CATEGORIES, Preferences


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
        if not isinstance(data, dict) or data.keys() != asdict(Preferences()).keys():
            return None
        if any(type(data[key]) is not bool for key in ("enabled", "web", "ai")):
            return None
        for key, low, high in (("intensity", 0, 2), ("hourly", 1, 120), ("requests", 0, 30)):
            if type(data[key]) is not int or not low <= data[key] <= high:
                return None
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
