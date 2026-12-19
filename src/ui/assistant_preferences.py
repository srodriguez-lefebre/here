"""Project-local consent. No transcript, citations or request content on disk."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from here.intelligence.assistant_types import CATEGORIES, Preferences
from PySide6.QtCore import QIODevice, QSaveFile


def project_file(root: Path, project: str) -> Path:
    return root / ("assistant-" + sha256(project.encode()).hexdigest() + ".json")


def load(path: Path) -> Preferences:
    try:
        if path.is_symlink() or path.is_junction() or path.stat().st_size > 8192:
            return Preferences()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.keys() != asdict(Preferences()).keys():
            return Preferences()
        if any(type(data[key]) is not bool for key in ("enabled", "web", "ai")):
            return Preferences()
        for key, low, high in (("intensity", 0, 2), ("hourly", 1, 120), ("requests", 0, 30)):
            if type(data[key]) is not int or not low <= data[key] <= high:
                return Preferences()
        if not isinstance(data["categories"], list) or any(
            name not in CATEGORIES for name in data["categories"]
        ):
            return Preferences()
        for key, limit in (("wake", 32), ("city", 80)):
            if not isinstance(data[key], str) or len(data[key]) > limit:
                return Preferences()
            data[key].encode()
        data["categories"] = tuple(data["categories"])
        return Preferences(**data)
    except (OSError, ValueError, RecursionError):
        return Preferences()


def save(path: Path, prefs: Preferences) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or path.is_junction():
            return False
        target = QSaveFile(str(path))
        raw = json.dumps(asdict(prefs)).encode()
        return (
            target.open(QIODevice.OpenModeFlag.WriteOnly)
            and target.write(raw) == len(raw)
            and target.flush()
            and target.commit()
        )
    except OSError:
        return False
