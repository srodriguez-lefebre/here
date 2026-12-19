"""Project-local consent. No transcript, citations or request content on disk."""

import json
from dataclasses import asdict
from pathlib import Path

from here.intelligence.assistant_settings import project_file as project_file
from here.intelligence.assistant_settings import read_preferences
from here.intelligence.assistant_types import Preferences
from PySide6.QtCore import QIODevice, QSaveFile


def load(path: Path) -> Preferences:
    return read_preferences(path) or Preferences()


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
