"""Exercise the local disk usage action through production Settings."""

import re
from decimal import Decimal

import pytest
from memory_fixtures import MEETING_ID, make_session
from test_ui_settings import _activate, _isolate_settings, _visible_labels

from here.config.preferences import PreferencesService
from here.memory.service import MemoryService
from here.ui.gui import create_production_desktop

pytestmark = pytest.mark.usefixtures("owned_desktops")


def _displayed_size(text: str, label: str) -> tuple[Decimal, Decimal] | None:
    """Return displayed bytes and half the rounding step for a visible category."""
    match = re.search(
        rf"\b{label}\s*[:–-]?\s*([\d., \u00a0\u202f]+?)\s*"
        r"(bytes?|B|KiB|MiB|GiB|KB|MB|GB)\b",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    amount, unit = match.groups()
    unit = unit.lower()
    amount = "".join(amount.split())
    if unit in {"byte", "bytes", "b"}:
        return Decimal(amount.replace(",", "").replace(".", "")), Decimal(0)
    value = Decimal(amount.replace(",", "."))
    scale = (1024 if "i" in unit else 1000) ** ("kmg".index(unit[0]) + 1)
    return value * scale, Decimal(scale).scaleb(value.as_tuple().exponent) / 2


def test_settings_reports_local_disk_usage_for_the_active_library(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    root = tmp_path / "library"
    sessions = tmp_path / "external-sessions"
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(sessions))
    PreferencesService().update(data_dir=root)
    memory = MemoryService(root, sessions_root=sessions)
    source = make_session(sessions / "synthetic-meeting", meeting_id=MEETING_ID)
    assert memory.ingest_session(source.directory).status == "inserted"
    (asset,) = memory.get_meeting(MEETING_ID).audio_assets
    audio_bytes = (root / asset.relative_path).stat().st_size
    secret = "SYNTHETIC_UNEXPOSED_DOTENV_MARKER"
    (root / ".env").write_text(f"OPENAI_API_KEY={secret}\n", encoding="utf-8")

    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^(ajustes|settings)(…|\.\.\.)?$")
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^uso de disco(…|\.\.\.)?$")

    categories = ("Biblioteca", "Audio administrado", "Backups")
    qtbot.waitUntil(
        lambda: all(_displayed_size(_visible_labels(), label) is not None for label in categories)
    )
    report = _visible_labels()
    library, audio, backups = (_displayed_size(report, label) for label in categories)
    assert library is not None and library[0] > 0
    assert audio is not None and audio[0] > 0 and abs(audio[0] - audio_bytes) <= audio[1]
    assert backups is not None and backups[0] == 0
    assert secret not in report
