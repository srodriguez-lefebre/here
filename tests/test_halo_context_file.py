"""Here Dev may supplement a project's permitted meetings with a local text file."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from here.config import paths
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences
from here.memory.models import MeetingStatus
from here.ui.assistant_session import _context

RELATIVE = "Testeo/Contexto-Ejemplo.txt"
NOTE = "Pendiente: enviar el contrato.\nDecidimos reunirnos el miércoles."


@pytest.fixture
def context_path(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "is_development", lambda: True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    path = tmp_path / "Documents" / "Here-Dev" / RELATIVE
    path.parent.mkdir(parents=True)
    return path


def _adapter(filename=RELATIVE, meetings=("visible",)):
    def project(project_id):
        if project_id == "demo":
            return {"id": "demo", "name": "Testeo", "halo_context_file": filename}
        return {"id": project_id, "name": "Otro"}

    def shareable_ids(project_id):
        return meetings if project_id == "demo" else ("other",)

    def get_meeting(mid):
        assert mid in (*meetings, "other")
        return SimpleNamespace(
            meeting=SimpleNamespace(
                title=f"Meeting {mid}",
                started_at="2026-12-01T10:00:00Z",
                status=MeetingStatus.COMPLETED,
                active_revision_id="current",
            ),
            revisions=(
                SimpleNamespace(id="old", raw_text="Obsolete text."),
                SimpleNamespace(id="current", raw_text=f"Voz 1: Transcript {mid}."),
            ),
        )

    return SimpleNamespace(
        projects=SimpleNamespace(project=project, shareable_ids=shareable_ids),
        get_meeting=get_meeting,
    )


def _only_meeting(entries, mid="visible"):
    (entry,) = entries
    assert entry["meeting_id"] == mid and entry["text"] == f"Transcript {mid}."
    assert not entry.get("context_file")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_project_context_is_extra_to_the_forty_meeting_limit(context_path, encoding):
    context_path.write_bytes(NOTE.encode(encoding))
    ids = tuple(f"meeting-{index}" for index in range(41))
    entries = _context(_adapter(meetings=ids), "demo")
    assert len(entries) == 41
    assert tuple(e["meeting_id"] for e in entries if not e.get("context_file")) == ids[:40]
    (note,) = [e for e in entries if e.get("context_file")]
    assert note["context_file"] == context_path.name
    assert note["text"] == NOTE
    assert str(context_path.parent) not in str(note)


def test_context_is_scoped_to_the_configured_project_and_dev_profile(context_path, monkeypatch):
    context_path.write_bytes(NOTE.encode())
    adapter = _adapter()
    _only_meeting(_context(adapter, "other"), "other")
    monkeypatch.setattr(paths, "is_development", lambda: False)
    _only_meeting(_context(adapter, "demo"))


def test_context_file_does_not_bypass_meeting_privacy_recheck(context_path):
    context_path.write_bytes(NOTE.encode())
    adapter = _adapter(meetings=("visible", "newly-private"))
    snapshots = iter([("visible", "newly-private"), ("visible",)])
    adapter.projects.shareable_ids = lambda project: next(snapshots, ("visible",))
    entries = _context(adapter, "demo")
    _only_meeting([e for e in entries if not e.get("context_file")])
    assert [e["text"] for e in entries if e.get("context_file")] == [NOTE]


def test_exact_64_kib_utf8_file_loads_even_without_meetings(context_path):
    text = "á" * (32 * 1024)
    context_path.write_bytes(text.encode())
    (entry,) = _context(_adapter(meetings=()), "demo")
    assert entry["context_file"] == context_path.name and entry["text"] == text


def test_all_three_sources_are_combined_and_refreshed_on_reload(context_path):
    context_path.write_text(
        "Tareas pendientes\nQueda pendiente reservar el salón.\n"
        "Queda pendiente pedir la garantía por escrito.\n"
        "Hay que confirmar la hora, imprimir el menú y probar el sonido.",
        encoding="utf-8",
    )
    adapter = _adapter()
    meeting = adapter.get_meeting("visible")
    meeting.revisions[1].raw_text = "Hay que imprimir el menú. Ya confirmé la hora."
    adapter.get_meeting = lambda mid: meeting
    engine = Engine()
    prefs = Preferences(enabled=True, web=True, ai=True, meeting_context=True)
    engine.set_context(_context(adapter, "demo"))
    engine.process("Hay que enviar la factura.", prefs)
    engine.process("Ya probé el sonido.", prefs)
    (card,) = engine.process("Bien, no sé qué tarea nos queda.", prefs)
    assert not card.query and not card.context
    assert card.body.count("• ") == 4
    assert card.body.count("imprimir el menú") == 1
    assert all(
        phrase in card.body
        for phrase in (
            "enviar la factura",
            "reservar el salón",
            "pedir la garantía por escrito",
            "Meeting visible",
            context_path.name,
        )
    )
    assert "confirmar" not in card.body and "sonido" not in card.body
    context_path.write_text("Queda pendiente llamar al proveedor.", encoding="utf-8")
    engine.set_context(_context(adapter, "demo"))
    (updated,) = engine.process("¿Qué tarea nos quedan?", prefs)
    assert "llamar al proveedor" in updated.body and "salón" not in updated.body
    assert "factura" not in updated.body
    engine.set_context(_context(adapter, "other"))
    (other,) = engine.process("¿Qué tareas nos quedan?", prefs)
    assert "proveedor" not in other.body


@pytest.mark.parametrize(
    "case", ["missing", "oversize", "invalid-utf8", "absolute", "traversal", "hardlink"]
)
def test_unusable_context_never_displaces_meetings(context_path, case):
    filename = RELATIVE
    outside = context_path.parents[2] / "outside.txt"
    if case == "oversize":
        context_path.write_bytes(("á" * (32 * 1024) + "x").encode())
    elif case == "invalid-utf8":
        context_path.write_bytes(b"invalid\xff")
    elif case == "absolute":
        context_path.write_bytes(NOTE.encode())
        filename = str(context_path)
    elif case == "traversal":
        outside.write_bytes(NOTE.encode())
        filename = "Testeo/../../outside.txt"
    elif case == "hardlink":
        outside.write_bytes(NOTE.encode())
        context_path.hardlink_to(outside)
    _only_meeting(_context(_adapter(filename), "demo"))
