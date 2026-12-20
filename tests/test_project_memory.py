import pytest
from here.memory.models import Meeting, MeetingDetail, Segment, TranscriptRevision
from here.memory.project_memory import (
    auto_tags,
    auto_title,
    collect,
    digest,
    search,
    summarize,
)
from here.ui.project_memory import MemoryDialog


class Store:
    def __init__(self, root):
        self.root = root
        self.config: dict = {"name": "Prueba", "glossary": "MVP = prototipo"}
        self.metadata = {}
        self.read = detail

    def iter_project(self, project):
        assert project == "p"
        yield self.metadata, self.read("one")

    def project(self, project):
        assert project == "p"
        return self.config

    def configure(self, project, **changes):
        assert project == "p"
        self.config.update(changes)


def detail(meeting):
    assert meeting == "one"
    return MeetingDetail(
        Meeting("one", title="Original", active_revision_id="r"),
        segments=(
            Segment("old", "old", 0, "Anterior"),
            Segment("a", "r", 0, "Hola. Decidimos financiar el prototipo.", "exact", 0, 1000),
            Segment("b", "r", 1, "Ana debe enviar los costos el lunes.", "exact", 1000, 2000),
            Segment("c", "r", 2, "Nos bloquea la red. Cambiamos de fecha."),
        ),
    )


def test_title_summary_and_tags():
    text = "¡Hola! Buen día, ¿cómo andan? Revisemos el presupuesto. Presupuesto de diciembre."
    assert auto_title("Hola. Buenas tardes.") == ""
    assert auto_title(text) == "Revisemos el presupuesto"
    assert "Hola" not in summarize(text)
    assert "presupuesto" in auto_tags(text)


@pytest.mark.parametrize(
    "opening",
    [
        "Eh, bueno, ta. Vamos a empezar.",
        "Hola. Prueba de sonido. ¿Me escuchan bien?",
        "¿Cuánto es tres por cinco? Quince.",
    ],
)
def test_auto_title_follows_the_recurring_topic_after_an_empty_opening(opening):
    text = (
        f"{opening} Revisemos la instalación de la impresora. "
        "El técnico confirmó la instalación para el jueves. "
        "La impresora necesita una conexión de red."
    )
    title = auto_title(text).casefold()
    assert len(title) <= 80
    assert "instalación" in title and "impresora" in title
    assert not any(token in title for token in ("bueno", "prueba", "escuchan", "cinco", "quince"))


def test_auto_title_names_the_topic_of_repeated_calculations():
    text = (
        "Bueno, probando. ¿Cuánto es 25 por cuatro? "
        "¿Cuánto es doce sobre tres? Revisemos los gastos de imprenta."
    )
    assert auto_title(text) == "Cálculos y gastos"


@pytest.mark.parametrize("prefix", ["08/10/2026", "2026-2027", "3 por 2"])
def test_title_keeps_the_subject_after_a_date_range_or_offer(prefix):
    title = auto_title(f"{prefix} revisamos la estrategia comercial.")
    assert "estrategia comercial" in title.casefold()


def test_project_evidence_and_concepts(tmp_path):
    store = Store(tmp_path)
    rows = collect(store, "p")
    assert [row.kind for row in rows] == ["Decisión", "Tarea", "Bloqueo", "Cambio"]
    assert search(rows, "¿Cuánto cuesta?", "")[0].segment_id == "b"
    assert search(rows, "MVP", store.config["glossary"])[0].segment_id == "a"
    assert search(rows, "galaxia", "") == []
    assert "Ana" in rows[1].assignment and "el lunes" in rows[1].assignment
    assert rows[1].text == "Ana debe enviar los costos el lunes."


def test_private_overlap_and_untimed_excluded(tmp_path):
    store = Store(tmp_path)
    store.metadata["highlights"] = [{"private": True, "start": 1, "end": 1.01}]
    rows = collect(store, "p")
    assert [row.segment_id for row in rows] == ["a"]
    store.metadata["highlights"] = [{"private": True}]
    assert not collect(store, "p")


def test_raw_revision_never_fills_redaction(tmp_path):
    store = Store(tmp_path)
    raw = MeetingDetail(
        Meeting("one", active_revision_id="r"),
        revisions=(TranscriptRevision("r", "one", 1, "Dato.", "p", "m", "o", "h"),),
    )
    store.read = lambda _: raw
    assert collect(store, "p")[0].segment_id is None
    store.metadata["highlights"] = [{"private": True, "start": 2, "end": 5}]
    assert not collect(store, "p")


def test_dialog_citation_and_history(qtbot, tmp_path):
    store = Store(tmp_path)
    dialog = MemoryDialog(store, "p", None)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog.results.count() > 0)
    dialog.question.setText("MVP")
    dialog.question.returnPressed.emit()
    qtbot.waitUntil(lambda: store.config.get("history") == ["MVP"])
    dialog.results.setCurrentRow(0)
    with qtbot.waitSignal(dialog.openRequested) as emitted:
        dialog.open_button.click()
    assert emitted.args == ["one"]
    assert dialog.citation is not None
    assert dialog.citation.segment_id == "a"


def test_project_template_and_goal(tmp_path):
    rows = collect(Store(tmp_path), "p")
    assert [row.kind for row in digest(rows, {"goal": "Personal"})] == ["Tarea"]
    assert digest(rows[:1], {"goal": "Personal"}) == rows[:1]
    project = {"goal": "Personal", "template": "Técnica"}
    assert [row.kind for row in digest(rows, project)] == ["Bloqueo", "Cambio", "Decisión"]


def test_history_is_local_and_clearable(qtbot, tmp_path):
    store = Store(tmp_path)
    store.config["history"] = ["costos"]
    dialog = MemoryDialog(store, "p")
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog.results.count() > 0)
    dialog.history.activated.emit(1)
    assert dialog.results.count() == 1
    assert "Ana" in dialog.results.item(0).text()
    dialog.clear_history.click()
    assert store.config["history"] == []


def test_real_catalog_only_yields_visible_active_project(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf  # type: ignore[import-untyped]
    from here.memory import clips
    from here.memory.projects import ProjectStore
    from here.transcription.client import TranscriptionResult

    root = tmp_path / "catalog"
    store = ProjectStore(root)
    project = store.create("Sintético")
    path = tmp_path / "test.wav"
    sf.write(path, np.zeros(8000), 8000)
    mid = clips.import_audio(root, path)
    source = clips.load_audio(root, mid)
    text = "Decidimos probar el prototipo."
    monkeypatch.setattr(clips, "resolve_transcription_models", lambda **kw: ("fake", "", False))
    monkeypatch.setattr(
        clips, "transcribe_recording_session", lambda *a, **kw: TranscriptionResult(text, text)
    )
    clips.transcribe_audio(root, source, [(0, source.frames)], False)
    assert collect(store, "general")[0].text == text
    store.update(mid, project_id=project)
    assert collect(store, "general") == []
    assert collect(store, project)[0].meeting_id == mid
    store.update(mid, highlights=[{"private": True, "start": 0, "end": 1}])
    assert collect(store, project) == []
