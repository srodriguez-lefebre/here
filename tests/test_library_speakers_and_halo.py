"""Offline coverage of Library attribution and capture enrichment."""

from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from here.intelligence import assistant_settings, memory_consolidator
from here.intelligence.assistant_types import Preferences
from here.memory.models import (
    Citation,
    Meeting,
    MeetingDetail,
    Participant,
    Segment,
    SpeakerAssignment,
    TranscriptRevision,
)
from here.memory.project_memory import auto_title
from here.memory.projects import ProjectStore
from here.memory.service import MemoryService
from here.ui.bridge import BackgroundJobs
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.library import LibraryView
from here.ui.main_window import MainWindow
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

KEYS = ('["chunk:1", "A"]', '["chunk:1", "B"]', '["chunk:2", "A"]')
TEXT = "Revisamos los detalles del próximo lanzamiento."
CARDS = (
    dict(offset_seconds=220.0, category="decision", title="Fecha", body="El viernes"),
    dict(offset_seconds=75.25, category="task", title="Pedido", body="Comprar papel"),
)


@pytest.fixture
def catalog(tmp_path):
    memory = MemoryService(tmp_path)
    mid = str(uuid4())
    memory.begin_capture(mid)
    memory.finish_capture(mid)
    return ProjectStore(tmp_path), memory, mid


def detail(mid, keys=KEYS):
    return MeetingDetail(
        Meeting(mid, active_revision_id="rev"),
        revisions=(TranscriptRevision("rev", mid, 1, TEXT, "test", "test", "test", "hash"),),
        segments=tuple(
            Segment(str(i), "rev", i, f"Frase {i}", speaker_key=k) for i, k in enumerate(keys)
        ),
    )


@pytest.fixture
def hidden_reader(qtbot, catalog):
    store, memory, mid = catalog
    adapter = ApplicationUiAdapter(FakeApplicationController(), store.root, memory_service=memory)
    adapter.open_projects()
    view = LibraryView(adapter, BackgroundJobs())
    qtbot.addWidget(view)
    return view


@pytest.fixture
def reader(qtbot, hidden_reader):
    view = hidden_reader
    view.resize(1200, 800)
    view.show()
    qtbot.waitUntil(lambda: not view._jobs.busy)
    view._detail_panel.show()
    view._layout_reader()
    return view


def test_project_change_before_first_show_discards_pending_target(
    hidden_reader, catalog, qtbot, monkeypatch
):
    view = hidden_reader
    store, _, mid = catalog
    other = store.create("Otro proyecto")
    started, release = Event(), Event()

    def delayed_attributes(identity):
        assert identity == mid
        started.set()
        assert release.wait(10)
        return {"halo_contributions": CARDS}

    monkeypatch.setattr(view._projects, "get", delayed_attributes)
    assert not view._started
    try:
        view.open_target(Citation(mid, "rev", "0"))
        qtbot.waitUntil(started.is_set)
        view.select_project(store.projects(), other)
    finally:
        release.set()
    qtbot.waitUntil(lambda: not view._jobs.busy)
    assert not view._started and view._project_id == other
    assert view._detail is None
    assert mid not in view._attributes
    assert view._detail_attributes is None
    assert not {"library-detail", "library-citation"}.intersection(view._pending_reads)
    assert not {"library-detail", "library-citation"}.intersection(view._requests)


def test_detail_attributes_follow_only_the_current_read(reader, catalog, qtbot, monkeypatch):
    mid = catalog[2]
    dto = detail(mid)
    monkeypatch.setattr(reader._controller, "get_meeting", lambda identity: dto)
    started, release = Event(), Event()
    ui_thread = get_ident()
    reads = []
    deliveries = []
    reader._jobs.finished.connect(
        lambda _, kind, value, error: (
            deliveries.append((value, error)) if kind == "library-detail" else None
        )
    )

    def attributes(identity):
        assert identity == mid and get_ident() != ui_thread
        reads.append(identity)
        if len(reads) == 1:
            started.set()
            assert release.wait(10)
            return {"generation": "old"}
        return {"generation": "current"}

    monkeypatch.setattr(reader._projects, "get", attributes)
    try:
        reader._open_detail(mid)
        qtbot.waitUntil(started.is_set)
        reader._open_detail(mid)
    finally:
        release.set()
    qtbot.waitUntil(lambda: not reader._jobs.busy)
    assert len(deliveries) == 2
    assert all(value is dto and error is None for value, error in deliveries)
    assert reader._detail is dto
    assert reader._attributes[mid] == {"generation": "current"}


def test_labels():
    from here.ui.library import _fallback_speaker_label

    for key, expected in (
        (None, ""),
        ("", ""),
        ("Speaker 1", "Hablante 1"),
        ("A", "Hablante A"),
        ("Hablante B", "Hablante B"),
        ('["session", "A"]', "Hablante A"),
        (KEYS[2], "Hablante A · Bloque 2"),
    ):
        assert _fallback_speaker_label(key, multi_chunk=True) == expected
    assert _fallback_speaker_label(KEYS[0], multi_chunk=False) == "Hablante A"


def test_scoped_speakers_and_copy(reader, catalog, monkeypatch):
    mid = catalog[2]
    reader._render_detail(detail(mid))
    clipboard = Mock()
    monkeypatch.setattr(QApplication, "clipboard", lambda: clipboard)
    reader._copy_transcript()
    for i, name in enumerate(
        ("Hablante A · Bloque 1", "Hablante B · Bloque 1", "Hablante A · Bloque 2")
    ):
        assert name in reader._transcript.item(i).text()
        assert f"{name} · Frase {i}" in clipboard.setText.call_args.args[0]


def test_single_scope_and_manual_name(reader, catalog):
    mid = catalog[2]
    current = detail(mid, KEYS[:1])
    reader._render_detail(
        replace(
            current,
            participants=(Participant("p", "Sol"),),
            speaker_assignments=(SpeakerAssignment(mid, "rev", KEYS[0], "p"),),
        )
    )
    assert reader._transcript.item(0).text().startswith("Sol")
    reader._render_detail(current)
    row = reader._transcript.item(0).text()
    assert row.startswith("Hablante A") and "Bloque" not in row


def test_toggle_list(reader):
    button = reader._expand
    assert button.objectName() == "toggleListButton"
    for visible in (True, False, True):
        assert reader._list_panel.isVisible() is visible
        assert button.text() == ("Ocultar lista" if visible else "Mostrar lista")
        button.click()
    reader.close_detail()
    assert reader._list_panel.isVisible()


def test_save_and_retry(catalog):
    store, memory, mid = catalog
    store.finish(memory, mid, halo_contributions=CARDS)
    store.finish(memory, mid, halo_contributions=())
    saved = store.get(mid)["halo_contributions"]
    assert len(saved) == 2
    for card in CARDS:
        assert any(card.items() <= item.items() for item in saved)


def test_private(catalog):
    store, memory, mid = catalog
    cards = [dict(card, trigger="Una pregunta privada") for card in CARDS]
    store.finish(memory, mid, marks=[dict(private=True, start=1, end=2)], halo_contributions=cards)
    assert "halo_contributions" not in store.get(mid)


def test_trigger_sanitized_before_storage_and_display(reader, catalog):
    store, memory, mid = catalog
    triggers = [
        "OpenAI · Web · Sin cita directa · ¿Cuánto\n  cuesta?",
        "x" * 240,
        "x" * 210 + " DNI 12.345.678",
        "mi contraseña es privada",
        "Mi DNI es AB1234.",
        "Mi tarjeta termina en 1234.",
        "OpenAI",
        None,
    ]
    cards = [dict(CARDS[0], trigger=value) for value in triggers]
    store.finish(memory, mid, halo_contributions=cards)
    saved = store.get(mid)["halo_contributions"]
    assert [card.get("trigger", "") for card in saved] == [
        "¿Cuánto cuesta?",
        "x" * 200,
        "",
        "",
        "",
        "",
        "",
        "",
    ]
    reader._render_halo({"halo_contributions": cards})
    assert "Reconoció: «¿Cuánto cuesta?»" in reader._halo_list.item(0).text()
    for i in range(2, len(cards)):
        assert "Reconoció" not in reader._halo_list.item(i).text()


def test_halo_reader(reader, catalog, monkeypatch, qtbot):
    store, _, mid = catalog
    store.update(mid, halo_contributions=list(CARDS))
    reader._open_detail(mid)
    qtbot.waitUntil(lambda: reader._detail is not None)
    assert reader._halo_toggle.objectName() == "haloContributionsToggle"
    assert reader._halo_toggle.text() == "Aportaciones de Halo (2)"
    reader._halo_toggle.click()
    rows = reader._halo_list
    assert rows.objectName() == "haloContributionsList"
    assert rows.isVisible() and rows.count() == 2
    for i, clock in enumerate(("01:15", "03:40")):
        assert rows.item(i).text().startswith(clock)
        assert CARDS[1 - i]["title"] in rows.item(i).text()
        assert CARDS[1 - i]["body"] in rows.item(i).text()
    seeks: list[float] = []
    monkeypatch.setattr(reader._clips, "_seek", seeks.append)
    reader._clips.wave.source = SimpleNamespace(duration=250)
    rows.itemActivated.emit(rows.item(0))
    reader._clips.wave.source = None
    assert seeks == [75.25]
    monkeypatch.setattr(reader._projects, "get", Mock(side_effect=RuntimeError))
    reader._clips.highlightsChanged.emit()
    assert rows.isHidden() and reader._halo_toggle.isHidden()
    assert "Comprar papel" not in rows.item(0).text()


def test_sanitization_and_later_privacy(catalog):
    store, memory, mid = catalog
    long = "x" * 500
    card = dict(CARDS[0], title=long, body=long, quote=long, url="https://example.com/news")
    invalid = [dict(card, offset_seconds=x) for x in (-1, float("nan"), float("inf"), True)]
    cards = invalid + [dict(card, url="file:///private")] + [card] * 110
    store.finish(memory, mid, halo_contributions=cards)
    saved = store.get(mid)["halo_contributions"]
    assert len(saved) == 100 and "url" not in saved[0]
    assert saved[1]["url"] == card["url"]
    assert [len(saved[1][key]) for key in ("title", "body", "quote")] == [140, 400, 240]
    store.update(mid, highlights=[dict(private=True)])
    assert "halo_contributions" not in store.get(mid)


@pytest.mark.parametrize("failed", [False, True])
def test_ingest_snapshots_halo_without_blocking_save(qtbot, tmp_path, catalog, failed):
    store, memory, mid = catalog
    adapter = ApplicationUiAdapter(FakeApplicationController(), tmp_path, memory_service=memory)
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    window = MainWindow(adapter, VisualPreferences(settings))
    qtbot.addWidget(window)
    project = store.create("Test")
    window._capturing = dict(project_id=project, mode="live")
    callback = Mock(return_value=CARDS, side_effect=RuntimeError if failed else None)
    window.halo_contributions = callback
    window.memory_ingested(mid)
    qtbot.waitUntil(lambda: not window._jobs.busy)
    callback.assert_called_once_with(project)
    saved = store.get(mid)
    assert saved["project_id"] == project
    assert saved.get("halo_contributions", []) == ([] if failed else list(CARDS))


@pytest.mark.parametrize(
    "title,manual", [("Plan del viernes", False), ("Plan del viernes", True), ("", False)]
)
def test_ai_title(catalog, monkeypatch, title, manual):
    store, _, mid = catalog
    store.update(mid, manual_title=manual)
    controller = Mock()
    controller.get_meeting.return_value = detail(mid)
    prefs = Preferences(enabled=True, ai=True, final_memory_ai=True)
    monkeypatch.setattr(assistant_settings, "read_preferences", lambda path: prefs)
    result = SimpleNamespace(
        error="", input_tokens=1, output_tokens=1, elapsed_seconds=1, changes=(), title=title
    )
    consolidate = Mock(return_value=result)
    monkeypatch.setattr(memory_consolidator, "consolidate", consolidate)
    store.finish(controller, mid)
    consolidate.assert_called_once()
    if manual:
        controller.update_meeting.assert_not_called()
    else:
        assert controller.update_meeting.call_args.args[1].title == (title or auto_title(TEXT))
        if title:
            current = detail(mid)
            controller.get_meeting.return_value = replace(
                current, meeting=replace(current.meeting, title=title)
            )
            store.finish(controller, mid)
            controller.update_meeting.assert_called_once()
            consolidate.assert_called_once()


@pytest.mark.parametrize(
    "secret",
    [
        "Authorization: Bearer AbCdE12345XYZ",
        "Bearer synthetic-example",
        "ghp_abc",
        "gho_abc",
        "github_pat_abc",
        "xoxb-abc",
        "AIza1234567890ABCDEF",
        "eyjabcdef.eyjabcdef.signature",
        "docs.google.com/document/d/AbCdE",
        "docs.google.com:443/document/d/AbCdE",
        "docs.google.com#AbCdE",
        "docs.google.com/",
        "docs.google.com?ref=abc",
        "PIN 1234",
        "DNI 12.345.678",
        "persona@example.org",
        "https://example.org/private",
    ],
)
def test_private_contribution_fields_filtered_before_storage(catalog, secret):
    store, memory, mid = catalog
    clean = "Python 3.13, 21/12, 41.52, 41,52, 2/3, 9 a.m."
    web = dict(CARDS[0], body=clean, url="https://example.org/verified")
    tasks = dict(CARDS[1], category="tasks", body="• probar Python 3.13")
    cards = [
        dict(web, body=secret),
        dict(web, title=secret),
        dict(web, trigger=secret, quote=secret),
        dict(tasks, body=f"• revisar {secret}"),
        dict(tasks, body=f"• revisar {secret}\n• llamar al taller"),
        tasks,
    ]
    store.finish(memory, mid, halo_contributions=cards)
    assert store.get(mid)["halo_contributions"] == [
        web,
        dict(tasks, body="• llamar al taller"),
        tasks,
    ]


def test_private_task_block_removes_numeric_siblings_and_trigger(catalog):
    store, memory, mid = catalog
    task = dict(CARDS[1], category="tasks", body="• llamar al taller")
    cards = [
        dict(
            task,
            body="• guardar PIN\n• anotar 1234 del banco\n• llamar al taller",
            trigger="Tarea: 1234 del banco.",
        )
    ]
    store.finish(memory, mid, halo_contributions=cards)
    assert store.get(mid)["halo_contributions"] == [task]
