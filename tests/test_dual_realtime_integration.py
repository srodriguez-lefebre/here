import json
from dataclasses import asdict, replace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here import logging_setup
from here.application import controller
from here.application.processing import SessionProcessor
from here.intelligence import assistant_semantic as semantic
from here.intelligence import memory_consolidator
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_settings import project_file
from here.intelligence.assistant_types import Preferences
from here.memory.service import MemoryService
from here.recording.models import RecordedAudioSource, RecordingSession
from here.transcription import live_feed
from here.transcription.client import TranscriptionResult
from here.transcription.dual_pipeline import DualRealtimePipeline
from here.transcription.segments import TranscriptSegment
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_preferences import load, save
from here.ui.assistant_session import _context
from loguru import logger
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session
from test_assistant_flow import assistant as assistant
from test_memory_consolidator_ai import TASK, TEXT
from test_memory_consolidator_ai import api as api
from test_projects_flow import home as home


def test_realtime_isolates_live_halo_from_diarized_archive(monkeypatch, tmp_path):
    archive, feed = Mock(), Mock()
    monkeypatch.setattr(controller, "LiveTranscriptionController", archive)
    assert live_feed.LiveDictationFeed.MODEL == "gpt-live-transcribe"
    monkeypatch.setattr(live_feed, "LiveDictationFeed", feed)
    monkeypatch.setattr(controller, "require_provider_key", lambda: "synthetic-test-key")
    core = controller.HereApplicationController(memory_service=Mock())
    request = controller.StartRequest(
        tmp_path, mode="realtime", glossary="Faro", interval_seconds=77
    )
    pipeline = core._start_pipeline(request, 2)
    assert isinstance(pipeline, DualRealtimePipeline)
    options = archive.call_args.kwargs
    assert options["expected_source_count"] == 2
    assert options["on_text"] is None
    assert options["chunking_config"].live_chunk_seconds == 77
    assert options["glossary"] == "Faro"
    assert options["use_alt_transcription_model"] == request.use_alt_transcription_model
    feed.assert_called_once_with(
        expected_source_count=2,
        on_text=core._publish_text,
        glossary="Faro",
    )
    block = np.zeros(2400, dtype=np.int16)
    pipeline.submit_block("mic", block, 24000, 1)
    for factory in (archive, feed):
        factory.return_value.submit_block.assert_called_once_with("mic", block, 24000, 1)
    pipeline.request_abort()
    feed.return_value.request_abort.assert_called_once()
    archive.return_value.request_abort.assert_called_once()


def test_dictation_setup_failure_preserves_archive(monkeypatch, tmp_path):
    archive = Mock()
    monkeypatch.setattr(controller, "LiveTranscriptionController", archive)
    monkeypatch.setattr(controller, "require_provider_key", lambda: "synthetic-test-key")
    monkeypatch.setattr(live_feed, "LiveDictationFeed", Mock(side_effect=RuntimeError))
    core = controller.HereApplicationController(memory_service=Mock())
    request = controller.StartRequest(tmp_path, mode="realtime")
    assert core._start_pipeline(request, 2) is archive.return_value
    assert archive.call_args.kwargs["on_text"] is None


@pytest.mark.parametrize("fails", [False, True])
def test_dual_pipeline_saves_diarized_evidence_or_falls_back(tmp_path, fails):
    path = tmp_path / "source.wav"
    sf.write(path, np.full(16000, 0.1), 16000)
    session = RecordingSession([RecordedAudioSource(path, 16000, 1, 16000, "mic")])
    archive, feed = Mock(), Mock()
    archive.chunk_metadata.return_value = []
    text = "fallback" if fails else "archive"
    result = TranscriptionResult(text, text, segments=[TranscriptSegment(text, 0, 0.5, "A")])
    offline = Mock(return_value=result)
    if fails:
        archive.complete.side_effect = RuntimeError("archive unavailable")
    else:
        archive.complete.return_value = result
    pipeline = DualRealtimePipeline(archive=archive, live_feed=feed)
    artifacts = SessionProcessor(transcribe=offline, retry_delays=()).process(
        session, tmp_path / "sessions", live_controller=pipeline, mode="realtime"
    )
    pipeline.wait_closed()
    feed.complete.assert_not_called()
    archive.complete.assert_called_once()
    assert offline.call_count == int(fails)
    assert sf.info(artifacts.audio_path).frames == 16000
    metadata = json.loads(artifacts.metadata_path.read_text(encoding="utf-8"))
    assert metadata["fallback_used"] is fails
    assert metadata["live_pipeline_used"] is not fails
    assert metadata["transcription_model"] == "gpt-4o-transcribe-diarize"
    assert artifacts.segments_path is not None
    segments = json.loads(artifacts.segments_path.read_text(encoding="utf-8"))["segments"]
    assert [(row["text"], row["speaker"]) for row in segments] == [(text, "A")]


@pytest.mark.parametrize("name", ["final_memory_ai", "project_context"])
def test_memory_consent(assistant, qtbot, tmp_path, name):
    dialog = AssistantDialog(
        assistant.host, assistant.prefs, [], assistant._source, assistant._vote
    )
    qtbot.addWidget(dialog)
    control = getattr(dialog, name)
    assert not control.isEnabled() and not control.isChecked()
    dialog.ai.click()
    assert control.isEnabled() and control.isChecked()
    control.click()
    assert control.isEnabled() and not control.isChecked()
    assert not getattr(dialog.preferences(), name)
    control.click()
    path = project_file(tmp_path, "demo")
    assert save(path, dialog.preferences())
    assert getattr(load(path), name) and not load(path).live_memory
    dialog.ai.click()
    assert not control.isEnabled() and not control.isChecked()
    assert not getattr(dialog.preferences(), name)


@pytest.mark.parametrize("project_context", [True, False])
def test_semantic_project_digest_requires_consent(assistant, project_context, qtbot, monkeypatch):
    assistant.prefs = replace(
        assistant.prefs, ai=True, live_memory=not project_context, project_context=project_context
    )
    assistant.set_context(
        [
            dict(
                meeting_id="m",
                title="Ventas",
                started_at="2026",
                text="Hay que enviar el contrato. El monitor cuesta 150 USD por unidad.",
            )
        ]
    )
    calls = []

    def evaluate(payload, prefs, cancelled):
        calls.append(payload)
        return semantic.SemanticOutcome("silent", reason="not_helpful")

    monkeypatch.setattr(semantic, "evaluate", evaluate)
    assistant.feed("Qué lindo día, no sé qué temperatura hará afuera.")
    qtbot.waitUntil(lambda: len(calls) == 1)
    payload = calls[0]
    if project_context:
        assert any("contrato" in task for task in payload.open_tasks)
        assert any("monitor" in topic for topic in payload.project_topics)
    else:
        assert payload.open_tasks == payload.project_topics == ()


def _ingest_final(tmp_path, store, mid, text):
    session = make_session(tmp_path / mid, meeting_id=mid, transcript_text=text)
    assert MemoryService(store.root).ingest_session(session.directory).status == "inserted"


def _final_consent(store, project, enabled):
    prefs = Preferences(enabled=True, ai=True, final_memory_ai=enabled)
    project_file(store.root, project).write_text(json.dumps(asdict(prefs)), encoding="utf8")


def test_final_memory_roundtrip(home, tmp_path, api):
    _, calls, _ = api
    store = home._projects
    project = store.create("Prueba")
    private = "33333333-3333-4333-8333-333333333333"
    _ingest_final(tmp_path, store, MEETING_ID, f"Hay que {TASK}.")
    _ingest_final(tmp_path, store, private, "Hay que revisar Secreto.")
    store.update(MEETING_ID, project_id=project)
    store.update(private, project_id=project, highlights=[dict(private=True)])
    text = TEXT + "\nHay que imprimir el cartel."
    _ingest_final(tmp_path, store, OTHER_MEETING_ID, text)
    _final_consent(store, project, True)
    sink = logging_setup._ProductSink(tmp_path)
    sink.directory.mkdir(exist_ok=True)
    sink.lease.parent.mkdir(exist_ok=True)
    sink.lease.touch()
    handler = logger.add(sink, format=lambda _: "")
    try:
        store.finish(home._controller, OTHER_MEETING_ID, project=project)
    finally:
        logger.remove(handler)
    assert len(calls) == 1
    payload = json.loads(calls[0]["input"])
    assert payload["open_tasks"] == [TASK]
    assert "Secreto" not in str(payload)
    assert "imprimir el cartel" in payload["transcript"]
    index = store.get(OTHER_MEETING_ID)["memory_review"]
    assert index["version"] == 2
    engine = Engine()
    engine.set_context(_context(home._controller, project))
    tasks, topics = engine.live_project_digest()
    assert "imprimir el cartel" in tasks and TASK not in tasks
    assert "inauguración" in topics
    disk = (sink.directory / "here.log").read_text("utf8")
    events = [json.loads(line) for line in disk.splitlines()]
    (event,) = [e for e in events if e.get("event") == "memory_consolidated"]
    assert (event["input_tokens"], event["output_tokens"]) == (123, 42)
    assert all(word not in disk for word in ("Secreto", "cafetera", "cartel", "lunes"))


@pytest.mark.parametrize("mode", ["disabled", "private", "exception", "error", "empty"])
def test_final_memory_gates_and_fallback(home, tmp_path, monkeypatch, mode):
    store = home._projects
    project = store.create("Prueba")
    _ingest_final(tmp_path, store, MEETING_ID, "Hay que imprimir el cartel.")
    _final_consent(store, project, mode != "disabled")
    calls = []

    def consolidate(payload, prefs):
        calls.append(payload)
        if mode == "exception":
            raise RuntimeError("synthetic")
        return memory_consolidator.ConsolidationResult(error="timeout" if mode == "error" else "")

    monkeypatch.setattr(memory_consolidator, "consolidate", consolidate)
    marks = [dict(private=True)] if mode == "private" else []
    store.finish(home._controller, MEETING_ID, project=project, marks=marks)
    assert len(calls) == (0 if mode in ("disabled", "private") else 1)
    data = store.get(MEETING_ID)
    if mode == "private":
        assert "memory_review" not in data
    else:
        assert data["memory_review"]["version"] == 1
        engine = Engine()
        engine.set_context(_context(home._controller, project))
        assert "imprimir el cartel" in engine.live_project_digest()[0]


@pytest.mark.parametrize("existing", [False, True])
def test_private_marks_override_membership(home, tmp_path, monkeypatch, existing):
    store = home._projects
    project = store.create("Prueba") if existing else "general"
    _ingest_final(tmp_path, store, MEETING_ID, "Hay que imprimir el cartel.")
    if existing:
        store.update(MEETING_ID, project_id=project)
    _final_consent(store, project, True)
    send = Mock()
    monkeypatch.setattr(memory_consolidator, "consolidate", send)
    store.finish(
        home._controller,
        MEETING_ID,
        project=project if existing else None,
        marks=[dict(private=True)],
    )
    send.assert_not_called()
    assert MEETING_ID not in store.shareable_ids(project)


def test_revoke_prior_during_replay(home, tmp_path, monkeypatch):
    store = home._projects
    for mid in (MEETING_ID, OTHER_MEETING_ID):
        _ingest_final(tmp_path, store, mid, "Hay que imprimir el cartel.")
    _final_consent(store, "general", True)
    replay = Engine.set_context

    def revoke(engine, entries):
        replay(engine, entries)
        store.update(MEETING_ID, highlights=[dict(private=True)])

    monkeypatch.setattr(Engine, "set_context", revoke)
    send = Mock()
    monkeypatch.setattr(memory_consolidator, "consolidate", send)
    store.finish(home._controller, OTHER_MEETING_ID)
    send.assert_not_called()


def test_legacy_live_memory_grants_no_project_context(tmp_path):
    path = project_file(tmp_path, "demo")
    data = asdict(Preferences(enabled=True, ai=True, live_memory=True))
    data.pop("project_context", None)
    data.pop("final_memory_ai")
    path.write_text(json.dumps(data), encoding="utf8")
    prefs = load(path)
    assert prefs.live_memory
    payload = semantic.SemanticInput("¿Y mañana?", open_tasks=("Nacar",), project_topics=("Coral",))
    body = json.loads(semantic._request_data(payload, prefs))
    assert "open_tasks" not in body and "project_topics" not in body
    assert not prefs.project_context


@pytest.mark.parametrize("invalid", [1, "yes", None])
def test_invalid_project_permission(tmp_path, invalid):
    path = project_file(tmp_path, "demo")
    data = asdict(Preferences(enabled=True, ai=True))
    data["project_context"] = invalid
    path.write_text(json.dumps(data), encoding="utf8")
    assert not load(path).enabled
