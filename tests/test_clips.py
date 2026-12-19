from pathlib import Path

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from here.memory.clips import import_audio, load_audio, public_frames, write_clip
from here.memory.service import MemoryService


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "original.flac"
    sf.write(path, np.repeat([0.1, 0.9, 0.3], 8000), 8000)
    return path


def test_import_without_network_and_export_excludes_private(audio, tmp_path):
    root = tmp_path / "data"
    original = audio.read_bytes()
    mid = import_audio(root, audio)
    detail = MemoryService(root).get_meeting(mid)
    assert detail.meeting.title == "original"
    assert detail.meeting.duration_ms == 3000
    assert detail.meeting.status == "completed"
    source = load_audio(root, mid)
    assert max(source.peaks) > 0.8
    dest = tmp_path / "clip.wav"
    spans = public_frames(8000, 24000, [(0, 3)], [(1, 2)])
    write_clip(source.path, dest, spans)
    values, rate = sf.read(dest)
    assert rate == 8000 and len(values) == 16000
    assert max(values) < 0.31
    with pytest.raises(FileExistsError):
        write_clip(source.path, dest, spans)
    assert audio.read_bytes() == original
    source.path.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        load_audio(root, mid)


def test_ranges_merge_and_subtract_conservatively():
    assert public_frames(10, 100, [(1, 6), (5, 12)], [(1.15, 2.11), (4, 7)]) == [
        (10, 11),
        (22, 40),
        (70, 100),
    ]
    invalid: list[list[tuple[float, float]]] = [[(0, 12)], [(2, 1)], [(0, float("nan"))]]
    for blocked in invalid:
        with pytest.raises(ValueError):
            public_frames(10, 100, [(1, 6)], blocked)


def test_panel_idle_without_audio_backend(qtbot):
    from here.ui.clips import ClipPanel

    panel = ClipPanel()
    qtbot.addWidget(panel)
    assert panel.source_settled
    panel.clear()


def test_publish_full_but_never_splice_timed_evidence(audio, tmp_path, monkeypatch):
    from here.memory import clips
    from here.transcription.client import TranscriptionResult

    root = tmp_path / "root"
    mid = import_audio(root, audio)
    source = load_audio(root, mid)

    def fake(session, **options):
        if session.duration_seconds == 2:
            assert sf.read(session.sources[0].path)[0].max() < 0.31
        return TranscriptionResult("prueba", "prueba")

    monkeypatch.setattr(clips, "transcribe_recording_session", fake)
    monkeypatch.setattr(clips, "resolve_transcription_models", lambda **kw: ("fake", "", False))
    assert clips.transcribe_audio(root, source, [(0, 8000), (16000, 24000)], False) == "prueba"
    service = MemoryService(root)
    assert len(service.get_meeting(mid).revisions) == 1
    clips.transcribe_audio(root, source, [(0, 24000)], False)
    detail = service.get_meeting(mid)
    assert len(detail.revisions) == 2
    assert len(detail.audio_assets) == 1
    assert load_audio(root, mid).path == source.path
    assert detail.meeting.started_at is None


def test_panel_select_save_filter(qtbot, tmp_path, audio, monkeypatch):
    from here.memory.projects import ProjectStore
    from here.ui.clips import ClipPanel
    from PySide6.QtWidgets import QFileDialog

    root = tmp_path / "store"
    store = ProjectStore(root)
    panel = ClipPanel()
    qtbot.addWidget(panel)
    project = store.create("Privado")
    with qtbot.waitSignal(panel.imported, timeout=10000) as capture:
        panel.import_file(root, audio, project)
    (mid,) = capture.args
    assert store.ids(project) == (mid,)
    assert store.get(mid)["audio_only"] is True
    panel.open_meeting(root, mid, store)
    qtbot.waitUntil(lambda: panel.wave.source is not None, timeout=10000)
    panel._select(1, 2)
    panel.private.setChecked(True)
    panel.name.setText("Secreto")
    panel._edit(False)
    assert store.get(mid)["highlights"][0]["name"] == "Secreto"
    panel.marks.setCurrentIndex(0)
    target = tmp_path / "public.wav"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(target), ""))
    panel._process(True)
    qtbot.waitUntil(lambda: panel.controls.isEnabled(), timeout=10000)
    assert sf.read(target)[0].max() < 0.31
    panel.clear()


def test_catalog_audio_without_revision(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from uuid import uuid4

    from here.memory.artifacts import file_hash
    from here.memory.clips import transcribe_audio
    from here.memory.models import AudioAsset, Meeting, MeetingStatus
    from here.transcription.client import TranscriptionResult

    mid = str(uuid4())
    path = tmp_path / "meetings" / mid / "audio.wav"
    path.parent.mkdir(parents=True)
    sf.write(path, np.zeros(8000), 8000)
    service = MemoryService(tmp_path)
    with service._operation() as repo, repo.transaction():
        repo.insert_meeting(Meeting(mid, status=MeetingStatus.COMPLETED))
        repo.insert_audio_asset(
            AudioAsset(
                str(uuid4()),
                mid,
                path.relative_to(tmp_path).as_posix(),
                path.stat().st_size,
                file_hash(path),
                "PCM_16",
                8000,
                1,
                1000,
            )
        )
    source = load_audio(tmp_path, mid)
    assert source.duration == 1 and not source.segments
    monkeypatch.setitem(
        sys.modules,
        "here.transcription.local_engine",
        SimpleNamespace(transcribe_local=lambda wav: TranscriptionResult("local", "local")),
    )
    assert transcribe_audio(tmp_path, source, [(0, 8000)], True) == "local"
    assert service.get_meeting(mid).revisions[0].provider == "local"
    assert load_audio(tmp_path, mid).path == path
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        load_audio(tmp_path, mid)


def test_prompt_budget_charge_and_cache(qtbot, tmp_path, audio, monkeypatch):
    from here.memory.projects import ProjectStore
    from here.ui import clips
    from PySide6.QtWidgets import QMessageBox

    root = tmp_path / "root"
    store = ProjectStore(root)
    mid = import_audio(root, audio)
    panel = clips.ClipPanel()
    qtbot.addWidget(panel)
    panel.open_meeting(root, mid, store)
    qtbot.waitUntil(lambda: panel.wave.source is not None, timeout=10000)
    panel._select(1, 2)
    sent = []

    def fake(root, source, spans, local):
        sent.append(spans)
        return "Cerramos la etapa inicial."

    monkeypatch.setattr(clips, "transcribe_audio", fake)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    panel._process(False)
    assert not sent and panel.controls.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    store.configure("general", rate=6.0, limit=0.01)
    panel._process(False)
    assert not sent and panel.controls.isEnabled()
    store.configure("general", limit=1.0)
    panel._process(False)
    qtbot.waitUntil(lambda: panel.controls.isEnabled(), timeout=10000)
    assert sent == [[(8000, 16000)]]
    assert store.budget("general")[1] == pytest.approx(0.1)
    assert store.get(mid)["clip_result"]["summary"] == "Cerramos la etapa inicial."
