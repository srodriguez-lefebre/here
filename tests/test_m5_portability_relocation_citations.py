"""Synthetic A+B cutover coverage for portable audio and citation custody."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import wave
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from fixtures.m5_native_portable_retry_cases import (
    NativePortableRetryCases,
)
from fixtures.m5_native_portable_retry_cases import (
    native_portable_retry_cases as native_portable_retry_cases,
)
from fixtures.m5_portability_relocation_cases import make_portability_relocation_cases
from here.application.composition import RootAdmission
from here.application.migration import MigrateDataRoot, delete_relocated_meeting
from here.config import paths, settings
from here.intelligence.models import Answer, QuestionRequest
from here.intelligence.providers import ProviderClaim, ProviderResult
from here.intelligence.retrieval import Retriever
from here.intelligence.service import _Execution, _Preparation
from here.intelligence.store import AnswerStore, _cache_key
from here.intelligence.verifier import Verified, verify
from here.memory import service
from here.memory.database import open_library
from here.memory.models import AudioAsset, Citation, CitationTarget, MeetingDetail, Segment
from here.memory.portability import PortabilityService
from here.memory.search import SearchService
from here.memory.service import MemoryService
from memory_fixtures import FIRST_MARK, MEETING_ID, OTHER_MEETING_ID, make_session
from test_application_native_recording_deletion import library as library
from test_application_native_recording_deletion import recording as recording
from test_m5_portable_answers_import import _durable_rows
from test_memory_delete import _hidden, _lose_database

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses native portable export")


@pytest.fixture(name="tmp_path")
def citation_tmp_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Keep the nested snapshots and imported recording fixtures within Windows path limits.
    return tmp_path_factory.mktemp("citations")


def _import(memory: MemoryService, archive: Path, identity: str) -> MeetingDetail:
    report = PortabilityService(memory).import_archive(archive, lambda _: None, lambda: False)
    assert [(row.meeting_id, row.status) for row in report.meetings] == [(identity, "inserted")]
    return memory.get_meeting(identity)


def _active_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryService:
    for variable in ("HERE_DATA_DIR", "HERE_ENV_FILE", "TRANSCRIPTIONS_DIR"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "profile"))
    project = tmp_path / "development"
    project.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", project)
    fixed_file = paths.get_preferences_path()
    fixed_file.parent.mkdir(parents=True)
    root = tmp_path / "original-library"
    fixed_file.write_text(
        json.dumps({"schema_version": 1, "data_dir": str(root)}), encoding="utf-8"
    )
    sessions = root / "sessions"
    sessions.mkdir(parents=True)
    return MemoryService(root, sessions_root=sessions)


def _move(memory: MemoryService, target: Path) -> MemoryService:
    assert paths.get_data_dir() == memory.data_dir
    moved = MigrateDataRoot(memory, admission=RootAdmission().relocation).run(target)
    assert moved.status == "completed", moved
    assert paths.get_data_dir() == target
    assert settings.get_settings().TRANSCRIPTIONS_DIR == target / "sessions"
    return MemoryService(
        paths.get_data_dir(), sessions_root=settings.get_settings().TRANSCRIPTIONS_DIR
    )


def _citation(identity: str, segment: Segment) -> Citation:
    start = 4
    end = len(segment.text) - 1
    return Citation(identity, segment.revision_id, segment.id, segment.text[start:end], start, end)


def _linked_asset(detail: MeetingDetail, citation: Citation) -> AudioAsset:
    (link,) = (
        link for link in detail.revision_audio_assets if link.revision_id == citation.revision_id
    )
    assert (link.meeting_id, link.ordinal) == (citation.meeting_id, 0)
    (asset,) = (asset for asset in detail.audio_assets if asset.id == link.asset_id)
    return asset


def _assert_evidence(target: CitationTarget, citation: Citation, segment: Segment) -> None:
    assert (target.meeting_id, target.revision_id, target.segment_id) == (
        citation.meeting_id,
        citation.revision_id,
        citation.segment_id,
    )
    assert target.text == segment.text
    assert (target.start_ms, target.end_ms, target.timing_source) == (
        segment.start_ms,
        segment.end_ms,
        segment.timing_source,
    )


def _assert_playback(
    memory: MemoryService, target: CitationTarget, asset: AudioAsset, sample: int
) -> None:
    assert target.audio_path == memory.data_dir.resolve() / asset.relative_path
    assert target.audio_path is not None and target.start_ms is not None
    payload = target.audio_path.read_bytes()
    assert (len(payload), hashlib.sha256(payload).hexdigest()) == (asset.size_bytes, asset.sha256)
    with wave.open(str(target.audio_path), "rb") as pcm:
        assert pcm.getsampwidth() == 2 and pcm.getnchannels() == 1
        pcm.setpos(target.start_ms * pcm.getframerate() // 1000)
        assert int.from_bytes(pcm.readframes(1), "little", signed=True) == sample


def test_move_preserves_omitted_audio_and_citation_evidence(tmp_path, monkeypatch):
    cases = make_portability_relocation_cases(tmp_path / "packages-input")
    original = _active_library(tmp_path, monkeypatch)
    detail = _import(original, cases.omitted_archive, OTHER_MEETING_ID)
    (segment,) = detail.segments
    citation = _citation(OTHER_MEETING_ID, segment)
    asset = _linked_asset(detail, citation)
    assert (asset.status, asset.sha256, asset.size_bytes) == (
        "missing",
        cases.missing.sha256,
        cases.missing.size_bytes,
    )
    before = original.resolve_citation(citation)
    _assert_evidence(before, citation, segment)
    assert (before.text, before.start_ms, before.end_ms) == (
        cases.missing.text,
        cases.missing.start_ms,
        cases.missing.end_ms,
    )
    assert (before.status, before.audio_path) == ("missing", None)
    assert not list(original.data_dir.rglob("*.wav"))

    active = _move(original, tmp_path / "relocated")
    moved = active.get_meeting(OTHER_MEETING_ID)
    assert moved.meeting == detail.meeting
    assert [replace(revision, origin="") for revision in moved.revisions] == [
        replace(revision, origin="") for revision in detail.revisions
    ]
    assert moved.segments == detail.segments
    assert moved.revision_audio_assets == detail.revision_audio_assets
    assert moved.audio_assets == detail.audio_assets
    assert active.resolve_citation(citation) == before
    assert not list(active.data_dir.rglob("*.wav"))
    assert not list(original.data_dir.rglob("*.wav"))


def test_moved_portable_citations_use_active_group(tmp_path, monkeypatch):
    cases = make_portability_relocation_cases(tmp_path / "packages-input")
    original = _active_library(tmp_path, monkeypatch)
    detail = _import(original, cases.included_archive, MEETING_ID)
    historical, current = detail.revisions
    assert detail.meeting.active_revision_id == current.id
    (first,) = (segment for segment in detail.segments if segment.revision_id == historical.id)
    (marked,) = (
        segment for segment in detail.segments if segment.id == cases.seek.citation.segment_id
    )
    assert (marked.text, marked.start_ms, marked.end_ms) == (
        cases.seek.text,
        cases.seek.start_ms,
        cases.seek.end_ms,
    )
    old_targets = []
    for segment, status, sample in (
        (first, "historical", FIRST_MARK),
        (marked, "current", cases.seek.first_sample_at_start),
    ):
        assert sample is not None
        citation = _citation(MEETING_ID, segment)
        asset = _linked_asset(detail, citation)
        before = original.resolve_citation(citation)
        _assert_evidence(before, citation, segment)
        assert before.status == status
        assert (asset.size_bytes, asset.sha256) == (cases.seek.size_bytes, cases.seek.sha256)
        _assert_playback(original, before, asset, sample)
        old_targets.append((citation, asset, before, sample))
    controls = {cases.included_archive: cases.included_archive.read_bytes()}
    for _, asset, _, _ in old_targets:
        old_wav = original.data_dir / asset.relative_path
        controls[old_wav] = old_wav.read_bytes()

    active = _move(original, tmp_path / "relocated")
    moved = active.get_meeting(MEETING_ID)
    assert moved.revision_audio_assets == detail.revision_audio_assets
    assert moved.audio_assets == detail.audio_assets

    def forbid_external_audio(path) -> None:
        if isinstance(path, (str, Path)):
            assert Path(path).absolute() not in controls

    real_open = io.open
    real_hash = service.file_hash

    def observed_open(path, *args, **kwargs):
        forbid_external_audio(path)
        return real_open(path, *args, **kwargs)

    def observed_hash(path, *args, **kwargs):
        forbid_external_audio(path)
        return real_hash(path, *args, **kwargs)

    with monkeypatch.context() as observed:
        observed.setattr(io, "open", observed_open)
        observed.setattr(service, "file_hash", observed_hash)
        for citation, asset, before, sample in old_targets:
            resolved = active.resolve_citation(citation)
            assert resolved == replace(before, audio_path=active.data_dir / asset.relative_path)
            _assert_playback(active, resolved, asset, sample)
    assert {path: path.read_bytes() for path in controls} == controls


def test_moved_native_revision_can_reuse_portable_audio(tmp_path, monkeypatch):
    cases = make_portability_relocation_cases(tmp_path / "packages-input")
    original = _active_library(tmp_path, monkeypatch)
    detail = _import(original, cases.included_archive, MEETING_ID)
    native_text = "Synthetic violet schedule after the import."
    native = make_session(
        original.data_dir / "sessions" / "retry",
        meeting_id=MEETING_ID,
        transcript_text=native_text,
        segments=[{"text": native_text, "start": 1.25, "end": 1.75}],
    )
    revised = original.ingest_session(
        native.directory, revision_of=detail.meeting.active_revision_id
    )
    assert (revised.status, revised.meeting_id) == ("revised", MEETING_ID)
    mixed = original.get_meeting(MEETING_ID)
    assert mixed.audio_assets == detail.audio_assets
    assert native.audio_sha256 == mixed.audio_assets[0].sha256
    (new_segment,) = (
        segment
        for segment in mixed.segments
        if segment.revision_id == mixed.meeting.active_revision_id
    )
    (portable_segment,) = (
        segment for segment in mixed.segments if segment.id == cases.seek.citation.segment_id
    )
    citations = [_citation(MEETING_ID, segment) for segment in (portable_segment, new_segment)]
    asset = _linked_asset(mixed, citations[0])
    assert _linked_asset(mixed, citations[1]) == asset
    before = tuple(original.resolve_citation(citation) for citation in citations)
    assert [result.status for result in before] == ["historical", "current"]
    assert all(result.audio_path == original.data_dir / asset.relative_path for result in before)

    context_text = "Synthetic amber room reservation."
    context = make_session(
        original.data_dir / "sessions" / "context",
        meeting_id=OTHER_MEETING_ID,
        transcript_text=context_text,
        segments=[{"text": context_text, "start": None, "end": None}],
    )
    assert original.ingest_session(context.directory).status == "inserted"
    meeting_ids = (MEETING_ID, OTHER_MEETING_ID)
    request = QuestionRequest("Synthetic", meeting_ids=meeting_ids)
    retrieval = Retriever(SearchService(lambda: open_library(original.data_dir))).retrieve(request)
    assert {block.text for block in retrieval.blocks} == {native_text, context_text}
    (cited_block,) = (block for block in retrieval.blocks if block.segment_id == new_segment.id)
    quote = citations[1].quote
    assert quote is not None
    reply = ProviderResult(
        claims=[
            ProviderClaim(
                kind="synthesis",
                text=native_text,
                evidence_ids=[cited_block.id],
                quotes=[quote],
                uncertainty=False,
            )
        ],
        extractions=[],
    )
    verified = verify(reply, retrieval.blocks, retrieval.snapshot)
    assert isinstance(verified, Verified), verified
    (claim,) = verified.claims
    assert claim.citations == (citations[1],)
    prepared = _Preparation(request, retrieval)
    key = _cache_key(prepared)
    original_store = AnswerStore(original)
    saved = original_store.save(
        _Execution(Answer(coverage=retrieval.coverage, claims=verified.claims), prepared),
        key,
        Event(),
    )
    assert saved.answer_id is not None
    cached = original_store.find_cached(key, prepared)
    assert cached is not None and cached.cached and cached.answer_id == saved.answer_id
    durable = _durable_rows(original)
    ((answer_row,), claims, claim_citations) = durable
    assert answer_row["id"] == saved.answer_id and answer_row["question"] == request.question
    expected_inventory = sorted(
        [block.meeting_id, block.revision_id, block.content_hash] for block in retrieval.blocks
    )
    assert json.loads(answer_row["source_inventory_json"]) == expected_inventory

    active = _move(original, tmp_path / "relocated")
    assert active.get_meeting(MEETING_ID).revision_audio_assets == mixed.revision_audio_assets
    expected = tuple(
        replace(target, audio_path=active.data_dir / asset.relative_path) for target in before
    )
    assert tuple(active.resolve_citation(citation) for citation in citations) == expected
    portability = PortabilityService(active)
    exported = portability.export(
        meeting_ids, tmp_path / "mixed-grounded.here.zip", True, lambda _: None, lambda: False
    )
    assert exported.included_answer_ids == (saved.answer_id,) and exported.omitted_answer_ids == ()

    _lose_database(active.data_dir, tmp_path)
    active.reconcile()
    rebuilt = active.get_meeting(MEETING_ID)
    assert rebuilt.revision_audio_assets == mixed.revision_audio_assets
    assert rebuilt.meeting.active_revision_id == mixed.meeting.active_revision_id
    assert tuple(active.resolve_citation(citation) for citation in citations) == expected
    store = AnswerStore(active)
    assert store.history() == ()
    assert _durable_rows(active) == ((), (), ())

    replay = portability.import_archive(exported.path, lambda _: None, lambda: False)
    assert {row.meeting_id: row.status for row in replay.meetings} == dict.fromkeys(
        meeting_ids, "unchanged"
    )
    assert replay.answer_publication is None
    (restored,) = store.history()
    assert restored.answer_id == saved.answer_id
    assert restored.original_question == request.question and restored.answer == saved.answer
    ((replayed_row,), replayed_claims, replayed_citations) = _durable_rows(active)
    assert (replayed_row["id"], replayed_row["question"]) == (saved.answer_id, request.question)
    assert json.loads(replayed_row["source_inventory_json"]) == expected_inventory
    assert (replayed_claims, replayed_citations) == (claims, claim_citations)
    presented = store.present(restored)
    assert presented is not None and presented.targets == {citations[1]: expected[1]}

    rebuilt_retrieval = Retriever(SearchService(lambda: open_library(active.data_dir))).retrieve(
        request
    )
    rebuilt_prepared = _Preparation(request, rebuilt_retrieval)
    assert _cache_key(rebuilt_prepared) == key
    assert store.find_cached(key, rebuilt_prepared) is None

    receipt = (
        active.data_dir
        / "meetings"
        / MEETING_ID
        / "revisions"
        / new_segment.revision_id
        / "catalog.json"
    )
    receipt_bytes = receipt.read_bytes()
    held_receipt = tmp_path / "held-native-catalog.json"
    receipt.rename(held_receipt)
    try:
        assert active.resolve_citation(citations[0]) == expected[0]
        assert active.resolve_citation(citations[1]) == replace(
            expected[1], status="missing", audio_path=None
        )
    finally:
        held_receipt.rename(receipt)
    assert receipt.read_bytes() == receipt_bytes
    assert tuple(active.resolve_citation(citation) for citation in citations) == expected


def test_moved_native_and_imported_history_keeps_distinct_custody(
    native_portable_retry_cases: NativePortableRetryCases, tmp_path: Path
) -> None:
    cases = native_portable_retry_cases
    original = cases.memory
    portable_id = cases.portable_citation.meeting_id
    archive = (
        PortabilityService(cases.portable_source)
        .export((portable_id,), tmp_path / "waypoint.here.zip", True, lambda _: None, lambda: False)
        .path
    )
    detail = _import(original, archive, portable_id)
    asset = _linked_asset(detail, cases.portable_citation)
    before = original.resolve_citation(cases.portable_citation)
    assert before.status == "current"
    _assert_playback(original, before, asset, cases.portable_sample_at_start)
    external = {
        archive: archive.read_bytes(),
        **{file: file.read_bytes() for file in cases.portable_session.directory.iterdir()},
        **cases.preserved_controls,
    }

    active = _move(original, tmp_path / "relocated")
    for root in (original.data_dir, active.data_dir):
        assert {
            p: (root / p).read_bytes() for p in cases.native_originals
        } == cases.native_originals
    identity = cases.native.meeting.id
    deleted = delete_relocated_meeting(active, identity)
    assert deleted.status == "completed", deleted
    for memory in (original, active):
        _hidden(memory, identity)
        assert all(not (memory.data_dir / relative).exists() for relative in cases.native_originals)
    resolved = active.resolve_citation(cases.portable_citation)
    assert resolved == replace(before, audio_path=active.data_dir / asset.relative_path)
    _assert_playback(active, resolved, asset, cases.portable_sample_at_start)

    imported_deleted = delete_relocated_meeting(active, portable_id)
    assert imported_deleted.status == "completed", imported_deleted
    for memory in (original, active):
        _hidden(memory, portable_id)
    assert {path: path.read_bytes() for path in external} == external
