"""Exercise the local service with a real temporary catalog and R50 reads."""

import socket
from contextlib import closing
from threading import Event

import pytest
from test_memory_search import _Factory, _open_catalog, _publish
from test_memory_search_guarded import _record

from here.intelligence.models import Budget, ExtractionRequest, ProviderUnavailable, QuestionRequest
from here.intelligence.retrieval import Retriever
from here.memory.search import SearchService
from here.memory.service import MemoryService

_ABSTENTION = "No encontré evidencia suficiente en las reuniones seleccionadas"
_FIRST = "Cobalto 🌱: café, cafe\u0301."
_SECOND = "Cobalto está en el informe sintético."
_CONTEXT = "Acordamos revisar el inventario."


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def deny_network(*args, **kwargs):
        pytest.fail("A grounded local request opened a network connection")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    library, repo = _open_catalog(tmp_path)
    with closing(library):
        first, first_revision, first_segments = _publish(
            repo,
            41,
            title="Informe Ámbar",
            date="2026-02-02T09:00:00+00:00",
            texts=(_FIRST, _CONTEXT),
            timing={"start_ms": 0, "end_ms": 10, "timing_source": "imported_explicit"},
        )
        second, _, second_segments = _publish(repo, 42, texts=(_SECOND,))
        third, _, _ = _publish(repo, 43, texts=("Otro informe sin el término buscado.",))
        yield tmp_path, repo, first, first_revision, first_segments, second, second_segments, third


def _service(root, *, factory=None):
    from here.intelligence.service import IntelligenceService

    return IntelligenceService(Retriever(SearchService(_Factory(root) if factory is None else factory)))


def test_default_local_answer_returns_literal_resolvable_multi_meeting_matches(catalog):
    root, _, first, _, first_segments, second, second_segments, third = catalog
    answer = _service(root).ask(
        QuestionRequest("Cobalto", meeting_ids=(first, second, third)), Event()
    )

    assert answer.mode == "local"
    assert answer.model is None
    assert answer.status == "ok"
    assert answer.coverage.meetings == 2
    memory = MemoryService(root)
    actual = {}
    for claim in answer.claims:
        assert claim.kind == "evidence"
        (citation,) = claim.citations
        target = memory.resolve_citation(citation)
        assert citation.quote == claim.text
        assert citation.quote in target.text
        if citation.segment_id == first_segments[0]:
            assert target.title == "Informe Ámbar"
            assert target.started_at
            assert target.start_ms == 0
        if citation.segment_id == second_segments[0]:
            assert target.start_ms is None
        actual[citation.segment_id] = claim.text
    assert actual[first_segments[0]] == _FIRST
    assert actual[second_segments[0]] == _SECOND


def test_same_selected_meeting_has_no_hit_for_match_but_allows_explicit_summary(catalog):
    root, _, first, _, _, _, _, _ = catalog
    service = _service(root)

    match = service.ask(QuestionRequest("Nébula", meeting_ids=(first,)), Event())
    assert match.status == "insufficient_evidence"
    assert match.message == _ABSTENTION
    assert match.claims == ()
    assert match.extractions == ()
    assert match.coverage.segments == 0

    summary = service.ask(
        QuestionRequest("Nébula", meeting_ids=(first,), purpose="summary"), Event()
    )
    assert summary.status == "ok"
    assert {claim.text for claim in summary.claims} == {_FIRST, _CONTEXT}


def test_extraction_returns_grounded_candidates_and_surfaces_truncation(catalog):
    root, _, first, _, segments, _, _, _ = catalog
    result = _service(root).extract(
        ExtractionRequest(first, kinds=("decision",)), Event()
    )

    assert result.status == "ok"
    (candidate,) = result.extractions
    assert candidate.text in _CONTEXT
    (citation,) = candidate.citations
    assert citation.segment_id == segments[1]
    assert MemoryService(root).resolve_citation(citation).text == _CONTEXT

    capped = _service(root).extract(
        ExtractionRequest(first, kinds=("decision",), budget=Budget(total=1)), Event()
    )
    assert capped.coverage.truncated
    assert capped.coverage.segments == 1
    assert capped.extractions == ()


def test_explicit_provider_without_key_is_unavailable_without_network(catalog):
    root, _, first, _, _, _, _, _ = catalog
    with pytest.raises(ProviderUnavailable):
        _service(root).ask(
            QuestionRequest("Cobalto", meeting_ids=(first,), mode="provider"), Event()
        )


def test_cancellation_at_progress_discards_already_read_evidence(catalog):
    root, _, first, _, _, _, _, _ = catalog
    cancellation = Event()
    progress_segments = []

    def cancel_after_batch(coverage):
        progress_segments.append(coverage.segments)
        cancellation.set()

    result = _service(root).extract(
        ExtractionRequest(first), cancellation, progress=cancel_after_batch
    )

    assert len(progress_segments) == 1
    assert progress_segments[0] > 0
    assert result.status == "cancelled"
    assert result.claims == ()
    assert result.extractions == ()


@pytest.mark.parametrize("method", ("ask", "extract"))
@pytest.mark.parametrize("change", ("source_text", "pending_registry"))
def test_evidence_invalidated_after_retrieval_prevents_publication(catalog, method, change):
    root, repo, first, _, segments, _, _, _ = catalog
    changed = False

    def change_after_batch(coverage):
        nonlocal changed
        assert coverage.segments > 0
        if changed:
            return
        if change == "pending_registry":
            _record(root, first, phase="pending")
        else:
            with repo.transaction():
                repo.library.execute(
                    "UPDATE segments SET text = ? WHERE id = ?",
                    ("Fuente modificada después de la lectura.", segments[1]),
                )
        changed = True

    service = _service(root)
    if method == "ask":
        result = service.ask(
            QuestionRequest("inventario", meeting_ids=(first,)),
            Event(),
            progress=change_after_batch,
        )
    else:
        result = service.extract(
            ExtractionRequest(first),
            Event(),
            progress=change_after_batch,
        )

    assert changed
    assert result.status == "insufficient_evidence"
    assert result.claims == ()
    assert result.extractions == ()


def test_pre_cancelled_question_never_opens_catalog(catalog):
    root, _, first, _, _, _, _, _ = catalog
    cancellation = Event()
    cancellation.set()

    def refuse_catalog():
        pytest.fail("A pre-cancelled request opened the evidence catalog")

    answer = _service(root, factory=refuse_catalog).ask(
        QuestionRequest("Cobalto", meeting_ids=(first,)), cancellation
    )

    assert answer.status == "cancelled"
    assert answer.claims == ()


def test_summary_cancels_at_a_real_ordinal_boundary(tmp_path, monkeypatch):
    library, repo = _open_catalog(tmp_path)
    with closing(library):
        meeting, _, _ = _publish(repo, 44, texts=tuple(f"Fragmento {i}." for i in range(9)))

    snapshots = []
    original = Retriever.retrieve

    def observe(retriever, request, **continuation):
        if snapshots:
            pytest.fail("Cancellation allowed a second ordinal batch")
        result = original(retriever, request, **continuation)
        snapshots.append(result.snapshot)
        return result

    monkeypatch.setattr(Retriever, "retrieve", observe)
    cancellation = Event()

    def cancel_after_batch(coverage):
        assert 0 < coverage.segments < 9
        cancellation.set()

    answer = _service(tmp_path).ask(
        QuestionRequest(
            "",
            meeting_ids=(meeting,),
            purpose="summary",
            budget=Budget(per_meeting=9, total=9),
        ),
        cancellation,
        progress=cancel_after_batch,
    )

    (first,) = snapshots
    assert first.next_ordinal is not None
    assert answer.status == "cancelled"
    assert answer.claims == ()


def test_summary_continues_past_an_entire_batch_of_oversized_segments(tmp_path, monkeypatch):
    fitting = "🌱 A"
    oversized = tuple(f"Fragmento demasiado largo {i}." for i in range(12))
    library, repo = _open_catalog(tmp_path)
    with closing(library):
        meeting, revision, segments = _publish(repo, 45, texts=(*oversized, fitting, "B"))

    snapshots = []
    original = Retriever.retrieve

    def observe(retriever, request, **continuation):
        assert len(snapshots) < len(segments), "Ordinal continuation made no progress"
        result = original(retriever, request, **continuation)
        snapshots.append(result.snapshot)
        return result

    monkeypatch.setattr(Retriever, "retrieve", observe)
    answer = _service(tmp_path).ask(
        QuestionRequest(
            "",
            meeting_ids=(meeting,),
            purpose="summary",
            budget=Budget(per_meeting=9, total=9, evidence_chars=3),
        ),
        Event(),
    )

    assert not snapshots[0].blocks
    assert snapshots[0].next_ordinal is not None
    for previous, current in zip(snapshots, snapshots[1:]):
        assert current.query.after_ordinal == previous.next_ordinal
        assert current.query.revision_id == revision

    assert answer.status == "ok"
    assert answer.coverage.truncated
    assert answer.coverage.segments == 1
    (claim,) = answer.claims
    assert claim.text == fitting
    (citation,) = claim.citations
    assert citation.segment_id == segments[-2]


def test_summary_revalidates_combined_evidence_with_original_budget(tmp_path, monkeypatch):
    texts = tuple(f"Fragmento {i}." for i in range(9))
    budget = Budget(per_meeting=9, total=9, evidence_chars=500)
    library, repo = _open_catalog(tmp_path)
    with closing(library):
        meeting, revision, segments = _publish(repo, 46, texts=texts)

    revalidated = []
    original = Retriever.revalidate

    def observe(retriever, snapshot):
        revalidated.append(snapshot)
        return original(retriever, snapshot)

    monkeypatch.setattr(Retriever, "revalidate", observe)
    answer = _service(tmp_path).ask(
        QuestionRequest("", meeting_ids=(meeting,), purpose="summary", budget=budget),
        Event(),
    )

    assert answer.status == "ok"
    assert answer.coverage.segments == 9
    assert not answer.coverage.truncated
    assert tuple(claim.text for claim in answer.claims) == texts
    (snapshot,) = revalidated
    query = snapshot.query
    assert (query.per_meeting, query.total, query.evidence_chars) == (
        budget.per_meeting,
        budget.total,
        budget.evidence_chars,
    )
    assert tuple(block.segment_id for block in snapshot.blocks) == segments
    assert {block.revision_id for block in snapshot.blocks} == {revision}
