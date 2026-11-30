"""Check citations against the sent snapshot and original Unicode coordinates."""

from dataclasses import replace
from uuid import UUID

import pytest
from fixtures.intelligence_provider_payloads import (
    CROSS_MEETING_RESPONSE,
    EXPECTED_SOURCE_CITATIONS,
    REJECTED_RESPONSES,
    SOURCE_TEXT,
    UNICODE_QUOTE_CASES,
)
from pydantic import ValidationError

from here.intelligence import models
from here.memory import models as memory


def evidence(source_text=SOURCE_TEXT):
    sources = tuple(
        memory.EvidenceBlock(
            meeting_id=str(UUID(int=100 + i)),
            revision_id=str(UUID(int=200 + i)),
            segment_id=str(UUID(int=300 + i)),
            text=text,
            ordinal=0,
            content_hash="a" * 64,
            start_ms=0,
            end_ms=900,
            timing_source="measured",
            partial=False,
            rank=-1.0,
        )
        for i, text in enumerate(source_text.values())
    )
    blocks = tuple(
        models.EvidenceBlock(
            id=name,
            meeting_id=source.meeting_id,
            revision_id=source.revision_id,
            segment_id=source.segment_id,
            text=source.text,
            ordinal=source.ordinal,
            content_hash=source.content_hash,
            start_ms=source.start_ms,
            end_ms=source.end_ms,
            timing_source=source.timing_source,
            partial=source.partial,
            rank=source.rank,
        )
        for name, source in zip(source_text, sources, strict=True)
    )
    snapshot = memory.EvidenceSnapshot(
        memory.EvidenceQuery(meeting_ids=tuple(source.meeting_id for source in sources)),
        blocks=sources,
    )
    return blocks, snapshot


def _verify(payload, blocks, snapshot):
    from here.intelligence.providers import ProviderResult
    from here.intelligence.verifier import verify

    return verify(ProviderResult.model_validate(payload), blocks, snapshot)


def test_accepts_two_meetings_and_preserves_kind_and_exact_source_coordinates():
    from here.intelligence.verifier import Verified

    blocks, snapshot = evidence()
    result = _verify(CROSS_MEETING_RESPONSE, blocks, snapshot)
    assert isinstance(result, Verified)
    claim, = result.claims
    assert claim.kind == "synthesis"
    assert claim.citations == tuple(
        memory.Citation(
            meeting_id=block.meeting_id,
            revision_id=block.revision_id,
            segment_id=block.segment_id,
            **EXPECTED_SOURCE_CITATIONS[block.id],
        )
        for block in blocks
    )


@pytest.mark.parametrize("invalid", REJECTED_RESPONSES)
def test_invalid_result_is_rejected(invalid):
    from here.intelligence.verifier import Rejected

    blocks, snapshot = evidence()
    try:
        result = _verify(REJECTED_RESPONSES[invalid], blocks, snapshot)
    except ValidationError:
        assert invalid in {"empty_quote", "model_supplied_timestamp", "oversized_claim_text"}
    else:
        assert isinstance(result, Rejected)
        assert result.reasons


@pytest.mark.parametrize("name", ["full_case_expansion", "repeated_literal_quote"])
def test_normalized_match_maps_to_literal_original_span(name):
    from here.intelligence.verifier import Verified

    case = UNICODE_QUOTE_CASES[name]
    blocks, snapshot = evidence(case["source_text"])
    result = _verify(case["response"], blocks, snapshot)
    assert isinstance(result, Verified)
    citation, = result.claims[0].citations
    assert (citation.start_char, citation.end_char, citation.quote) in case["original_spans"]
    assert blocks[0].text[citation.start_char:citation.end_char] == citation.quote


def test_quote_cannot_end_inside_a_folded_codepoint():
    from here.intelligence.verifier import Rejected

    case = UNICODE_QUOTE_CASES["partial_case_expansion"]
    blocks, snapshot = evidence(case["source_text"])
    assert isinstance(_verify(case["response"], blocks, snapshot), Rejected)


@pytest.mark.parametrize(
    "field,value",
    [("revision_id", str(UUID(int=999))), ("content_hash", "b" * 64),
     ("text", "Source changed."), ("start_ms", None)],
)
def test_verifier_rejects_snapshot_mismatch_even_for_known_evidence_id(field, value):
    from here.intelligence.verifier import Rejected

    blocks, snapshot = evidence()
    changed = replace(snapshot, blocks=(replace(snapshot.blocks[0], **{field: value}), *snapshot.blocks[1:]))
    assert isinstance(_verify(CROSS_MEETING_RESPONSE, blocks, changed), Rejected)


def test_quote_count_must_bind_exactly_one_quote_per_claim_evidence():
    from here.intelligence.verifier import Rejected

    blocks, snapshot = evidence()
    original = CROSS_MEETING_RESPONSE["claims"][0]
    payload = {
        "claims": [{**original, "quotes": original["quotes"][:1]}],
        "extractions": [],
    }
    try:
        result = _verify(payload, blocks, snapshot)
    except ValidationError:
        return
    assert isinstance(result, Rejected)

def test_extraction_ids_must_be_from_the_sent_set():
    from here.intelligence.verifier import Rejected

    blocks, snapshot = evidence()
    payload = {"claims": [], "extractions": [{
        "kind": "task",
        "text": "Complete assembly.",
        "evidence_ids": ["E99"],
        "owner_text": None,
        "due_text": "el viernes",
    }]}
    assert isinstance(_verify(payload, blocks, snapshot), Rejected)


@pytest.mark.parametrize(
    "source_text,expected_owner,expected_due",
    [
        pytest.param(
            {"E1": "Please publish the minutes by November 30. Sam hosted the demo."},
            None,
            "November 30",
            id="owner-from-unrelated-sentence",
        ),
        pytest.param(
            {
                "E1": "Sam will publish the minutes.",
                "E2": "The office closes on November 30.",
            },
            "Sam",
            None,
            id="due-from-unrelated-block",
        ),
        pytest.param(
            {"E1": "Sam will publish the minutes by November 30."},
            "Sam",
            "November 30",
            id="owner-and-due-in-action-clause",
        ),
    ],
)
def test_extraction_metadata_requires_literal_support_for_the_action(
    source_text, expected_owner, expected_due
):
    from here.intelligence.verifier import Verified

    blocks, snapshot = evidence(source_text)
    payload = {
        "claims": [],
        "extractions": [
            {
                "kind": "task",
                "text": "publish the minutes",
                "owner_text": "Sam",
                "due_text": "November 30",
                "evidence_ids": list(source_text),
            },
        ],
    }

    result = _verify(payload, blocks, snapshot)

    assert isinstance(result, Verified)
    (extraction,) = result.extractions
    assert extraction.kind == "task"
    assert extraction.text == "publish the minutes"
    assert extraction.citations == tuple(
        memory.Citation(block.meeting_id, block.revision_id, block.segment_id)
        for block in blocks
    )
    assert extraction.owner_text == expected_owner
    assert extraction.due_text == expected_due
