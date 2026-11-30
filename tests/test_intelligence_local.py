"""Local extraction must preserve literal evidence and abstain conservatively."""

from dataclasses import replace

import pytest
from grounded_fixtures import make_grounded_corpus

from here.intelligence.models import EvidenceBlock


@pytest.fixture
def passages():
    return {
        passage["key"]: EvidenceBlock(
            id=f"E{index}",
            meeting_id=passage["meeting_id"],
            revision_id=passage["revision_id"],
            segment_id=passage["id"],
            text=passage["text"],
        )
        for index, passage in enumerate(make_grounded_corpus()["passages"], start=1)
    }


@pytest.mark.parametrize("key", ("violet_negation", "violet_hypothesis"))
def test_local_extraction_abstains_on_denied_or_hypothetical_decision(passages, key):
    from here.intelligence.local import detect_candidates

    assert not detect_candidates((passages[key],), ("decision",))


@pytest.mark.parametrize(
    "text",
    (
        "We did not agree to replace the lathe.",
        "If we had a permit, we would agree to replace the lathe.",
        "Si llega el permiso, acordamos reemplazar el torno.",
        pytest.param(
            "Supongamos que llega el permiso; acordamos reemplazar el torno.",
            id="hypothetical-before-semicolon",
        ),
        pytest.param(
            "I wondered whether we agreed to ship.",
            id="uncertain-reported-decision",
        ),
        pytest.param(
            "He quoted 'We agreed to ship.'",
            id="quoted-reported-decision",
        ),
    ),
)
def test_local_decision_markers_do_not_override_negation_or_condition(passages, text):
    from here.intelligence.local import detect_candidates

    block = replace(passages["violet_negation"], text=text)
    assert not detect_candidates((block,), ("decision",))


def test_ownerless_task_keeps_the_literal_relative_due_date(passages):
    from here.intelligence.local import detect_candidates

    source = passages["violet_ownerless_task"]
    (item,) = detect_candidates((source,), ("task",))

    assert item.kind == "task"
    assert item.owner_text is None
    assert item.due_text == "el viernes"
    assert "el viernes" in item.text
    assert item.text in source.text
    (citation,) = item.citations
    assert citation.segment_id == source.segment_id
    assert citation.quote == item.text


def test_explicit_owner_and_due_are_copied_from_same_excerpt(passages):
    from here.intelligence.local import detect_candidates

    (item,) = detect_candidates((passages["amber_task"],), ("task",))

    assert item.owner_text == "Ada Sintética"
    assert item.due_text == "el viernes"
    assert item.owner_text in item.text
    assert item.due_text in item.text


@pytest.mark.parametrize(
    ("text", "kind"),
    (
        ("We agreed to ship the prototype.", "decision"),
        ("The release is blocked waiting on approval.", "blocker"),
        ("Acordamos entregar el prototipo.", "decision"),
        ("El trabajo está bloqueado.", "blocker"),
    ),
)
def test_bilingual_markers_produce_only_requested_candidate_kinds(passages, text, kind):
    from here.intelligence.local import detect_candidates

    source = replace(passages["violet_negation"], text=text)
    (item,) = detect_candidates((source,), (kind,))
    assert item.kind == kind
    assert item.text in text
    other = tuple(name for name in ("decision", "task", "blocker") if name != kind)
    assert not detect_candidates((source,), other)


def test_duplicate_local_candidates_keep_each_distinct_source_once(passages):
    from here.intelligence.local import detect_candidates

    first = passages["amber_decision"]
    same_text_elsewhere = passages["blue_agreement"]
    (item,) = detect_candidates((first, replace(first, id="E99"), same_text_elsewhere), ("decision",))

    assert item.text in first.text
    assert len(item.citations) == 2
    assert {citation.segment_id for citation in item.citations} == {
        first.segment_id,
        same_text_elsewhere.segment_id,
    }


@pytest.mark.parametrize(
    "text",
    (
        "Ada must review tomorrow's agenda.",
        "Ada must review the meeting scheduled on Monday.",
        "Ada debe revisar la reunión programada el viernes.",
    ),
)
def test_relative_date_describing_task_object_is_not_a_due_date(passages, text):
    from here.intelligence.local import detect_candidates

    source = replace(passages["amber_task"], text=text)
    (item,) = detect_candidates((source,), ("task",))

    assert item.owner_text == "Ada"
    assert item.due_text is None


@pytest.mark.parametrize(
    ("excerpt", "expected_due"),
    (
        pytest.param("Ana debe revisar el acta que venció el viernes.", None, id="es-object"),
        pytest.param("Ana debe revisar el acta el viernes.", "el viernes", id="es-task"),
        pytest.param("Ana must review the minutes that expired on Friday.", None, id="en-object"),
        pytest.param("Ana must review the minutes on Friday.", "on Friday", id="en-task"),
    ),
)
def test_local_task_due_date_belongs_to_the_action(passages, excerpt, expected_due):
    from here.intelligence.local import detect_candidates

    source = replace(passages["amber_task"], text=f"Sí. {excerpt}")
    (item,) = detect_candidates((source,), ("task",))

    assert item.kind == "task"
    assert item.text == excerpt
    assert item.owner_text == "Ana"
    (citation,) = item.citations
    assert citation.meeting_id == source.meeting_id
    assert citation.revision_id == source.revision_id
    assert citation.segment_id == source.segment_id
    assert citation.quote == excerpt
    assert (citation.start_char, citation.end_char) == (4, len(source.text))
    assert item.due_text == expected_due
