"""A saved local review indexes evidence without storing another transcript."""

import json

import pytest
from here.intelligence.memory_changes import Change

REVISION = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
OPEN = "Hay que confirmar la reserva."
CLOSED = "La reserva ya quedó confirmada."
CHAT = "Estuvo lindo el fin de semana."
OWNER = Change("owner", "el diseño Boreal", "Zulema", "Zulema coordina el diseño Boreal.")
TEXT = " ".join((OPEN, CHAT, OWNER.quote, CLOSED))


@pytest.fixture
def api():
    from here.intelligence import memory_review

    return memory_review


def test_json_round_trip_recovers_exact_quote_without_storing_words(api):
    index = api.review(TEXT, REVISION, (OWNER,))
    assert isinstance(index, dict)
    encoded = json.dumps(index, ensure_ascii=False)
    assert REVISION in encoded
    for word in ("confirmar", "reserva", "semana", "zulema", "coordina", "diseño", "boreal"):
        assert word not in encoded.casefold()
    recalled = api.recall(TEXT, REVISION, json.loads(encoded))
    assert (OWNER.quote, (OWNER,)) in recalled
    assert [line for line, _ in recalled] == [OPEN, OWNER.quote, CLOSED]


def test_full_saved_text_includes_late_completion_in_source_order(api):
    text = OPEN + "\n" + ("🌱 " + CHAT + "\r\n") * 2000 + CLOSED
    assert text.index(CLOSED) > 50_000
    index = api.review(text, REVISION)
    recalled = api.recall(text, REVISION, index)
    assert [line for line, _ in recalled] == [OPEN, CLOSED]
    assert all(isinstance(hints, tuple) for _, hints in recalled)


def test_hints_from_interim_speech_are_dropped_when_absent_from_final_text(api):
    final = TEXT.replace("Zulema", "Silvia")
    index = api.review(final, REVISION, (OWNER,))
    recalled = api.recall(final, REVISION, index)
    assert "Zulema" not in str(recalled)
    assert CLOSED in [line for line, _ in recalled]
    assert all(OWNER not in hints for _, hints in recalled)


@pytest.mark.parametrize("change", ["text", "revision", "empty", "malformed"])
def test_mismatched_review_rebuilds_local_evidence_without_old_hints(api, change):
    index = api.review(TEXT, REVISION, (OWNER,))
    text, revision = TEXT, REVISION
    if change == "text":
        # The hint still matches verbatim, but the digest of the full text changed.
        text = TEXT.replace("semana", "verano")
        assert len(text) == len(TEXT)
    elif change == "revision":
        revision = OTHER
    elif change == "empty":
        index = {}
    else:
        index = {key: None for key in index}
    recalled = api.recall(text, revision, index)
    lines = [line for line, _ in recalled]
    assert OPEN in lines and CLOSED in lines
    assert lines.index(OPEN) < lines.index(CLOSED)
    assert all(OWNER not in hints for _, hints in recalled)
