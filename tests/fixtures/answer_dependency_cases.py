"""Synthetic passage selections for future M4 answer persistence tests.

Resolve passage keys and redaction canaries through make_grounded_corpus() in
tests/grounded_fixtures.py. Build the sent snapshot and mock output through the
accepted A handoff. Map citations to the selected passages using their actual
sent IDs. Ingest and retry through memory and read revision IDs and hashes from
the catalog. The fixture keys describe source roles independently of ranking
and storage format.
"""

# Azul supplies a match and its neighbor to the prompt. Only Ámbar is cited.
# Violeta is requested but absent from the sent snapshot.
UNCITED_CONTEXT = {
    "question": "¿Cuándo acordamos entregar Faro?",
    "scope_passages": ("amber_decision", "blue_blocker", "violet_negation"),
    "sent_passages": ("amber_decision", "blue_blocker", "blue_budget"),
    "cited_passages": ("amber_decision",),
}

# The snapshot includes two cited meetings. The additional Azul passage shares
# a revision with a citation, exercising deduplication of source dependencies.
MULTI_MEETING = {
    "question": "¿Quién debe revisar Faro y qué bloquea el trabajo?",
    "scope_passages": ("amber_task", "blue_blocker"),
    "sent_passages": ("amber_task", "blue_blocker", "blue_budget"),
    "cited_passages": ("amber_task", "blue_blocker"),
}

# Retry only Azul, preserving the text of its cited passage in MULTI_MEETING.
# Use the existing deleted_source_phrase canary for its original blue_budget
# passage and prompt_only, credential and provider_error for mock redaction.
# The original blue_budget remains available for historical-source assertions
# until Azul is deleted.
BLUE_RETRY_REPLACEMENT = {
    "passage_key": "blue_budget",
    "text": "El presupuesto acordado para Faro es de catorce fichas.",
}
