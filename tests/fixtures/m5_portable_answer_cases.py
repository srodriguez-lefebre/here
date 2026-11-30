"""Positive portable-answer recipe using passage keys from the M4 grounded corpus.

Compose the same recorded answer in both selections. The harness binds the
passages to admitted segments and supplies actual catalog IDs, hashes, offsets,
and storage state. The recipe contains only content and expected outcomes.
"""

PORTABLE_ANSWER = {
    "question": "¿Cuándo se acordó entregar Faro y qué compra quedó sin aprobar?",
    "sent_passages": ("amber_decision", "blue_blocker", "blue_budget", "violet_negation"),
    "citations": (
        {
            "passage_key": "amber_decision",
            "quote": "entregar el prototipo Faro el viernes",
            "start_ms": 0,
        },
        {
            "passage_key": "violet_negation",
            "quote": "No se aprobó comprar otro torno",
            "start_ms": None,
        },
    ),
}

# Each selection names one representative passage per selected meeting. Azul
# supplies admitted context in both runs but appears in neither citation.
ALL_SOURCES_SELECTED = {
    "selected_meeting_passages": ("amber_decision", "blue_blocker", "violet_negation"),
    "include_answer": True,
    "include_original_question": True,
    "imported_cache_eligible": False,
}

UNCITED_SOURCE_DESELECTED = {
    "selected_meeting_passages": ("amber_decision", "violet_negation"),
    "include_answer": False,
    "include_original_question": False,
    "omission_discloses_answer_id_only": True,
}
