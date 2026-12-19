from datetime import date, timedelta

from here.intelligence.assistant_local import Engine, is_urgent
from here.intelligence.assistant_types import Preferences

P = Preferences(enabled=True, city="Rosario", web=True)


def test_safe_numbers():
    engine = Engine()
    assert "14" in engine.process("¿Cuánto es 2 + 3 * 4?", P)[0].body
    assert "25" in engine.process("10 por ciento de 250", P)[0].body
    assert "2500" in engine.process("2,5 kilómetros a metros", P)[0].body
    for expr in ("1 / 0", "3**9", "__import__('sys')", "1 + 3 ** 5", "30/02/2027"):
        assert not engine.process(expr, P)


def test_date_and_address():
    assert (
        str((date.today() + timedelta(days=3)).strftime("%d/%m/%Y"))
        in Engine().process("en 3 días", P)[0].body
    )
    assert is_urgent("Che, Jir, ¿qué hora es?", P)
    assert is_urgent("Here, averiguame esto", P)
    assert is_urgent("Cuánto cuesta", P)
    assert not is_urgent("Halo, ayudame", P)
    assert not is_urgent("Here, ayudame", Preferences(wake="Luna"))
    assert is_urgent("Che Luna", Preferences(wake="Luna"))


def test_project_context():
    engine = Engine()
    quote = "El monitor cuesta 150 USD por unidad."
    engine.set_context([dict(meeting_id="m", title="Ventas", text=quote, started_at="2026")])
    for other in (
        "El mouse cuesta 100 USD por unidad",
        "El monitor cuesta 100 EUR por unidad",
        "El monitor cuesta 100 USD por mes",
        "El monitor cuesta 150 USD por unidad",
    ):
        assert not engine.process(other, P)
    card = engine.process("El monitor cuesta 180 USD por unidad", P)[0]
    assert card.quote == quote
    assert card.meeting_id == "m"


def test_minimized_web():
    engine = Engine()
    assert engine.process("Qué lindo día, voy a salir", P)[0].query == "clima Rosario"
    assert engine.process("¿Qué es un átomo?", P)[0].query == "átomo"
    assert not any(c.query for c in engine.process("Here, buscá foo@example.com", P))
    assert (
        engine.process("Here, buscá energía solar. Cuenta secreta", P)[0].query == "energía solar"
    )


def test_grouping():
    engine = Engine()
    for i in range(5):
        card = engine.process(f"Hay que llamar al cliente {i}.", P)[0]
    assert card.category == "tasks"
    assert card.body.count("cliente") == 5
    assert engine.process("Decidimos cambiar el horario.", P)[0].category == "decisions"


def test_live_evidence_reset_and_questions():
    engine = Engine()
    quote = "Decidimos comprar aluminio."
    engine.set_context([dict(meeting_id="m", title="Metales", text=quote, started_at="2026")])
    first = "El monitor cuesta USD 100."
    changed = "El monitor vale 120 dólares."
    assert engine.process(first, P) == []
    assert engine.process(changed, P)[0].quote == first
    engine.reset()
    assert engine.process(changed, P) == []
    card = engine.process("¿Qué decidimos sobre aluminio?", P)[0]
    assert card.quote == quote
    assert not card.query


def test_follow_up_and_word_numbers():
    engine = Engine()
    engine.process("Hablemos de los planetas.", P)
    assert engine.process("Here, averiguame esto", P)[0].query == "los planetas"
    assert "4" in engine.process("Che Jir, doce dividido por tres", P)[0].body
    engine.reset()
    assert not engine.process("Here, averiguame esto", P)[0].query
