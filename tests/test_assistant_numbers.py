"""Unit checks on normalized Spanish from the assistant."""

import pytest
from here.intelligence.assistant_local_numbers import numerical, spoken_numbers


@pytest.mark.parametrize(
    "phrase,expected",
    [
        ("no se cuanto es tres por cinco", "15"),
        ("che, cuanto da cuarenta y tres mas dos, por favor", "45"),
        ("cuanto es el quince por ciento de dos mil", "300"),
        ("dos mil trescientos cinco menos setenta", "2235"),
        ("veintidos dividido por once", "2"),
    ],
)
def test_embedded_arithmetic(phrase: str, expected: str) -> None:
    card = numerical(phrase)
    assert card and card.category == "calculation"
    assert card.body.endswith("≈ " + expected)


@pytest.mark.parametrize(
    "phrase",
    [
        "no se cuanto es dos por tres mas",
        "dos por tres pesos",
        "no se cuanto es dos por tres mas impuestos",
        "cuanto es dos por tres ** cuatro",
        "costo 20/10/2026",
        "cuanto es tres dos por siete",
        "son las tres y cinco",
        "dos veces tres",
    ],
)
def test_never_extract_partial_result(phrase: str) -> None:
    assert numerical(phrase) is None


def test_price_normalization() -> None:
    assert spoken_numbers("un libro cuesta mil quinientos pesos.") == "un libro cuesta 1500 pesos."
    assert spoken_numbers("dos mil cuarenta y un dolares") == "2041 dolares"
    assert spoken_numbers("milagros y unos amigos") == "milagros y unos amigos"
    assert spoken_numbers("veinte por ciento") == "20 por ciento"
