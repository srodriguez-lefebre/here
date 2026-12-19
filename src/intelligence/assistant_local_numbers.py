"""Small, finite spoken Spanish grammars. No evaluation of Python expressions."""

import re
from datetime import date, timedelta
from decimal import Decimal, DecimalException

from here.intelligence.assistant_types import Card

_NUMBER = r"\d{1,12}(?:[.,]\d{1,8})?"
_UNITS = {
    "km kilometro kilometros": ("m", "1000"),
    "m metro metros": ("m", "1"),
    "cm centimetro centimetros": ("m", "0.01"),
    "mi milla millas": ("m", "1609.344"),
    "kg kilo kilos kilogramo kilogramos": ("g", "1000"),
    "g gramo gramos": ("g", "1"),
    "lb libra libras": ("g", "453.59237"),
    "l litro litros": ("ml", "1000"),
    "ml mililitro mililitros": ("ml", "1"),
    "h hora horas": ("s", "3600"),
    "min minuto minutos": ("s", "60"),
    "s segundo segundos": ("s", "1"),
}
_FACTORS = {
    name: (dimension, Decimal(scale))
    for names, (dimension, scale) in _UNITS.items()
    for name in names.split()
}
_DAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")


def _display(value: Decimal) -> str:
    return format(value, ".8f").rstrip("0").rstrip(".").replace(".", ",")


def _arithmetic(expr: str) -> Decimal | None:
    expr = re.sub(r"\s+", "", expr).replace("divididopor", "/")
    if match := re.fullmatch(rf"({_NUMBER})(?:%|porciento)de({_NUMBER})", expr):
        return Decimal(match[1]) * Decimal(match[2]) / 100
    for word, symbol in (
        ("mas", "+"),
        ("menos", "-"),
        ("por", "*"),
        ("x", "*"),
        ("divididoentre", "/"),
        ("dividido", "/"),
        ("sobre", "/"),
    ):
        expr = expr.replace(word, symbol)
    if not re.fullmatch(rf"-?{_NUMBER}(?:[+*/-]{_NUMBER}){{1,12}}", expr):
        return None
    # Accumulate terms with multiplication and division taking precedence.
    total = term = Decimal(0)
    for op, number in re.findall(rf"([+*/-]?)({_NUMBER})", expr):
        n = Decimal(number)
        if op == "*":
            term *= n
        elif op == "/":
            term /= n
        else:
            total += term
            term = -n if op == "-" else n
    return total + term


def numerical(text: str) -> Card | None:
    words = (
        "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece "
        "catorce quince dieciseis diecisiete dieciocho diecinueve veinte"
    ).split()
    text = " ".join(str(words.index(w)) if w in words else w for w in text.split())
    today = date.today()
    when = re.search(r"\b(?:dentro de|en|de aca a)\s+(\d{1,3}) (dias?|semanas?)\b", text)
    if when:
        target = today + timedelta(days=int(when[1]) * (7 if when[2].startswith("s") else 1))
        return Card("dates", "Fecha", f"{_DAYS[target.weekday()]} {target:%d/%m/%Y}")
    if re.fullmatch(r"(?:que (?:fecha|dia) (?:es|sera) )?(hoy|manana|pasado manana)", text):
        target = today + timedelta(days=2 if "pasado" in text else int("manana" in text))
        return Card("dates", "Fecha", f"{_DAYS[target.weekday()]} {target:%d/%m/%Y}")
    if match := re.fullmatch(
        r"(?:que dia (?:es|cae) (?:el )?)?(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text
    ):
        try:
            target = date(int(match[3]), int(match[2]), int(match[1]))
        except ValueError:
            return None
        return Card("dates", "Fecha", f"{_DAYS[target.weekday()]} {target:%d/%m/%Y}")
    expr = re.sub(
        r"^(?:cuantos? (?:es|son|da|seria)|calcula(?:me)?|converti(?:me)?|cuanto equivale)"
        r"\s+",
        "",
        text,
    ).replace(",", ".")
    if match := re.fullmatch(rf"({_NUMBER})\s*(\w+) (?:a|en) (\w+)", expr):
        src, dst = _FACTORS.get(match[2]), _FACTORS.get(match[3])
        if src and dst and src[0] == dst[0]:
            n = Decimal(match[1]) * src[1] / dst[1]
            return Card("conversion", "Conversión", f"{expr} ≈ {_display(n)} {match[3]}")
    if re.search(r"\d\s+\d", expr):
        return None
    try:
        result = _arithmetic(expr)
    except DecimalException:
        return None
    if result is not None:
        return Card("calculation", "Cálculo", f"{expr} ≈ {_display(result)}")
    return None
