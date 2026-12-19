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


_LOW = dict(
    enumerate(
        (
            "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece "
            "catorce quince dieciseis diecisiete dieciocho diecinueve veinte veintiuno "
            "veintidos veintitres veinticuatro veinticinco veintiseis veintisiete "
            "veintiocho veintinueve"
        ).split()
    )
)
_VALUES = {word: value for value, word in _LOW.items()}
_VALUES.update(un=1, una=1, veintiun=21, veintiuna=21, cien=100, ciento=100)
_TENS = "treinta cuarenta cincuenta sesenta setenta ochenta noventa".split()
_VALUES.update({word: i * 10 for i, word in enumerate(_TENS, 3)})
_HUNDREDS = (
    "doscientos trescientos cuatrocientos quinientos seiscientos setecientos "
    "ochocientos novecientos"
).split()
for _i, _word in enumerate(_HUNDREDS, 2):
    _VALUES[_word] = _VALUES[_word[:-2] + "as"] = _i * 100

_ONES_PATTERN = "|".join(word for word, value in _VALUES.items() if 0 < value < 10)
_UNDER_100 = (
    rf"(?:{'|'.join(_TENS)})(?: y (?:{_ONES_PATTERN}))?"
    rf"|{'|'.join(word for word, value in _VALUES.items() if 0 < value < 30)}"
)
_UNDER_1000 = (
    rf"(?:{'|'.join(word for word, value in _VALUES.items() if value >= 200)})"
    rf"(?: (?:{_UNDER_100}))?|ciento (?:{_UNDER_100})|cien|(?:{_UNDER_100})"
)
_SPOKEN = re.compile(
    rf"\b(?:(?:(?:{_UNDER_1000}) )?mil(?: (?:{_UNDER_1000}))?|{_UNDER_1000}|cero)\b"
)


def spoken_numbers(text: str) -> str:
    """Convert normalized Spanish cardinals up to 999999, preserving articles."""

    def convert(match: re.Match[str]) -> str:
        if match[0] in ("un", "una"):
            return match[0]
        thousands = units = 0
        for word in match[0].split():
            if word == "mil":
                thousands = (units or 1) * 1000
                units = 0
            elif word != "y":
                units += _VALUES[word]
        return str(thousands + units)

    return _SPOKEN.sub(convert, text)


def numerical(text: str) -> Card | None:
    text = spoken_numbers(" ".join(text.split()))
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
    # Only discard a conversational lead-in when an explicit calculation cue
    # follows. Validate the entire remainder, including the last operand.
    cue = re.search(
        r"\b(?:cuantos? (?:es|son|da|seria)|calcula(?:me)?|converti(?:me)?|cuanto equivale)"
        r"\s+",
        text,
    )
    expr = text[cue.end() :] if cue else text
    if cue:
        expr = re.sub(r",? por favor$", "", expr)
        expr = expr.removeprefix("el ")
    expr = expr.replace(",", ".")
    if match := re.fullmatch(rf"({_NUMBER})\s*(\w+) (?:a|en) (\w+)", expr):
        src, dst = _FACTORS.get(match[2]), _FACTORS.get(match[3])
        if src and dst and src[0] == dst[0]:
            n = Decimal(match[1]) * src[1] / dst[1]
            return Card("conversion", "Conversión", f"{expr} ≈ {_display(n)} {match[3]}")
    if re.search(r"\d\s+\d", expr) or re.fullmatch(r"\d{1,4}[/-]\d{1,2}[/-]\d{2,4}", expr):
        return None
    try:
        result = _arithmetic(expr)
    except DecimalException:
        return None
    if result is not None:
        return Card("calculation", "Cálculo", f"{expr} ≈ {_display(result)}")
    return None
