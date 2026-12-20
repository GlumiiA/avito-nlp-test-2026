"""Числовые выражения покупателя в координатах исходных сообщений."""

import re
from typing import NamedTuple

from .data import NONE


class Candidate(NamedTuple):
    text: str
    message_idx: int
    start: int
    end: int


# Исходный regex ноутбуков 01 и 02. Порядок альтернатив важен.
SPACE = r"[^\S\r\n]*"
NUMBER = r"\d+(?:(?:[.,]\d+)|(?:[^\S\r\n]+\d{3}(?!\d)))*"
SCALE = r"(?:тысяч(?:и|у|а)?|тыс|млн|миллион(?:а|ов)?|лям(?:а|ов)?|[кkт])"
CURRENCY = r"(?:₽|руб(?:лей|ля|ль)?|р)"
BASE_PATTERN = re.compile(
    rf"{NUMBER}(?:{SPACE}{SCALE}(?![а-яa-z])|{SPACE}т\.?{SPACE}р(?![а-яa-z]))?"
    rf"(?:{SPACE}{CURRENCY}(?![а-яa-z]))?", re.I
)
TECHNICAL = {
    "marker": re.compile(r"<[A-Z_0-9]+-#\d+>"),
    "escape": re.compile(r"\\u[0-9a-fA-F]{4}"),
}
ABBR_TAIL = re.compile(rf"{SPACE}\.{SPACE}р(?![а-яёa-z])", re.I)


def original_candidates(messages):
    """Исходный генератор строк без фильтрации, для контроля эквивалентности."""
    return [
        hit.group()
        for m in messages if not m["side"]
        for hit in BASE_PATTERN.finditer(m["text"])
    ]


def _matches(text, spans, split):
    if not split:
        yield from BASE_PATTERN.finditer(text)
        return
    # Границы поиска не дают числу захватить часть соседнего escape.
    # pos/endpos сохраняют абсолютные координаты в строке.
    pos = 0
    for left, right in sorted(spans):
        yield from BASE_PATTERN.finditer(text, pos, left)
        pos = max(pos, right)
    yield from BASE_PATTERN.finditer(text, pos)


def generate(messages, *, exclude=(), abbreviation="original", split=False):
    """Вернуть все вхождения по порядку. Интервалы [start, end) внутри реплики.

    exclude задаёт имена шаблонов TECHNICAL. Для т.р. режимы short и full
    продлевают исходное совпадение до р и до последующей точки соответственно.
    split ограничивает поиск участками вне исключённых интервалов.
    """
    if abbreviation not in ("original", "short", "full"):
        raise ValueError(abbreviation)
    filters = [TECHNICAL[name] for name in exclude]
    result = []
    for idx, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        spans = [m.span() for pattern in filters for m in pattern.finditer(text)]
        for hit in _matches(text, spans, split):
            start, end = hit.span()
            # Меняем только правую границу. Продолжение не содержит цифр.
            if abbreviation != "original" and text[end - 1] in "тТ":
                tail = ABBR_TAIL.match(text, end)
                if tail:
                    end = tail.end()
                    if abbreviation == "full" and text.startswith(".", end):
                        end += 1
            if split or not any(left <= start and end <= right for left, right in spans):
                result.append(Candidate(text[start:end], idx, start, end))
    return result


def refined_candidates(messages):
    """Версия G6, выбранная в ноутбуке 02."""
    return generate(messages, exclude=("marker", "escape"), split=True, abbreviation="full")


def predict_last(candidates):
    return candidates[-1].text if candidates else NONE
