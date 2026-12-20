"""QA по исходным координатам реплик. Окна и допустимые границы не зависят от target."""

from dataclasses import dataclass

import numpy as np

from .data import NONE

MODEL = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
MAX_LENGTH, OVERLAP, MAX_ANSWER = 384, 96, 24


@dataclass
class Window:
    ids: list[int]
    left: np.ndarray
    right: np.ndarray
    turn: np.ndarray


def dialogue(vertical, messages):
    text = f"Категория: {vertical}\n"
    ranges = []
    for msg in messages:
        text += "Продавец: " if msg["side"] else "Покупатель: "
        start = len(text)
        text += msg["text"]
        if not msg["side"]:
            ranges.append((start, len(text)))
        text += "\n"
    return text, ranges


def boundaries(text, ranges, ids, offsets):
    """-1 исключает служебные позиции, продавца и разрезы внутри ряда цифр."""
    left, right, turn = np.full((3, len(ids)), -1, dtype=np.int32)
    pos = 0
    for i, (a, b) in enumerate(offsets):
        while pos < len(ranges) and ranges[pos][1] <= a:
            pos += 1
        if pos == len(ranges) or not ranges[pos][0] <= a < b <= ranges[pos][1]:
            continue
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a == b:
            continue
        turn[i] = pos
        if not (a and text[a - 1].isdecimal() and text[a].isdecimal()):
            left[i] = a
        if not (b < len(text) and text[b - 1].isdecimal() and text[b].isdecimal()):
            right[i] = b
    return Window(ids, left, right, turn)


def encode(tokenizer, vertical, messages):
    text, ranges = dialogue(vertical, messages)
    batch = tokenizer(
        text, max_length=MAX_LENGTH, truncation=True, stride=OVERLAP,
        return_offsets_mapping=True, return_overflowing_tokens=True,
    )
    windows = []
    for ids, offsets in zip(batch["input_ids"], batch["offset_mapping"], strict=True):
        assert ids[0] == tokenizer.cls_token_id and len(ids) <= MAX_LENGTH
        windows.append(boundaries(text, ranges, ids, offsets))
    return text, windows


def matches(text, window, target):
    """Все допустимые пары для одной строки, включая повторы в разных репликах."""
    if target == NONE:
        return []
    pairs = []
    for i in np.flatnonzero(window.left >= 0):
        a = int(window.left[i])
        if text.startswith(target, a):
            ends = window.right[i:i + MAX_ANSWER]
            for d in np.flatnonzero(ends == a + len(target)):
                if window.turn[i] == window.turn[i + d]:
                    pairs.append((int(i), int(i + d)))
    return pairs


def training_rows(keys, examples, gold):
    for key in keys:
        text, windows = examples[key]
        target = gold[key][1]
        labels = [matches(text, w, target) for w in windows]
        # Не приписываем NONE положительному чату без представимой границы.
        if target != NONE and not any(labels):
            continue
        for window, pairs in zip(windows, labels, strict=True):
            yield window, pairs or [(0, 0)]


def decode(text, windows, logits):
    """Сравниваем спан с CLS того же окна. Логиты имеют форму [tokens, 2]."""
    best, margin = NONE, -np.inf
    for w, scores in zip(windows, logits, strict=True):
        assert scores.shape == (len(w.ids), 2) and np.isfinite(scores).all()
        i = np.flatnonzero(w.left >= 0)[:, None]
        if not len(i):
            continue
        j = i + np.arange(MAX_ANSWER)
        valid = j < len(w.ids)
        j = j.clip(max=len(w.ids) - 1)
        valid &= (w.turn[i] == w.turn[j]) & (w.right[j] > w.left[i])
        values = np.where(valid, scores[i, 0] + scores[j, 1], -np.inf)
        row, col = np.unravel_index(values.argmax(), values.shape)
        delta = float(values[row, col] - scores[0].sum())
        if delta > margin:
            price = text[w.left[i[row, 0]]:w.right[j[row, col]]]
            if price and price != NONE:
                best, margin = price, delta
    return best, margin
