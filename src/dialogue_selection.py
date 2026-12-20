"""Совместный выбор точной строки G6 или NONE. Один loss на диалог."""

from dataclasses import dataclass
from math import ceil
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .data import NONE

MARKERS = ("[BUYER]", "[SELLER]", "[CAND]", "[/CAND]")


@dataclass(frozen=True)
class Dialogue:
    options: tuple[str, ...]  # NONE, затем уникальные строки в порядке появления
    windows: list[list[int]]
    # Для каждого вхождения: индекс окна, позиция маркера, индекс ответа.
    mentions: list[tuple[int, int, int]]
    length: int


def encode_dialogue(messages, hits, tokenizer, max_length):
    """Вход без target. Каждое вхождение оценивается ровно в одном окне."""
    if not hits:
        return Dialogue((NONE,), [], [], 0)
    buyer, seller, start, end = tokenizer.convert_tokens_to_ids(list(MARKERS))
    options = tuple(dict.fromkeys([NONE, *(hit.text for hit in hits)]))
    classes = {s: i for i, s in enumerate(options)}
    ids, spans, roles = [], [], []
    cursor = 0

    def append(text):
        if text:
            ids.extend(tokenizer.encode(text, add_special_tokens=False))

    # Позиции фиксируем при вставке. Строка "[CAND]" в самом тексте
    # не создаст ложного кандидата. Координаты G6 остаются исходными.
    for i, message in enumerate(messages):
        text = message["text"]
        role = seller if message["side"] else buyer
        roles.append((len(ids), role))
        ids.append(role)
        last = 0
        while cursor < len(hits) and hits[cursor].message_idx == i:
            hit = hits[cursor]
            assert not message["side"] and last <= hit.start < hit.end
            assert text[hit.start : hit.end] == hit.text
            append(text[last : hit.start])
            left = len(ids)
            ids.append(start)
            append(hit.text)
            ids.append(end)
            spans.append((left, len(ids), classes[hit.text]))
            last = hit.end
            cursor += 1
        append(text[last:])
    assert cursor == len(hits)

    windows, mentions = [], []
    # Длинный диалог делим по группам соседних кандидатов. По возможности
    # оставляем по четверти окна слева и справа для контекста переговоров.
    budget = max_length - 3  # CLS, SEP и роль при разрезе реплики
    if budget < 4:
        raise ValueError("Слишком короткое окно")
    first = 0
    while first < len(spans):
        left, right, _ = spans[first]
        if right - left > budget:
            raise ValueError("Сам кандидат длиннее окна")
        stop = first + 1
        while stop < len(spans) and (
            len(ids) <= budget or spans[stop][1] - left <= budget // 2
        ):
            right = spans[stop][1]
            stop += 1
        offset = max(0, min((left + right - budget) // 2, len(ids) - budget))
        prefix = [tokenizer.cls_token_id]
        role_pos, role = next(pair for pair in reversed(roles) if pair[0] <= offset)
        if role_pos < offset:
            prefix.append(role)
        tokens = prefix + ids[offset : offset + budget] + [tokenizer.sep_token_id]
        for a, b, label in spans[first:stop]:
            pos = len(prefix) + a - offset
            assert tokens[pos] == start and tokens[pos + b - a - 1] == end
            mentions.append((len(windows), pos, label))
        windows.append(tokens)
        first = stop
    assert len(mentions) == len(hits) and max(map(len, windows)) <= max_length
    return Dialogue(options, windows, mentions, len(ids) + 2)


class DialogueSelector(nn.Module):
    """Один encoder для всех кандидатов. Выход — логиты вариантов каждого чата."""

    def __init__(self, encoder, pad_id):
        super().__init__()
        self.encoder = encoder
        self.pad_id = pad_id
        dim = encoder.config.hidden_size
        self.price = nn.Linear(dim, 1)
        self.abstain = nn.Linear(dim, 1)

    def forward(self, batch):
        device = self.price.weight.device
        windows = [window for chat in batch for window in chat.windows]
        # Округление уменьшает число разных форм тензоров на MPS.
        width = 32 * ceil(max(map(len, windows)) / 32)
        tokens = torch.tensor(
            [w + [self.pad_id] * (width - len(w)) for w in windows], device=device
        )
        lengths = torch.tensor([len(w) for w in windows], device=device)
        mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
        hidden = self.encoder(
            input_ids=tokens, attention_mask=mask.long()
        ).last_hidden_state

        rows, positions, groups = [], [], []
        offset = 0
        for chat in batch:
            by_string = [[] for _ in chat.options[1:]]
            for window, pos, label in chat.mentions:
                by_string[label - 1].append(len(rows))
                rows.append(offset + window)
                positions.append(pos)
            groups.extend(by_string)
            offset += len(chat.windows)
        row = torch.tensor(rows, device=device)
        pos = torch.tensor(positions, device=device)
        scores = self.price(hidden[row, pos]).flatten()
        # Не складываем повторы. Фиктивные позиции не участвуют в максимуме.
        size = max(map(len, groups))
        idx = torch.tensor([g + [-1] * (size - len(g)) for g in groups], device=device)
        best = scores[idx].masked_fill(idx < 0, -torch.inf).amax(dim=1)
        none = self.abstain(hidden[:, 0]).flatten()
        per_chat = best.split([len(chat.options) - 1 for chat in batch])
        per_window = none.split([len(chat.windows) for chat in batch])
        return [torch.cat((n.mean().view(1), s)) for n, s in zip(per_window, per_chat)]


def training_labels(encoded, targets):
    """Только fit. Пропускаем пустые списки и недостижимые положительные ответы."""
    return {
        key: encoded[key].options.index(target)
        for key, target in targets.items()
        if encoded[key].windows and target in encoded[key].options
    }


def train_selector(
    model, encoded, labels, *, epochs, lr, batch_size, micro_batch, seed
):
    """Накопление градиента с равным весом чатов, включая неполный последний batch."""
    if not labels or not 1 <= micro_batch <= batch_size:
        raise ValueError("Проверьте размер batch и обучающую выборку")
    rng = Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ids = list(labels)
    history = []
    model.train()
    for _ in range(epochs):
        rng.shuffle(ids)
        total = 0.0
        for i in range(0, len(ids), batch_size):
            block = ids[i : i + batch_size]
            block.sort(key=lambda k: max(map(len, encoded[k].windows)))
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(block), micro_batch):
                keys = block[j : j + micro_batch]
                logits = model([encoded[k] for k in keys])
                loss = sum(
                    -F.log_softmax(s, dim=0)[labels[k]] for k, s in zip(keys, logits)
                )
                (loss / len(block)).backward()
                total += loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        history.append(float(total) / len(ids))
    return history


@torch.inference_mode()
def predict_selector(model, encoded, keys, micro_batch, *, distributions=None):
    """Вернуть лидера и оценки. Для диагностики сохранить softmax в порядке options."""
    model.eval()
    out = {k: (NONE, 0.0, 1.0) for k in keys if not encoded[k].windows}
    if distributions is not None:
        distributions.update({k: [1.0] for k in out})
    ids = sorted(
        (k for k in keys if k not in out),
        key=lambda k: max(map(len, encoded[k].windows)),
    )
    for i in range(0, len(ids), micro_batch):
        group = ids[i : i + micro_batch]
        logits = model([encoded[k] for k in group])
        for k, s in zip(group, logits):
            prob = s.softmax(dim=0).cpu()
            if not torch.isfinite(prob).all():
                raise ValueError("Некорректная вероятность")
            top = int(prob[1:].argmax()) + 1
            if distributions is not None:
                distributions[k] = prob.tolist()
            out[k] = (encoded[k].options[top], float(prob[top]), float(prob[0]))
    assert set(out) == set(keys)
    return out
