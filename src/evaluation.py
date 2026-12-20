"""Exact match по chat_id и диагностика правила последнего кандидата."""

from collections import defaultdict

from .data import NONE, VERTICALS, signature


def counts(pairs):
    p = t = c = 0
    for gold, guess in pairs:
        p += guess != NONE
        t += gold != NONE
        c += gold != NONE and gold == guess
    return p, t, c, 2 * c / (p + t) if p + t else None


def evaluate(gold, predictions):
    """Как в ноутбуке 01, gold содержит пары (vertical, target) по ID."""
    by_id = {}
    for key, guess in predictions:
        if key in by_id or not isinstance(guess, str) or not guess.strip():
            raise ValueError("Повтор ID или пустой ответ")
        by_id[key] = guess
    if by_id.keys() != gold.keys():
        raise ValueError("Наборы ID различаются")
    groups = {v: [] for v in VERTICALS}
    for key, (vertical, target) in gold.items():
        groups[vertical].append((target, by_id[key]))
    scores = {v: counts(pairs) for v, pairs in groups.items()}
    f1 = [row[-1] for row in scores.values()]
    return scores, sum(f1) / len(VERTICALS) if None not in f1 else None


def baseline_outcome(target, guess, options):
    """Шесть исходов baseline для правила, которое отказывается при пустом списке."""
    if guess == target:
        return "negative" if target == NONE else "correct"
    if target == NONE:
        return "extra"
    if guess == NONE:
        return "miss"
    return "choice" if target in options else "unreachable"


def selection_outcome(target, guess, options):
    """Отличаем отказ при доступной цене от отсутствия эталона у генератора."""
    if guess == NONE and target != NONE:
        return "false_abstention" if target in options else "unreachable_abstention"
    return baseline_outcome(target, guess, options)


def paired_interval(truth, old, new, data, *, seed, repeats=2000, seed_per_stratum=False):
    """95% интервал разности macro-F1 (new − old) на фиксированных прогнозах.

    Пересэмплируем целые диалоги внутри страт с одинаковым составом вертикалей.
    Для обоих методов используем одни и те же индексы групп.
    """
    import numpy as np

    if old.keys() != truth.keys() or new.keys() != truth.keys():
        raise ValueError("Наборы ID для парного сравнения различаются")
    groups, strata = defaultdict(list), defaultdict(list)
    for k in truth:
        groups[signature(data[k][1])].append(k)
    for group in groups.values():
        strata[tuple(sorted(truth[k][0] for k in group))].append(group)
    rng = np.random.default_rng(seed)
    totals = np.zeros((repeats, 2, len(VERTICALS), 3), dtype=int)
    for index, blocks in enumerate(strata.values()):
        # В исходном сравнении Drop с baseline генератор перезапускался для каждой страты.
        if seed_per_stratum:
            rng = np.random.default_rng(seed + index)
        stats = np.array(
            [
                [
                    [
                        counts((truth[k][1], model[k]) for k in block if truth[k][0] == v)[:3]
                        for v in VERTICALS
                    ]
                    for model in (old, new)
                ]
                for block in blocks
            ]
        )
        for start in range(0, repeats, 50):
            chunk = totals[start : start + 50]
            ix = rng.integers(len(blocks), size=(len(chunk), len(blocks)))
            chunk += stats[ix].sum(axis=1)
    p, t, c = np.moveaxis(totals, -1, 0)
    assert np.all(p + t > 0)
    macro = (2 * c / (p + t)).mean(axis=-1)
    return np.quantile(macro[:, 1] - macro[:, 0], [0.025, 0.975])
