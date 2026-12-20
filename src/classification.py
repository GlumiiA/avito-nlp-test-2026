"""Классификация вхождений и принятие решения на уровне диалога."""

import re
from collections import Counter
from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import NONE


STRUCTURE = [
    "first", "last", "relative_position", "n_candidates", "n_strings",
    "frequency", "message_length", "in_message", "length", "digits",
    "letters", "currency",
]
CURRENCY = re.compile(r"₽|р\.?$|руб", re.I)


def marked_context(messages, candidate, context="message", mask=False):
    """Метки ставятся ровно по одному интервалу, даже при повторе суммы."""
    i = candidate.message_idx
    text = messages[i]["text"]
    start, end = candidate.start, candidate.end
    assert not messages[i]["side"] and text[start:end] == candidate.text
    value = re.sub(r"\d+", "N", candidate.text) if mask else candidate.text
    left, right = text[:start], text[end:]
    if context == "local":
        left, right = left[-50:], right[:50]
    marked = f"{left} __CAND__ {value} __END__ {right}"
    if context in ("message", "local"):
        return marked
    if context != "neighbors":
        raise ValueError(context)
    parts = []
    for j in range(max(0, i - 1), min(len(messages), i + 2)):
        role = "__SELLER__" if messages[j]["side"] else "__BUYER__"
        parts.append(role + " " + (marked if i == j else messages[j]["text"]))
    return "\n".join(parts)


def feature_rows(vertical, messages, candidates, *, context="message", mask=False):
    """Порядок строк совпадает с порядком кандидатов в диалоге."""
    freq = Counter(c.text for c in candidates)
    counts = Counter(c.message_idx for c in candidates)
    n = len(candidates)
    for j, c in enumerate(candidates):
        yield {
            "text": marked_context(messages, c, context, mask),
            "vertical": vertical,
            "first": int(j == 0),
            "last": int(j == n - 1),
            "relative_position": j / max(1, n - 1),
            "n_candidates": n,
            "n_strings": len(freq),
            "frequency": freq[c.text],
            "message_length": len(messages[c.message_idx]["text"]),
            "in_message": counts[c.message_idx],
            "length": len(c.text),
            "digits": sum(s.isdigit() for s in c.text),
            "letters": int(any(s.isalpha() for s in c.text)),
            "currency": int(bool(CURRENCY.search(c.text))),
        }


def candidate_dataset(data, hits, **representation):
    """Матрица в порядке вхождений, индекс — ID чата. Target только в метках."""
    rows, labels, owners = [], [], []
    for k, cs in hits.items():
        vertical, messages, target = data[k]
        rows.extend(feature_rows(vertical, messages, cs, **representation))
        labels.extend(c.text == target for c in cs)
        owners.extend([k] * len(cs))
    return pd.DataFrame(rows, index=owners), np.asarray(labels, dtype=int)


def make_model(*, seed, text="both", structure=False, vertical=False, C=1.0):
    if text not in ("char", "word", "both"):
        raise ValueError(text)
    blocks = []
    if text in ("char", "both"):
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                               sublinear_tf=True)
        blocks.append(("char", char, "text"))
    if text in ("word", "both"):
        word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                               min_df=2, sublinear_tf=True)
        blocks.append(("word", word, "text"))
    if structure:
        blocks.append(("structure", StandardScaler(with_mean=False), STRUCTURE))
    if vertical:
        blocks.append(("vertical", OneHotEncoder(handle_unknown="ignore"), ["vertical"]))
    return Pipeline([
        ("features", ColumnTransformer(blocks, sparse_threshold=1.0)),
        ("lr", LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=seed)),
    ])


def rank_candidates(candidates, scores):
    """Уникальные строки по убыванию максимума, затем позиции вхождения."""
    if len(candidates) != len(scores):
        raise ValueError("Разное число оценок и кандидатов")
    best = {}
    for i, (c, score) in enumerate(zip(candidates, scores)):
        best[c.text] = max(best.get(c.text, (-1, -1)), (float(score), i))
    return [(s, *best[s]) for s in sorted(best, key=best.get, reverse=True)]


def best_candidate(candidates, scores):
    ranking = rank_candidates(candidates, scores)
    return ranking[0][:2] if ranking else (NONE, 0.0)


def decide(best, vertical, threshold):
    text, score = best
    cutoff = threshold[vertical] if isinstance(threshold, Mapping) else threshold
    return text if score >= cutoff else NONE


def oof_scores(hits, frame, labels, folds, *, seed, drop=(), weighted=False, **config):
    """OOF-оценки всех вхождений по чатам. Исключения действуют только на fit."""
    assert list(frame.index) == [k for k, cs in hits.items() for _ in cs]
    scores = np.full(len(frame), np.nan)
    for fit_ids, valid_ids in folds:
        assert set(fit_ids).isdisjoint(valid_ids)
        fit = frame.index.isin(set(fit_ids) - set(drop))
        valid = frame.index.isin(valid_ids)
        assert np.isnan(scores[valid]).all()
        model = make_model(seed=seed, **config)
        kwargs = {"lr__sample_weight": 1 / frame.loc[fit, "frequency"].to_numpy()} if weighted else {}
        model.fit(frame.loc[fit], labels[fit], **kwargs)
        assert model["lr"].n_iter_.max() < model["lr"].max_iter
        scores[valid] = model.predict_proba(frame.loc[valid])[:, 1]
    assert np.isfinite(scores).all()
    return split_scores(hits, scores)


def split_scores(hits, scores):
    """Вернуть оценки вхождений в исходном порядке по диалогам."""
    if len(scores) != sum(map(len, hits.values())):
        raise ValueError("Разное число оценок и вхождений")
    result, start = {}, 0
    for k, cs in hits.items():
        end = start + len(cs)
        result[k] = scores[start:end]
        start = end
    return result


def holdout_scores(data, fit_hits, hold_hits, *, seed):
    """Контроль Drop с локальным контекстом. Метки holdout не читаются."""
    if not fit_hits.keys().isdisjoint(hold_hits):
        raise ValueError("Пересечение fit и holdout")
    x, y = candidate_dataset(data, fit_hits, context="local")
    model = make_model(seed=seed).fit(x, y)
    assert model["lr"].n_iter_.max() < model["lr"].max_iter
    rows = [row for k, cs in hold_hits.items()
            for row in feature_rows(*data[k][:2], cs, context="local")]
    scores = model.predict_proba(pd.DataFrame(rows))[:, 1]
    return split_scores(hold_hits, scores)
