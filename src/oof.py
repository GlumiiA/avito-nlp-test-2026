"""Запись и чтение вероятностей селектора и прогнозов QA без загрузки моделей."""

import hashlib
import json
from math import inf, isclose, isfinite

REVISION = "8aee6f818db9070b635a549580dc64dcfa03e39a"
MAX_LENGTH = 512
FIT = dict(epochs=2, lr=2e-5, batch_size=16, micro_batch=2, seed=20261217)


def _digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def _metadata(fold, ids, strings):
    # Порядок ID и вариантов определяет смысл каждой позиции в softmax.
    return {
        "fold": fold, "ids": _digest(ids)[:16], "options": _digest(strings),
        "revision": REVISION, "fit": FIT, "length": MAX_LENGTH,
    }


def save_fold(folder, run_id, fold, ids, encoded, probabilities):
    """Сохранить один фолд в формате исходного повторного запуска."""
    if probabilities.keys() != set(ids):
        raise ValueError("Вероятности не соответствуют ID фолда")
    record = _metadata(fold, ids, [encoded[k].options for k in ids])
    record.update(
        run=run_id,
        windows=[len(encoded[k].windows) for k in ids],
        probabilities=[probabilities[k] for k in ids],
    )
    path = folder / f"fold_{fold}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_oof(folder, folds, options):
    """Вернуть по ID номер фолда, softmax и число окон. Отсутствие кэша допустимо в 04."""
    paths = [folder / f"fold_{i}.json" for i in range(1, len(folds) + 1)]
    if not any(path.exists() for path in paths):
        return None

    rows, runs = {}, set()
    for i, (path, (_, ids)) in enumerate(zip(paths, folds, strict=True), 1):
        if not path.is_file():
            raise FileNotFoundError(f"Неполный кэш селектора. Отсутствует {path.name}")
        record = json.loads(path.read_text(encoding="utf-8"))
        runs.add(record["run"])
        expected = _metadata(i, ids, [options[k] for k in ids])
        for field, value in expected.items():
            if record.get(field) != value:
                raise ValueError(f"{path.name} — несовпадение поля {field}")
        for key, p, w in zip(ids, record["probabilities"], record["windows"], strict=True):
            if key in rows or len(p) != len(options[key]):
                raise ValueError(f"{path.name} — повтор ID или неверное число вариантов")
            if not all(0 <= x <= 1 for x in p) or not isclose(sum(p), 1, abs_tol=1e-5):
                raise ValueError(f"{path.name} — некорректное распределение")
            if type(w) is not int or w < 0 or (w == 0) != (len(p) == 1):
                raise ValueError(f"{path.name} — некорректное число окон")
            rows[key] = (i, p, w)
    if len(runs) != 1 or rows.keys() != options.keys():
        raise ValueError("Фолды из разных запусков или неполный набор ID")
    return rows


def qa_run(root):
    """По умолчанию читаем исторический запуск, новый выбираем явно."""
    import os

    return root / ".cache/qa_08" / os.environ.get("AVITO_QA_RUN", "e139726274fc0816")


def selector_predictions(cache, options):
    """Порог 0,30 применяем к лучшей цене независимо от вероятности NONE."""
    from .data import NONE

    if cache is None:
        return None
    predictions = {}
    for key, (_, probs, _) in cache.items():
        best = max(range(1, len(probs)), key=probs.__getitem__, default=0)
        predictions[key] = options[key][best] if probs[best] >= 0.30 else NONE
    return predictions


def qa_predictions(folder, folds, epoch):
    """Один прогноз на каждый отложенный ID с проверкой порядка внутри фолда."""
    answers = {}
    for i, (fit, valid) in enumerate(folds, 1):
        path = folder / f"fold_{i}/epoch_{epoch}/predictions.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        if list(rows) != valid or not answers.keys().isdisjoint(rows) or not set(fit).isdisjoint(rows):
            raise ValueError(f"Неверные ID прогнозов QA в фолде {i}")
        for key, (span, margin) in rows.items():
            if margin is not None and not isfinite(margin):
                raise ValueError("Некорректная оценка QA")
            answers[key] = (span, -inf if margin is None else margin)
    return answers
