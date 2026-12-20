"""Чтение train с очисткой по chat_id, принятой на этапе 1."""

import csv
import hashlib
import io
import json
from collections import Counter

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def read_train(raw: bytes, *, differences=None):
    """Вернуть записи по ID, число исходных строк и множество конфликтных ID."""
    rows, conflicts = {}, set()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    n = 0
    for n, row in enumerate(reader, 1):
        key, vertical, target = row["chat_id"], row["vertical"], row["target"]
        messages = json.loads(row["payload"])
        if not (key and target.strip() and vertical in VERTICALS):
            raise ValueError(f"Некорректная запись train №{n}")
        if not isinstance(messages, list) or not all(
            type(m["side"]) is bool and isinstance(m["text"], str) for m in messages
        ):
            raise ValueError(f"Некорректный payload в записи №{n}")
        item = vertical, messages, target
        previous = rows.setdefault(key, item)
        if previous != item:
            if differences is not None:
                fields = ("vertical", "payload", "target")
                differences.update(k for k, a, b in zip(fields, previous, item) if a != b)
            conflicts.add(key)
    for key in conflicts:
        del rows[key]
    return rows, n, conflicts


def signature(messages):
    return tuple((m["side"], m["text"]) for m in messages)


# SHA-256 идентификаторов train с полным совпадением ролей и текстов с val.
# Зафиксированы при проверке пересечений, до построения фолдов.
OVERLAP_HASHES = {
    "14942544c9401cc620bf4ba52059f2f7c5d6aba6c81defc6e1f0e39637c72575",
    "cbdc129fa9e9a95efd49fda3709d603b05cf627116d7bb91b4ab4cc532cff6f8",
}


def known_overlaps(train):
    """Найти два ранее исключённых ID без повторного чтения val."""
    excluded = {k for k in train if hashlib.sha256(k.encode()).hexdigest() in OVERLAP_HASHES}
    if len(excluded) != len(OVERLAP_HASHES):
        raise ValueError("Проверьте версию train и список пересечений")
    return excluded


def grouped_split(train, excluded_ids, *, seed):
    """Те же группы и порядок, что в ноутбуке 02. Список исключений задаётся извне."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    if not set(excluded_ids) <= train.keys():
        raise ValueError("ID для исключения отсутствует в train")
    ids = sorted(train.keys() - set(excluded_ids))
    codes = {}
    groups = {}
    for k in ids:
        groups[k] = codes.setdefault(signature(train[k][1]), len(codes))

    def split(keys, n_splits):
        labels = [f"{train[k][0]}_{train[k][2] != NONE}" for k in keys]
        group_ids = np.array([groups[k] for k in keys])
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fit, valid in cv.split(keys, labels, group_ids):
            assert set(group_ids[fit]).isdisjoint(group_ids[valid])
            yield [keys[i] for i in fit], [keys[i] for i in valid]

    dev, holdout = next(split(ids, 5))
    folds = list(split(dev, 4))
    assert Counter(k for _, valid in folds for k in valid) == Counter(dev)
    assert set(dev).isdisjoint(holdout) and len(dev) + len(holdout) == len(ids)
    return dev, holdout, folds


def checked_split(train_path, *, seed):
    """Воспроизвести на train разбиение 02 и проверить порядок ID во всех частях."""
    raw = train_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (
        "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70"
    ):
        raise ValueError("Версия train не совпадает с экспериментом 02")
    train, n, conflicts = read_train(raw)
    assert (n, len(conflicts), len(train)) == (19876, 3, 19863)
    dev, holdout, folds = grouped_split(train, known_overlaps(train), seed=seed)
    parts = [holdout] + [valid for _, valid in folds]
    hashes = [hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] for ids in parts]
    if hashes != [
        "f0def247951b83b9", "80f9776ae3f326b5", "a2027dc65814954c",
        "cefb86b0d5e156c2", "d0955e02fe52db01",
    ]:
        raise ValueError("Разбиение отличается от 02. Проверьте seed и версию sklearn")
    return train, dev, holdout, folds


def read_refit_val(path, train):
    """Проверить val для шестой модели. Два совпадения уже исключены из dev и holdout."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (
        "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6"
    ):
        raise ValueError("Для --include-val нужен исходный val.csv без пересохранения")
    val, count, conflicts = read_train(raw)
    if count != 3621 or len(val) != count or conflicts or train.keys() & val.keys():
        raise ValueError("Проверьте число строк и уникальность ID в val")
    by_text = {signature(m): (v, y) for v, m, y in val.values()}
    overlaps = {k for k, (_, m, _) in train.items() if signature(m) in by_text}
    if overlaps != known_overlaps(train):
        raise ValueError("Изменились пересечения train и val")
    for key in overlaps:
        vertical, messages, target = train[key]
        if by_text[signature(messages)] != (vertical, target):
            raise ValueError("Разметка совпадающих диалогов различается")
    return val
