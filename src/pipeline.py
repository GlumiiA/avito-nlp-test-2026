"""Из корня проекта запустите python -m src.pipeline [--include-val | --predict-only]."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import NONE, VERTICALS, checked_split, read_refit_val
from .extractive_qa import MAX_ANSWER, MAX_LENGTH, MODEL, OVERLAP, REVISION, encode, training_rows

ROOT = Path(__file__).resolve().parents[1]
HEADER = ["chat_id", "target_price"]
CONFIG = dict(
    model=MODEL, revision=REVISION, seed=20261217, folds=4, full_train=True, epochs=3,
    batch=16, micro=2, lr=1e-5, length=MAX_LENGTH, overlap=OVERLAP,
    answer=MAX_ANSWER, threshold=0.0,
)


def base_model():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from .qa_weights import prepare_encoder

    files = ["config.json", "vocab.json", "merges.txt", "pytorch_model.bin"]
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=files))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("Нужен fast tokenizer для исходных координат")
    return prepare_encoder(snapshot, ROOT / ".cache/qa_08"), tokenizer


def train_models(artifacts, device, *, include_val=False):
    import torch

    from .qa_training import load_model, train_epoch

    train, dev, holdout, folds = checked_split(ROOT / "data/train.csv", seed=CONFIG["seed"])
    if len(folds) != CONFIG["folds"]:
        raise ValueError("Число фолдов отличается от конфигурации")
    keys = dev + holdout
    splits = {f"fold_{i}": fit for i, (fit, _) in enumerate(folds, 1)}
    if CONFIG["full_train"]:
        splits["full_train"] = keys
    cfg = CONFIG.copy()
    if include_val:
        val = read_refit_val(ROOT / "data/val.csv", train)
        train.update(val)
        keys = keys + list(val)
        splits["train_val"] = keys
        cfg["include_val"] = True
    source, tokenizer = base_model()
    examples = {k: encode(tokenizer, *train[k][:2]) for k in keys}
    gold = {k: (train[k][0], train[k][2]) for k in keys}
    artifacts.mkdir()
    tokenizer.save_pretrained(artifacts / "tokenizer")
    for name, fit in splits.items():
        folder = artifacts / name
        rows = list(training_rows(fit, examples, gold))
        model = load_model(source, CONFIG["seed"], device)
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
        for epoch in range(1, CONFIG["epochs"] + 1):
            train_epoch(model, optimizer, rows, CONFIG, epoch, folder)
        model.save_pretrained(folder)
        del model, optimizer
    (artifacts / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def read_input(path):
    chats = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["chat_id", "vertical", "payload"]:
            raise ValueError("Неожиданный заголовок test.csv")
        for i, row in enumerate(reader, 2):
            key = row["chat_id"]
            if not key.strip() or key in chats or row["vertical"] not in VERTICALS:
                raise ValueError(f"Пустой или повторный ID либо неверная категория в записи {i}")
            messages = json.loads(row["payload"])
            if not isinstance(messages, list) or not all(
                isinstance(m, dict) and type(m.get("side")) is bool
                and isinstance(m.get("text"), str) for m in messages
            ):
                raise ValueError(f"Некорректный payload в записи {i}")
            chats[key] = row["vertical"], messages
    if not chats:
        raise ValueError("Пустой входной файл")
    return chats


def check_answers(chats, answers):
    if list(answers) != list(chats):
        raise ValueError("Набор или порядок ID отличается от test.csv")
    for key, price in answers.items():
        if not isinstance(price, str) or not price.strip():
            raise ValueError("Пустое предсказание")
        if price != NONE and not any(
            not m["side"] and price in m["text"] for m in chats[key][1]
        ):
            raise ValueError("Ответ не совпадает с фрагментом реплики покупателя")


def validate_csv(path, chats):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError("Неверный заголовок answer.csv")
        answers = {}
        for row in rows:
            if len(row) != 2 or row[0] in answers:
                raise ValueError("Неверное число полей или повторный ID")
            answers[row[0]] = row[1]
    check_answers(chats, answers)
    return answers


def write_answer(path, chats, answers):
    check_answers(chats, answers)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="",
                            delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(HEADER)
        writer.writerows(answers.items())
    try:
        if validate_csv(tmp, chats) != answers:
            raise ValueError("Содержимое CSV изменилось при записи")
        path.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def infer(chats, artifacts, cfg, device):
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    from .qa_training import decode_scores, predict

    tokenizer = AutoTokenizer.from_pretrained(artifacts / "tokenizer", local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("Нужен fast tokenizer для исходных координат")
    examples = {key: encode(tokenizer, *row) for key, row in chats.items()}
    total = None
    names = [f"fold_{i}" for i in range(1, cfg["folds"] + 1)]
    if cfg["full_train"]:
        names.append("full_train")
    if cfg.get("include_val"):
        names.insert(0, "train_val")
    for name in names:
        folder = artifacts / name
        print(f"QA {name} · начало", flush=True)
        model, info = AutoModelForQuestionAnswering.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys")):
            raise ValueError(f"Неполная загрузка модели {name}")
        scores = predict(model.to(device), list(chats), examples, cfg["micro"])
        if not np.isfinite(scores).all():
            raise ValueError("Нечисловые логиты")
        if total is None:
            total = np.zeros_like(scores, dtype=np.float64)
        total += scores
        del model, scores
        if device == "mps":
            torch.mps.empty_cache()
        print(f"QA {name} · готово", flush=True)

    # predict восстанавливает исходный порядок окон после сортировки по длине.
    total /= len(names)
    predictions = decode_scores(total, chats, examples)
    return {key: span if margin >= cfg["threshold"] else NONE
            for key, (span, margin) in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--include-val", action="store_true",
                      help="Добавить шестую модель, обученную на train и val")
    mode.add_argument("--predict-only", action="store_true", help="Загрузить модели из artifacts/")
    args = parser.parse_args()
    output = ROOT / "answer.csv"
    artifacts = ROOT / "artifacts"
    if output.exists():
        parser.error("Сохраните существующий answer.csv под другим именем.")
    if not args.predict_only and artifacts.exists():
        parser.error("artifacts/ уже есть. Переместите каталог или укажите --predict-only.")
    if args.predict_only and not (artifacts / "config.json").is_file():
        parser.error("Нет готового комплекта в artifacts/. Сначала обучите модели.")

    if args.include_val and not (ROOT / "data/val.csv").is_file():
        parser.error("Для --include-val положите исходный val.csv в data/")

    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    print("Устройство", device, flush=True)
    chats = read_input(ROOT / "data/test.csv")
    if not args.predict_only:
        train_models(artifacts, device, include_val=args.include_val)
    cfg = json.loads((artifacts / "config.json").read_text(encoding="utf-8"))
    if cfg not in (CONFIG, dict(CONFIG, include_val=True)):
        raise ValueError("Конфигурация моделей отличается от финальной")
    write_answer(output, chats, infer(chats, artifacts, cfg, device))
    print(f"Проверен {output.name} · {len(chats)} строк данных")


if __name__ == "__main__":
    main()
