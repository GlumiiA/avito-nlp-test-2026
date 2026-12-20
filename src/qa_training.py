"""Обучение ruRoBERTa и повторное декодирование локального OOF-кэша."""

import json
import math
import random
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering

from .extractive_qa import decode, training_rows


def batches(rows, cfg, epoch):
    shuffled = rows.copy()
    random.Random(cfg["seed"] + epoch).shuffle(shuffled)
    size = cfg["batch"]
    for i in range(0, len(rows), size):
        yield sorted(shuffled[i:i + size], key=lambda item: len(item[0].ids))


def forward(model, windows):
    width = max(len(w.ids) for w in windows)
    ids = torch.full((len(windows), width), model.config.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, w in enumerate(windows):
        ids[i, :len(w.ids)] = torch.tensor(w.ids)
        mask[i, :len(w.ids)] = 1
    out = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
    return torch.stack((out.start_logits, out.end_logits), dim=-1)


def step(model, optimizer, block, micro):
    """Суммируем вероятности только согласованных пар, не скрещивая повторы."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Общий знаменатель для всего логического батча, включая разные micro-batch.
    for start in range(0, len(block), micro):
        part = block[start:start + micro]
        logits = forward(model, [w for w, _ in part])
        losses = []
        for scores, (w, pairs) in zip(logits, part, strict=True):
            logp = scores[:len(w.ids)].log_softmax(dim=0)
            joint = torch.stack([logp[a, 0] + logp[b, 1] for a, b in pairs])
            loss = -0.5 * joint.logsumexp(dim=0)
            losses.append(loss)
        loss = torch.stack(losses).sum() / len(block)
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def load_model(source, seed, device="mps"):
    torch.manual_seed(seed)
    model, info = AutoModelForQuestionAnswering.from_pretrained(
        source, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    missing = [k for k in info["missing_keys"] if not k.startswith("qa_outputs.")]
    if missing or info.get("mismatched_keys"):
        raise ValueError(f"Не загрузились веса encoder: {missing[:3]}")
    return model.to(device)


def pilot(source, examples, gold, folds, cfg):
    rows = list(training_rows(folds[0][0], examples, gold))
    model = load_model(source, cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], foreach=False)
    blocks = batches(rows, cfg, 1)
    # Отдельный стресс-тест для длинных окон, включая аллокацию AdamW.
    longest = sorted(rows, key=lambda x: len(x[0].ids))[-cfg["micro"]:]
    step(model, opt, longest, cfg["micro"])
    torch.mps.synchronize()
    start = perf_counter()
    for _ in range(3):
        step(model, opt, next(blocks), cfg["micro"])
    torch.mps.synchronize()
    seconds = (perf_counter() - start) / 3
    hours = seconds * math.ceil(len(rows) / cfg["batch"]) * cfg["epochs"] / 3600
    print(f"Шаг {seconds:.2f} с · память драйвера MPS сейчас "
          f"{torch.mps.driver_allocated_memory() / 2**30:.1f} ГиБ")
    print(f"Приблизительно {hours:.2f} ч на fit фолда, {hours * len(folds):.2f} ч "
          "на все fit без оценки и записи. Замер по трём шагам.", flush=True)


@torch.inference_mode()
def predict(model, valid, examples, micro):
    model.eval()
    windows = [w for k in valid for w in examples[k][1]]
    result = [None] * len(windows)
    order = sorted(range(len(windows)), key=lambda i: len(windows[i].ids))
    for start in range(0, len(order), micro):
        ix = order[start:start + micro]
        logits = forward(model, [windows[i] for i in ix]).cpu().numpy()
        for i, scores in zip(ix, logits, strict=True):
            result[i] = scores[:len(windows[i].ids)]
    return np.concatenate(result)


def read_predictions(path, valid, examples):
    scores = np.load(path / "logits.npy", mmap_mode="r")
    return decode_scores(scores, valid, examples)


def decode_scores(scores, valid, examples):
    cursor, predictions = 0, {}
    for key in valid:
        text, windows = examples[key]
        slices = []
        for window in windows:
            stop = cursor + len(window.ids)
            slices.append(scores[cursor:stop])
            cursor = stop
        predictions[key] = decode(text, windows, slices)
    if cursor != len(scores):
        raise ValueError("Неверное число токенов в прогнозе")
    return predictions


def train_epoch(model, optimizer, rows, cfg, epoch, folder):
    steps = math.ceil(len(rows) / cfg["batch"])
    total = steps * cfg["epochs"]
    torch.manual_seed(cfg["seed"] + epoch)
    started = perf_counter()
    for batch, block in enumerate(batches(rows, cfg, epoch), 1):
        t = (epoch - 1) * steps + batch
        warmup = max(1, int(0.06 * total))
        scale = min(t / warmup, (total - t + 1) / (total - warmup + 1))
        optimizer.param_groups[0]["lr"] = cfg["lr"] * scale
        step(model, optimizer, block, cfg["micro"])
        if batch % 100 == 0 or batch == steps:
            print(f"{folder.name} · эпоха {epoch} · {batch}/{steps} · "
                  f"{(perf_counter() - started) / 60:.1f} мин", flush=True)


def fit_fold(folder, source, fit, valid, examples, gold, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(training_rows(fit, examples, gold))
    model = None
    for epoch in range(1, cfg["epochs"] + 1):
        path = folder / f"epoch_{epoch}"
        prev = folder / f"epoch_{epoch - 1}"
        if not path.exists():
            if model is None:
                model = load_model(source if epoch == 1 else prev, cfg["seed"])
                optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
                if epoch > 1:
                    state = torch.load(prev / "adam.pt", map_location="cpu", weights_only=True)
                    optimizer.load_state_dict(state)
                    del state
            train_epoch(model, optimizer, rows, cfg, epoch, folder)
            tmp = folder / f".epoch_{epoch}.partial"
            tmp.mkdir(exist_ok=True)
            model.save_pretrained(tmp)
            if epoch < cfg["epochs"]:
                torch.save(optimizer.state_dict(), tmp / "adam.pt")
            np.save(tmp / "logits.npy", predict(model, valid, examples, cfg["micro"]))
            tmp.rename(path)
            (prev / "adam.pt").unlink(missing_ok=True)
        predictions = read_predictions(path, valid, examples)
        with (path / "predictions.json").open("w") as out:
            json.dump({k: [s, m if math.isfinite(m) else None]
                       for k, (s, m) in predictions.items()}, out, allow_nan=False)
        yield epoch, predictions
