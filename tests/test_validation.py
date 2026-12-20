"""Изоляция диалогов в разбиениях и согласованность OOF-прогнозов."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.data import NONE, VERTICALS, grouped_split
from src.oof import qa_predictions, read_oof, save_fold, selector_predictions


class SplitTests(unittest.TestCase):
    def test_groups_exclusions_and_reproducibility(self):
        # Один текст с разными ID и вертикалями должен оставаться в одной части.
        train = {}
        for i in range(80):
            for j in range(2):
                messages = [{"side": False, "text": f"Вопрос {i}"}]
                train[f"{i}-{j}"] = (VERTICALS[(i + j) % 4], messages, NONE if i % 2 else str(i))
        train["skip"] = ("Goods", [{"side": False, "text": "Отдельный чат"}], NONE)
        split = grouped_split(train, {"skip"}, seed=20261217)
        reordered = dict(reversed(train.items()))
        self.assertEqual(split, grouped_split(reordered, {"skip"}, seed=20261217))
        dev, holdout, folds = split
        self.assertCountEqual(dev + holdout, set(train) - {"skip"})
        self.assertEqual(len(folds), 4)
        self.assertCountEqual([k for _, valid in folds for k in valid], dev)
        for fit, valid in [(dev, holdout), *folds]:
            self.assertTrue(fit and valid)
            self.assertFalse({k.split("-")[0] for k in fit} & {k.split("-")[0] for k in valid})
        for fit, valid in folds:
            self.assertCountEqual(fit + valid, dev)


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.folds = [(["c"], ["a", "b"]), (["a", "b"], ["c"])]
        self.options = {"a": [NONE, "5", "5к"], "b": [NONE], "c": [NONE, "7"]}
        encoded = {
            k: SimpleNamespace(options=tuple(opts), windows=range(len(opts) - 1))
            for k, opts in self.options.items()
        }
        save_fold(self.folder, "run", 1, ["a", "b"], encoded,
                  {"b": [1.0], "a": [0.2, 0.3, 0.5]})
        save_fold(self.folder, "run", 2, ["c"], encoded, {"c": [0.7, 0.3]})

    def test_round_trip_preserves_id_and_option_order(self):
        rows = read_oof(self.folder, self.folds, self.options)
        self.assertEqual(rows, {
            "a": (1, [0.2, 0.3, 0.5], 2), "b": (1, [1.0], 0), "c": (2, [0.7, 0.3], 1),
        })
        with self.assertRaises(ValueError):
            read_oof(self.folder, self.folds, {**self.options, "a": [NONE, "5к", "5"]})
        with self.assertRaises(ValueError):
            read_oof(self.folder, [(["c"], ["b", "a"]), self.folds[1]], self.options)

    def test_selector_uses_threshold_even_when_none_is_more_likely(self):
        cache = read_oof(self.folder, self.folds, self.options)
        self.assertEqual(selector_predictions(cache, self.options),
                         {"a": "5к", "b": NONE, "c": "7"})

    def test_qa_cache_checks_order_and_missing_margin(self):
        folder = self.folder / "fold_1/epoch_3"
        folder.mkdir(parents=True)
        path = folder / "predictions.json"
        path.write_text(json.dumps({"a": ["5к", 0], "b": [NONE, None]}))
        scores = qa_predictions(self.folder, self.folds[:1], 3)
        self.assertEqual(scores, {"a": ("5к", 0), "b": (NONE, -float("inf"))})
        with self.assertRaises(ValueError):
            qa_predictions(self.folder, [(["c"], ["b", "a"])], 3)

    def test_distinguish_partial_and_missing_cache(self):
        (self.folder / "fold_1.json").unlink()
        with self.assertRaises(FileNotFoundError):
            read_oof(self.folder, self.folds, self.options)
        (self.folder / "fold_2.json").unlink()
        self.assertIsNone(read_oof(self.folder, self.folds, self.options))

    def test_reject_incompatible_or_corrupt_fold(self):
        path = self.folder / "fold_2.json"
        original = json.loads(path.read_text())
        for field, value in [
            ("run", "another"), ("revision", "other"), ("fit", {}), ("length", 32),
            ("windows", [0]), ("probabilities", [[0.1, 0.2]]),
            ("probabilities", [[-0.1, 1.1]]), ("probabilities", [[1.0]]),
        ]:
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps({**original, field: value}))
                with self.assertRaises(ValueError):
                    read_oof(self.folder, self.folds, self.options)
