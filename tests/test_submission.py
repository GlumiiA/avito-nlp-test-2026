"""Проверка формата отправки на искусственных репликах."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import read_input, validate_csv, write_answer


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "answer.csv"
        self.chats = {
            "001": ("Goods", [
                {"side": True, "text": "Цена 17000"},
                {"side": False, "text": "Дам 12,5К или 15\u00a0000 ₽ с доставкой"},
            ]),
            "2": ("Services", []),
        }

    def test_roundtrip(self):
        for price in ("12,5К", "15\u00a0000 ₽", "NONE"):
            with self.subTest(price=price):
                answers = {"001": price, "2": "NONE"}
                write_answer(self.path, self.chats, answers)
                self.assertEqual(validate_csv(self.path, self.chats), answers)
                with self.assertRaises(FileExistsError):
                    write_answer(self.path, self.chats, answers)
                self.path.unlink()

    def test_invalid_span(self):
        for price in ("", " ", "12,5к", "15000", "15 000 ₽", "17000", None):
            with self.subTest(price=price), self.assertRaises(ValueError):
                write_answer(self.path, self.chats, {"001": price, "2": "NONE"})

    def test_invalid_csv(self):
        header = "chat_id,target_price\n"
        for content in (
            "", "chat_id,target\n001,NONE\n2,NONE", header + "001,NONE",
            header + "001,NONE\n001,NONE", header + "1,NONE\n2,NONE",
            header + "2,NONE\n001,NONE", header + "001,12,5К\n2,NONE",
            header + "001,NONE\n2,NONE\n3,NONE", header + "001,\n2,NONE",
        ):
            self.path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaises(ValueError):
                validate_csv(self.path, self.chats)

    def test_distinct_string_ids(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "vertical", "payload"])
            for key in ("007", "7"):
                writer.writerow([key, "Goods", json.dumps(self.chats["001"][1])])
        self.assertEqual(list(read_input(self.path)), ["007", "7"])

    def test_duplicate_input_id(self):
        self.path.write_text("chat_id,vertical,payload\n01,Goods,[]\n01,Goods,[]\n")
        with self.assertRaises(ValueError):
            read_input(self.path)


class EnsembleTests(unittest.TestCase):
    def test_five_models(self):
        self.check_ensemble(False)

    def test_six_models(self):
        self.check_ensemble(True)

    def check_ensemble(self, include_val):
        from unittest.mock import Mock, patch

        import numpy as np

        from src.pipeline import CONFIG, infer

        # Отдельная координата для каждой модели показывает её вес в среднем.
        expected = ["fold_1", "fold_2", "fold_3", "fold_4", "full_train"]
        cfg = CONFIG.copy()
        if include_val:
            expected.insert(0, "train_val")
            cfg["include_val"] = True
        outputs = np.eye(len(expected), 6, dtype=np.float32).reshape(-1, 3, 2)
        with (
            patch("transformers.AutoTokenizer.from_pretrained"),
            patch("transformers.AutoModelForQuestionAnswering.from_pretrained") as load,
            patch("src.pipeline.encode"),
            patch("src.qa_training.predict", side_effect=outputs),
            patch("src.qa_training.decode_scores") as decode,
        ):
            load.return_value = (Mock(), {})
            decode.return_value = {"1": ("10", 0), "2": ("20", -0.01)}
            chats = {"1": ("Goods", []), "2": ("Services", [])}
            result = infer(chats, Path("artifacts"), cfg, "cpu")
        names = [call.args[0].name for call in load.call_args_list]
        self.assertEqual(names, expected)
        decode.assert_called_once()
        np.testing.assert_allclose(decode.call_args.args[0], outputs.mean(axis=0))
        self.assertEqual(result, {"1": "10", "2": "NONE"})
