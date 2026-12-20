"""Проверки exact match и границ кандидатов на искусственных репликах."""

import unittest

import numpy as np

from src.candidates import predict_last, refined_candidates
from src.data import NONE, VERTICALS
from src.evaluation import counts, evaluate, selection_outcome
from src.extractive_qa import boundaries, decode, dialogue, matches, training_rows


class EvaluationTests(unittest.TestCase):
    def test_exact_string_and_none(self):
        price = "12\u00a0500 ₽"
        for wrong in ("12 500 ₽", "12500", "12\u00a0500", price + " "):
            with self.subTest(wrong=wrong):
                self.assertEqual(counts([(price, wrong)]), (1, 1, 0, 0))
        self.assertEqual(counts([("12К", "12к")]), (1, 1, 0, 0))
        self.assertEqual(counts([(NONE, NONE)]), (0, 0, 0, None))
        self.assertEqual(counts([(NONE, price)]), (1, 0, 0, 0))
        self.assertEqual(counts([(price, NONE)]), (0, 1, 0, 0))

    def test_macro_weights_verticals_equally_and_matches_by_id(self):
        gold = {v: (v, "10") for v in VERTICALS}
        gold["extra"] = ("Goods", NONE)
        gold["miss"] = ("Goods", "20")
        guesses = [(v, "10") for v in reversed(VERTICALS)]
        scores, macro = evaluate(gold, guesses + [("miss", NONE), ("extra", "15")])
        self.assertEqual(scores["Goods"], (2, 2, 1, 0.5))
        self.assertEqual(macro, 0.875)

    def test_reject_invalid_predictions(self):
        for predictions in ([], [("a", "1")] * 2, [("b", "1")], [("a", " ")]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                evaluate({"a": ("Goods", "1")}, predictions)

    def test_abstention_depends_on_reachability(self):
        self.assertEqual(selection_outcome("5к", NONE, ["5к"]), "false_abstention")
        self.assertEqual(selection_outcome("5к", NONE, ["5"]), "unreachable_abstention")


class CandidateTests(unittest.TestCase):
    def test_preserve_buyer_offsets_and_repetitions(self):
        price = "10\u00a0000 ₽"
        messages = [
            {"side": True, "text": "Цена 15 000 ₽"},
            {"side": False, "text": f"За {price}? Ровно {price}"},
            {"side": False, "text": "Или 12,5К? 15 Т. Р."},
        ]
        hits = refined_candidates(messages)
        self.assertEqual([h.text for h in hits], [price, price, "12,5К", "15 Т. Р."])
        self.assertEqual([h.message_idx for h in hits], [1, 1, 2, 2])
        self.assertLess(hits[0].end, hits[1].start)
        for h in hits:
            self.assertEqual(messages[h.message_idx]["text"][h.start:h.end], h.text)

    def test_technical_digits_cannot_merge_with_price(self):
        # Без разделения интервалов конец escape может захватить трёхзначное число.
        text = r"<PERSON_NAME-#12> \uab38 200 руб"
        hits = refined_candidates([{"side": False, "text": text}])
        self.assertEqual([h.text for h in hits], ["200 руб"])
        self.assertEqual(hits[0].start, text.index("200"))

    def test_empty_list_returns_none(self):
        hits = refined_candidates([{"side": True, "text": "500 ₽"}])
        self.assertEqual(hits, [])
        self.assertEqual(predict_last(hits), NONE)


class ExtractiveQATests(unittest.TestCase):
    def test_buyer_spans_preserve_spacing_and_cannot_cross_turns(self):
        price = "15\u00a0000 ₽"
        messages = [{"side": side, "text": price} for side in (True, False, False)]
        text, ranges = dialogue("Goods", messages)
        seller = text.index(price)
        offsets = [(0, 0), (seller, seller + len(price))]
        for start, end in ranges:
            offsets.extend([(start, start + 1), (start + 1, start + 2), (start + 2, end)])
        window = boundaries(text, ranges, list(range(len(offsets))), offsets)
        self.assertEqual(matches(text, window, price), [(2, 4), (5, 7)])
        self.assertFalse(matches(text, window, "1"))

        # Наибольшая сумма логитов у пары из разных реплик. Лучшая допустимая пара — (2, 4).
        scores = np.zeros((len(offsets), 2))
        scores[1] = 100  # продавец
        scores[2, 0], scores[7, 1], scores[4, 1] = 5, 6, 3
        self.assertEqual(decode(text, [window], [scores]), (price, 8))

    def test_each_span_competes_with_cls_in_its_own_window(self):
        text = "100 200"
        windows = [
            boundaries(text, [(0, 7)], [0, 1], [(0, 0), span])
            for span in [(0, 3), (4, 7)]
        ]
        scores = [np.array([[9, 9], [10, 10]]), np.array([[1, 1], [4, 4]])]
        self.assertEqual(decode(text, windows, scores), ("200", 6))

    def test_missing_target_is_not_a_negative_training_example(self):
        text = "100 200"
        first = boundaries(text, [(0, 7)], [0, 1], [(0, 0), (0, 3)])
        second = boundaries(text, [(0, 7)], [0, 1], [(0, 0), (4, 7)])
        examples = {"a": (text, [first, second])}

        def labels(target):
            rows = training_rows(["a"], examples, {"a": ("Goods", target)})
            return [pairs for _, pairs in rows]

        self.assertEqual(labels("300"), [])
        self.assertEqual(labels(NONE), [[(0, 0)], [(0, 0)]])
        self.assertEqual(labels("200"), [[(0, 0)], [(1, 1)]])

    def test_no_buyer_span(self):
        window = boundaries("100", [], [0, 1], [(0, 0), (0, 3)])
        self.assertEqual(decode("100", [window], [np.ones((2, 2))]), (NONE, -np.inf))
