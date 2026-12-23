"""Check BinaryMaxF1 against an independent exact threshold search."""

import json
import random
import sys
import unittest

import numpy as np

from unitxt.metrics import BinaryMaxF1
from unitxt.test_utils.metrics import apply_metric


def scores(labels, predictions, threshold, cls):
    predicted = [int(p >= threshold) for p in predictions]
    tp = sum(y == p == cls for y, p in zip(labels, predicted))
    fp = sum(y != cls and p == cls for y, p in zip(labels, predicted))
    fn = sum(y == cls and p != cls for y, p in zip(labels, predicted))
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return f1, precision, recall


class TestBinaryMaxF1(unittest.TestCase):
    def check_thresholds(self, labels, predictions):
        result = BinaryMaxF1().compute([[y] for y in labels], predictions, [])
        result = json.loads(json.dumps(result, allow_nan=False))
        thresholds = [*predictions, float("inf")]
        for cls, suffix in [(0, "_neg"), (1, "")]:
            optimum = max(scores(labels, predictions, t, cls)[0] for t in thresholds)
            self.assertAlmostEqual(result["max_f1_binary" + suffix], optimum)
            selected = result["best_thr_maxf1" + suffix]
            expected = scores(labels, predictions, selected, cls)
            for key, value in zip(
                ("max_f1_binary", "precision_at_max_f1", "recall_at_max_f1"), expected
            ):
                self.assertAlmostEqual(result[key + suffix], value)

    def test_threshold_cases(self):
        for labels, predictions in [
            ([0, 1], [0.5001, 0.5002]),
            ([0, 0], [0.6, 0.8]),
            ([1, 0, 0, 0], [0.3, 0, 0.7, 0]),
            ([1, 1], [0.10001, 0.10002]),
            ([1, 0, 1, 0], [0.25] * 4),
            ([0, 1, 1, 0], [-0.5, -0.1, 1.2, 1.3]),
            ([0], [1.0]),
            ([1], [1.0]),
        ]:
            with self.subTest(labels=labels, predictions=predictions):
                self.check_thresholds(labels, predictions)

    def test_randomized_against_brute_force(self):
        rng = random.Random(50131)
        for _ in range(120):
            n = rng.randrange(1, 25)
            labels = rng.choices([0, 1], k=n)
            predictions = rng.choices(
                [0.50001, 0.50002, 0.50003, 0.6, -1, 0.2, 1.2], k=n
            )
            self.check_thresholds(labels, predictions)

    def test_full_metric_pipeline(self):
        outputs = apply_metric(
            metric=BinaryMaxF1(n_resamples=10),
            references=[[0], [1]],
            predictions=[0.5001, 0.5002],
        )
        result = outputs[0]["score"]["global"]
        self.assertEqual(result["max_f1_binary"], 1.0)
        self.assertEqual(result["max_f1_binary_neg"], 1.0)

    def test_threshold_ties_select_smallest_score(self):
        result = BinaryMaxF1().compute([[0], [0]], [0.1, 0.2], [])
        self.assertEqual(result["best_thr_maxf1"], 0.1)
        self.assertGreater(result["best_thr_maxf1_neg"], 0.2)

    def test_invalid_inputs(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.assertRaisesRegex(ValueError, "finite"):
                BinaryMaxF1().compute([[0]], [value], [])
        for predictions in [[], [0, 1]]:
            with self.assertRaisesRegex(ValueError, "equally sized"):
                BinaryMaxF1().compute([[0]], predictions, [])

    def test_extreme_thresholds_json_roundtrip(self):
        for value in [
            sys.float_info.max,
            10**350,
            np.int64(2**63 - 1),
            np.uint64(2**64 - 1),
            np.float32(0.125),
        ]:
            with self.subTest(value=value):
                result = BinaryMaxF1().compute([[0]], [value], [])
                restored = json.loads(json.dumps(result, allow_nan=False))
                original = value.item() if isinstance(value, np.generic) else value
                self.assertEqual(restored["best_thr_maxf1"], original)
                self.assertGreater(restored["best_thr_maxf1_neg"], original)
                self.assertEqual(restored["max_f1_binary_neg"], 1.0)
