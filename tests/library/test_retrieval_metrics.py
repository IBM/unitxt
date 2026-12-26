import random
import unittest

from unitxt.metrics import MAP, MRR, RetrievalAtK
from unitxt.test_utils.metrics import apply_metric


class TestRetrievalDuplicateIds(unittest.TestCase):
    def test_repeated_relevant_ids_do_not_count_as_additional_hits(self):
        predictions = ["a", "a", "c", "b"]
        references = [["a", "b", "a"]]
        retrieval = RetrievalAtK(k_list=[1, 2, 3, 4, 20])
        expected_hits = [1, 1, 1, 2, 2]
        expected_k = [1, 2, 3, 4, 4]
        for k, hits, effective_k in zip(retrieval.k_list, expected_hits, expected_k):
            with self.subTest(k=k):
                scores = retrieval.compute(references, predictions, {})
                self.assertEqual(scores[f"recall_at_{k}"], hits / 2)
                self.assertEqual(scores[f"precision_at_{k}"], hits / effective_k)
                self.assertEqual(scores[f"match_at_{k}"], 1)
        self.assertEqual(MAP().compute(references, predictions, {}), {"map": 0.75})
        self.assertEqual(MRR().compute(references, predictions, {}), {"mrr": 1.0})
        # The caller's inputs must not be modified.
        self.assertEqual(predictions, ["a", "a", "c", "b"])
        self.assertEqual(references, [["a", "b", "a"]])

    def test_duplicate_nonmatching_ids_do_not_move_first_hit(self):
        predictions = [0, 0, 1, 1, 2]
        references = [[1, 2]]
        scores = RetrievalAtK(k_list=[1, 2, 3, 4, 5]).compute(
            references, predictions, {}
        )
        self.assertEqual(scores["recall_at_2"], 0)
        self.assertEqual(scores["recall_at_4"], 0.5)
        self.assertEqual(scores["precision_at_4"], 0.25)
        self.assertEqual(scores["recall_at_5"], 1)
        self.assertAlmostEqual(MRR().compute(references, predictions, {})["mrr"], 1 / 3)
        self.assertAlmostEqual(
            MAP().compute(references, predictions, {})["map"], (1 / 3 + 2 / 5) / 2
        )

    def test_empty_reference_and_prediction(self):
        metric = RetrievalAtK(k_list=[1, 5])
        for predictions, references in [([], []), ([], ["a"]), (["a", "a"], [])]:
            with self.subTest(predictions=predictions, references=references):
                self.assertTrue(
                    all(
                        value == 0
                        for value in metric.compute(
                            [references], predictions, {}
                        ).values()
                    )
                )
                self.assertEqual(
                    MAP().compute([references], predictions, {}), {"map": 0}
                )
                self.assertEqual(
                    MRR().compute([references], predictions, {}), {"mrr": 0}
                )

    def test_multistream_pipeline(self):
        predictions = [["a", "a"], ["x", "b", "b"], []]
        references = [[["a"]], [["b"]], [["a"]]]
        metric = RetrievalAtK(k_list=[1, 2, 3], n_resamples=None)
        outputs = apply_metric(metric, predictions, references)
        self.assertEqual(
            [output["score"]["instance"]["recall_at_2"] for output in outputs],
            [1.0, 1.0, 0.0],
        )
        self.assertEqual(outputs[0]["score"]["global"]["recall_at_2"], 2 / 3)
        self.assertEqual(outputs[0]["score"]["global"]["precision_at_2"], 1 / 3)
        map_outputs = apply_metric(MAP(n_resamples=None), predictions, references)
        self.assertEqual(
            [output["score"]["instance"]["map"] for output in map_outputs],
            [1.0, 0.5, 0.0],
        )
        mrr_outputs = apply_metric(MRR(n_resamples=None), predictions, references)
        self.assertEqual(
            [output["score"]["instance"]["mrr"] for output in mrr_outputs],
            [1.0, 0.5, 0.0],
        )

    def test_randomized_set_intersection_oracle(self):
        rng = random.Random(20261226)
        k_list = [1, 2, 3, 7, 13, 40]
        metric = RetrievalAtK(k_list=k_list)
        map_metric = MAP()
        mrr_metric = MRR()
        for vocabulary in (range(12), list("abcdefghijkl")):
            for _ in range(250):
                refs = rng.choices(vocabulary, k=rng.randrange(12))
                preds = rng.choices(vocabulary, k=rng.randrange(26))
                reference_set = set(refs)
                actual = metric.compute([refs], preds, {})
                prefix_hits = [
                    len(set(preds[:i]) & reference_set) for i in range(len(preds) + 1)
                ]
                for k in k_list:
                    effective = min(k, len(preds))
                    hits = prefix_hits[effective]
                    with self.subTest(preds=preds, refs=refs, k=k):
                        self.assertAlmostEqual(
                            actual[f"precision_at_{k}"],
                            hits / effective if effective else 0,
                        )
                        self.assertAlmostEqual(
                            actual[f"recall_at_{k}"],
                            hits / len(reference_set) if reference_set else 0,
                        )
                        self.assertEqual(actual[f"match_at_{k}"], float(hits > 0))
                first_hits = [
                    i
                    for i in range(1, len(prefix_hits))
                    if prefix_hits[i] > prefix_hits[i - 1]
                ]
                average_precision = (
                    sum(prefix_hits[i] / i for i in first_hits) / len(first_hits)
                    if first_hits
                    else 0
                )
                reciprocal_rank = 1 / first_hits[0] if first_hits else 0
                self.assertAlmostEqual(
                    map_metric.compute([refs], preds, {})["map"], average_precision
                )
                self.assertAlmostEqual(
                    mrr_metric.compute([refs], preds, {})["mrr"], reciprocal_rank
                )
