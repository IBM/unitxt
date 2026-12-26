import unittest

from unitxt.operators import CollateInstances
from unitxt.stream import GeneratorStream


class TestCollateInstances(unittest.TestCase):
    def test_reads_only_the_requested_batch(self):
        consumed = []

        def rows():
            for i in range(5):
                consumed.append(i)
                yield {"id": i, "data_classification_policy": ["b", "a", "b"]}

        stream = GeneratorStream(generator=rows)
        batches = CollateInstances(batch_size=2).process(stream)

        for ids in ([0, 1], [2, 3], [4]):
            self.assertEqual(
                next(batches),
                {"id": ids, "data_classification_policy": ["a", "b"]},
            )
            self.assertEqual(consumed, list(range(ids[-1] + 1)))
        self.assertEqual(list(batches), [])

    def test_rejects_zero_batch_size_after_construction(self):
        operator = CollateInstances(batch_size=2)
        operator.batch_size = 0
        with self.assertRaises(ValueError):
            next(operator.process(GeneratorStream(generator=lambda: iter([]))))
