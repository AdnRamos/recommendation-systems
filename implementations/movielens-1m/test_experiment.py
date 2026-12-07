import unittest

import numpy as np
import torch

from dataset import split_ratings
from experiment import evaluate
from item_knn import ItemBasedKNN
from metrics import mse


class MovieLensTests(unittest.TestCase):
    def setUp(self):
        self.train = np.array([
            [5, 4, 1, 0, 0, 0],
            [5, 4, 1, 5, 1, 0],
            [4, 5, 1, 4, 2, 0],
            [5, 5, 1, 4, 2, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.float32)

    def test_split_has_exact_counts_and_no_shared_ratings(self):
        rows = np.array([[u, i, (u + i) % 5 + 1] for u in range(5) for i in range(3)])
        train, test = split_ratings(rows, 42)
        self.assertEqual(np.count_nonzero(train), 12)
        self.assertEqual(np.count_nonzero(test), 3)
        self.assertFalse(np.any((train > 0) & (test > 0)))
        np.testing.assert_array_equal(train + test, rows[:, 2].reshape(5, 3))
        np.testing.assert_array_equal(test, split_ratings(rows, 42)[1])

    def test_vectorized_knn_matches_course_recommender(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from pathlib import Path
        import sys

        path = Path(__file__).resolve().parents[1] / "itembased-nearestneighbor" / "recommender.py"
        spec = spec_from_file_location("course_item_knn", path)
        reference = module_from_spec(spec)
        sys.modules[spec.name] = reference
        spec.loader.exec_module(reference)

        ratings = {str(user): {str(item): float(value) for item, value in enumerate(row) if value}
                   for user, row in enumerate(self.train[:-1])}
        users = np.array([0, 4])
        model = ItemBasedKNN(self.train, torch.device("cpu"))
        scores, available = model.predict(self.train[users], users, [1, 2])
        for run, k in enumerate([1, 2]):
            expected = reference.ItemBasedKNN(ratings, k=k)
            for item in (3, 4):
                prediction = expected.predict("0", str(item))
                self.assertTrue(available[run, 0, item])
                self.assertAlmostEqual(scores[run, 0, item].item(), prediction.score, places=6)
        self.assertNotEqual(scores[0, 0, 3].item(), scores[1, 0, 3].item())
        self.assertFalse(available[:, :, 5].any())
        self.assertAlmostEqual(scores[0, 0, 5].item(), float(self.train[0, :3].mean()))
        self.assertAlmostEqual(scores[0, 1, 0].item(), float(self.train[self.train > 0].mean()))

    def test_full_test_coverage_and_ranking_exclusions(self):
        test = np.zeros_like(self.train)
        test[0, [3, 4, 5]] = [5, 2, 4]
        test[4, 0] = 4
        model = ItemBasedKNN(self.train, torch.device("cpu"))
        for result in evaluate(model, self.train, test, [1, 2], 2, 2):
            self.assertEqual(result["test_ratings"], 4)
            self.assertEqual(result["fallback_predictions"], 2)
            self.assertEqual(result["precision"], 0.25)
            self.assertEqual(result["recall"], 0.25)
        self.assertAlmostEqual(mse([-2.0, 1.0, 0.0]), 5 / 3)


if __name__ == "__main__":
    unittest.main()
