import unittest

from evaluate import evaluate, split_ratings


class ItemBasedEvaluationTests(unittest.TestCase):
    def test_split_is_reproducible_and_hides_test_ratings(self):
        ratings = {
            "A": {f"I{i}": float(i) for i in range(1, 6)},
            "B": {f"I{i}": float(6 - i) for i in range(1, 6)},
        }
        train, test = split_ratings(ratings, test_ratio=0.4, seed=42)
        self.assertEqual((train, test), split_ratings(ratings, 0.4, 42))
        self.assertEqual(len(test), 4)
        for user_id, item_id, true_rating in test:
            self.assertNotIn(item_id, train[user_id])
            self.assertEqual(ratings[user_id][item_id], true_rating)
        self.assertEqual(len(ratings["A"]), 5)

    def test_unseen_item_counts_against_coverage_without_crashing(self):
        train = {
            "A": {"I1": 5, "I2": 4},
            "B": {"I1": 4, "I2": 3},
        }
        metrics = evaluate(train, [("A", "I3", 5)], k=1, min_common=2)
        self.assertEqual(metrics["evaluated"], 0)
        self.assertEqual(metrics["total_test"], 1)
        self.assertEqual(metrics["coverage"], 0)
        self.assertEqual(metrics["precision"], 0)
        self.assertEqual(metrics["recall"], 0)


if __name__ == "__main__":
    unittest.main()
