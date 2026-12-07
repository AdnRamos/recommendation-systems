"""Confere as fórmulas e o protocolo de avaliação do Slide 5."""

import math
import unittest

from metrics import evaluate_ranking, mae, precision, recall


class MetricsTests(unittest.TestCase):
    def test_ranking_examples_from_slide(self):
        relevant = {str(item) for item in range(1, 21)}
        first = {"1", "2", "3", "4", "5", "a", "b", "c", "d", "e"}
        second = {"1", "2", "3", "a", "b"}

        self.assertEqual(precision(first, relevant), 0.50)
        self.assertEqual(recall(first, relevant), 0.25)
        self.assertEqual(precision(second, relevant), 0.60)
        self.assertEqual(recall(second, relevant), 0.15)

    def test_mae_uses_absolute_errors(self):
        self.assertEqual(mae([-2.0, 1.0, 0.0]), 1.0)
        self.assertTrue(math.isnan(mae([])))

    def test_ranking_uses_returned_items_and_averages_users(self):
        test = [("A", "hit", 4), ("A", "low", 3), ("B", "miss", 5), ("C", "low", 3)]
        recommendations = {"A": ["hit", "low"], "B": []}
        result = evaluate_ranking(test, lambda user, n: recommendations[user][:n], n=5)

        self.assertEqual(result, {"precision": 0.25, "recall": 0.5, "users": 2})

    def test_ranking_without_relevant_test_items(self):
        def recommend(user, n):
            self.fail("Usuários sem itens relevantes ficam fora da média.")

        result = evaluate_ranking([("A", "low", 2)], recommend)
        self.assertTrue(math.isnan(result["precision"]))
        self.assertTrue(math.isnan(result["recall"]))
        self.assertEqual(result["users"], 0)

    def test_top_n_must_be_positive(self):
        with self.assertRaises(ValueError):
            evaluate_ranking([], lambda user, n: [], n=0)


if __name__ == "__main__":
    unittest.main()
