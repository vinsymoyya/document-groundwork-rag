import unittest
from unittest.mock import Mock

from groundwork.grounding import fit, judge_support, metrics


class GroundingTests(unittest.TestCase):
    def test_fit_pools_inverted_buckets(self):
        rows = [{"prediction": True, "human": False}, {"prediction": False, "human": True}]
        self.assertEqual(fit(rows), [0.5, 0.5])

    def test_fit_and_disjoint_score(self):
        rows = [{"prediction": True, "human": True}, {"prediction": False, "human": False}]
        rates = fit(rows)
        self.assertEqual(rates, [1 / 3, 2 / 3])
        stats = metrics(
            [
                {"id": "a", "prediction": True, "human": False},
                {"id": "b", "prediction": False, "human": True},
                {"id": "c", "prediction": None, "human": True},
            ],
            rates,
        )
        self.assertEqual(stats["kappa"], -1)
        self.assertEqual(stats["compared"], 2)
        self.assertEqual(stats["total"], 3)
        self.assertAlmostEqual(stats["brier"], 4 / 9)

    def test_judge_contract(self):
        model = Mock(return_value={"supported": "false"})
        self.assertIsNone(judge_support(model, "question", "context", "answer"))
        self.assertNotIn("source_id", str(model.call_args))
        model.return_value = {"supported": False}
        self.assertFalse(judge_support(model, "question", "context", "answer"))
