import unittest

from experiments.pronunciation.fetch_l2arctic_pilot import HOLDOUT, SPEAKERS
from experiments.pronunciation.pronunciada_holdout import summarize, THRESHOLD


class HoldoutTests(unittest.TestCase):
    def test_split_and_fixed_decision_keep_unpaired_errors_in_end_to_end_denominator(self):
        self.assertEqual(len(set(HOLDOUT)), 18)
        self.assertTrue(set(SPEAKERS).isdisjoint(HOLDOUT))
        def row(speaker, tag, score):
            return {"speaker": speaker, "phones": [
                {"candidate": "T" if score is not None else None, "error": tag != "correct",
                 "annotation_type": tag, "probability": None, "model_score": score}]}
        summary = summarize([row("A", "s", THRESHOLD), row("A", "s", None),
                             row("B", "d", .999), row("B", "correct", .6)])
        self.assertEqual(summary["pooled"]["counts"], {"tp": 1, "fp": 1, "fn": 1, "tn": 0})
        self.assertEqual(summary["recall_including_unpaired"], 1 / 3)
        self.assertEqual(summary["bootstrap_95"]["recall"]["bounds"], [0.0, 1.0])
        self.assertFalse(summary["release_evidence"])
