import unittest

from experiments.pronunciation.pronunciada_previous import prediction_rows


def _recording(key, speaker, split, accuracy):
    return {"id": key, "speaker": speaker, "split": split,
            "ratings": [{"rater": "A", "pronunciation_accuracy": accuracy},
                        {"rater": "B", "pronunciation_accuracy": accuracy}]}


class PronunciadaPreviousTests(unittest.TestCase):
    def test_exports_train_only_predictions_even_if_release_gates_fail(self):
        rows = [_recording("a1", "A", "train", 10),
                _recording("a2", "A", "train", 10),
                _recording("b1", "B", "train", 50),
                _recording("c1", "C", "train", 90),
                _recording("t1", "D", "holdout", 1),
                _recording("t2", "D", "holdout", 1),
                _recording("t3", "E", "holdout", 1)]
        features = {key: {"phone_agreement": value} for key, value in (
            ("a1", .2), ("a2", .2), ("b1", .2), ("c1", .8), ("t1", .5), ("t2", .9))}
        result = prediction_rows(rows, features)
        self.assertEqual([row["id"] for row in result], ["t1", "t2", "t3"])
        self.assertAlmostEqual(result[0]["predictions"]["pronunciation_accuracy"], 60)
        self.assertIsNone(result[0]["predictions"]["overall"])
        self.assertEqual(result[0]["labels"]["pronunciation_accuracy"], 1)
        self.assertIsNone(result[1]["predictions"]["pronunciation_accuracy"])
        self.assertIsNone(result[2]["predictions"]["pronunciation_accuracy"])

    def test_ineligible_coefficients_do_not_produce_predictions(self):
        rows = [_recording("a1", "A", "train", 90),
                _recording("b1", "B", "train", 10),
                _recording("t1", "C", "holdout", 60)]
        features = {key: {"phone_agreement": value} for key, value in (
            ("a1", .2), ("b1", .8), ("t1", .5))}
        self.assertIsNone(prediction_rows(rows, features)[0]["predictions"]["pronunciation_accuracy"])
