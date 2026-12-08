import unittest

from experiments.pronunciation.pronunciada_eval import evaluation_row, unique_matches


class PronunciadaEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "id": "test-1", "speaker": "speaker-1", "split": "test", "reference": "CAT",
            "ratings": [{"rater": "A", "pronunciation_accuracy": 80, "overall": 70},
                        {"rater": "B", "pronunciation_accuracy": 70, "overall": 70}],
            "raw": {"fluency": [6, 8], "prosodic": [5, 7], "completeness": [.8, 1],
                    "words": [{"text": "CAT", "accuracy": [7] * 5, "stress": [10, 5, 10, 10, 10],
                               "ref-phones": "K AE1 T",
                               "phones": ["K (AE1) [IH0] T", "K (AE1) T", "K {AE1} T",
                                          "K (AE1) T", "K AE1 T"]}]},
        }
        self.native = {
            "prob": .21, "scores": {"accuracy": .7, "total": .66, "fluency": .8, "prosodic": .5},
            "completeness": .9, "audio": {"retry_recommended": False, "snr_db": 22},
            "words": [{"text": "cat", "prob": .18, "score": .68, "stress_prob": .9,
                       "phones": [{"ipa": "k", "score": .8, "prob": .72},
                                  {"ipa": "æ", "score": .4, "prob": .43},
                                  {"ipa": "t", "score": .9, "prob": .9}]}],
        }

    def test_native_ratings_are_scaled_independently_from_acceptability(self):
        row = evaluation_row(self.source, self.native)
        self.assertEqual(row["labels"]["pronunciation_accuracy"], 75)
        self.assertEqual(row["predictions"]["pronunciation_accuracy"], 70)
        self.assertEqual(row["predictions"]["overall"], 66)
        self.assertEqual(row["predictions"]["completeness"], 90)
        self.assertEqual(row["word_pairs"][0]["prediction"], 68)
        self.assertEqual(row["word_pairs"][0]["stress_label"], 80)
        self.assertEqual(row["word_pairs"][0]["stress_prediction"], 90)

    def test_phone_labels_keep_reference_positions_and_majority_error(self):
        row = evaluation_row(self.source, self.native)
        self.assertEqual([phone["reference"] for phone in row["phones"]], ["K", "AE", "T"])
        self.assertEqual([phone["label"] for phone in row["phones"]], [100, 30, 100])
        self.assertTrue(row["phones"][1]["error"])
        self.assertTrue(row["phones"][1]["predicted_error"])
        self.assertEqual(row["predictions"]["vowels"], 40)
        self.assertEqual(row["predictions"]["consonants"], 85)

    def test_unmatched_phones_are_kept_without_imputing_a_category(self):
        self.native["words"][0]["phones"].pop()
        row = evaluation_row(self.source, self.native)
        self.assertEqual(len(row["phones"]), 3)
        self.assertIsNone(row["phones"][2]["prediction"])
        self.assertNotIn("consonants", row["predictions"])
        self.assertEqual(row["predictions"]["vowels"], 40)

    def test_quality_retry_withholds_predictions_but_preserves_model_output(self):
        self.native["audio"]["retry_recommended"] = True
        self.native["audio"]["issues"] = ["too_noisy"]
        row = evaluation_row(self.source, self.native)
        self.assertFalse(row["predictions"])
        self.assertEqual(row["raw_predictions"]["pronunciation_accuracy"], 70)
        self.assertEqual(row["reason"], "native_retry_recommended")
        self.assertTrue(all(phone["prediction"] is None for phone in row["phones"]))

    def test_repeated_reference_does_not_create_a_unique_token_pair(self):
        self.assertEqual(unique_matches(["a", "a", "b"], ["a", "b"]), {2: 1})


if __name__ == "__main__":
    unittest.main()
