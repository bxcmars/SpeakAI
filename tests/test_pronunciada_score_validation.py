import unittest

from experiments.pronunciation import pronunciada_score_validation as validation


AXIS = "pronunciation_accuracy"


def _example(identifier, speaker, split, label, prediction, **metadata):
    source = {"id": identifier, "speaker": speaker, "split": "holdout" if split == "test" else split,
              "source": "human", "ratings": [{AXIS: label - 2}, {AXIS: label + 2}], "raw": {}}
    receipt = {"id": identifier, "speaker": speaker, "split": split, "labels": {AXIS: label},
               "predictions": {AXIS: prediction}, "duration_seconds": 2.0, "word_count": 5,
               "timings_valid": True, "phones": [], **metadata}
    return source, receipt


def _example_training():
    return [_example(f"train-{index}", f"train-speaker-{index // 3}", "train", 70 + index % 3 * 5,
                     60 + index % 3 * 5) for index in range(24)]


def _study(training, testing):
    return validation.study([source for source, _ in training + testing],
                            [receipt for _, receipt in training], [receipt for _, receipt in testing])


class PronunciadaScoreValidationTests(unittest.TestCase):
    def test_speaker_folds_and_fit_do_not_depend_on_test_labels(self):
        training = _example_training()
        first = [_example("test-1", "tester", "test", 75, 65), _example("test-2", "tester", "test", 80, 70)]
        second = [_example("test-1", "tester", "test", 45, 65), _example("test-2", "tester", "test", 25, 70)]
        audit = _study(training, first)
        modified = _study(training, second)
        self.assertEqual(audit["split"]["counts"], {"fit": {"recordings": 18, "speakers": 6},
                                                  "development": {"recordings": 6, "speakers": 2},
                                                  "same_set_test": {"recordings": 2, "speakers": 1}})
        original_axis = audit["axes"][AXIS]
        modified_axis = modified["axes"][AXIS]
        self.assertEqual(original_axis["frozen_transform"], modified_axis["frozen_transform"])
        self.assertEqual(original_axis["frozen_transform"], {"method": "median_offset", "intercept": 10.,
                         "slope": 1., "native_support": [60., 70.], "output_range": [0, 100]})
        self.assertEqual(original_axis["same_set_test"]["selected"]["mae"], 0.)
        self.assertEqual(modified_axis["same_set_test"]["selected"]["mae"], 42.5)
        self.assertFalse(audit["formal_score_release_evidence"])

    def test_support_and_timing_guards_use_the_same_benchmark_rows(self):
        testing = [_example("first", "tester", "test", 75, 60),
                   _example("second", "tester", "test", 80, 55),
                   _example("third", "tester", "test", 85, 63, timings_valid=False),
                   _example("fourth", "tester", "test", 85, 63, duration_seconds=16.0)]
        axis = _study(_example_training(), testing)["axes"][AXIS]
        coverage = axis["coverage"]["same_set_test"]
        self.assertEqual(coverage["paired_in_support"], 1)
        self.assertEqual(coverage["eligible_before_support"], 2)
        self.assertEqual(coverage["exclusions"], {"outside_sentence_size_limits": 1, "native_timings_invalid": 1,
                                                  "outside_frozen_score_support": 1})
        self.assertEqual(axis["same_set_test"]["native"]["mae"], 15.)
        self.assertEqual(axis["same_set_test"]["selected"]["mae"], 5.)
        self.assertEqual(axis["human_reliability"]["same_set_test"]["labeled_recordings"], 4)

    def test_rejects_split_leakage_and_cached_label_mismatch(self):
        training = _example_training()
        with self.assertRaisesRegex(ValueError, "test speaker also appears"):
            _study(training, [_example("test-1", "train-speaker-0", "test", 75, 65)])
        tested = _example("test-1", "tester", "test", 75, 65, labels={AXIS: 90})
        with self.assertRaisesRegex(ValueError, "Cached labels disagree"):
            _study(training, [tested])


if __name__ == "__main__":
    unittest.main()
