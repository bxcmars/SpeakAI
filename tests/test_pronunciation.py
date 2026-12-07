from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from server.asr import RATE
from server.pronunciation import (
    PronunciationAnalyzer, _HuBERT, _Window, _decode, _evidence, _windows, unavailable,
)
from server.pronunciation_calibration import CalibrationError, calibrated_scores, fit_calibration


class PronunciationEvidenceTests(unittest.TestCase):
    def test_dictionary_preserves_both_weighted_and_unweighted_phone_sequences(self):
        labels = {label: index for index, label in enumerate("EY T ER N UW AE V EH R D [PAD]".split())}
        config = {"pad_token_id": labels["[PAD]"], "vocab_size": len(labels),
                  "conv_kernel": [10, 3, 3, 3, 3, 2, 2], "conv_stride": [5, 2, 2, 2, 2, 2, 2]}
        vocab, extra, configuration, preprocessing = [Mock(read_text=Mock(return_value=json.dumps(value))) for value
                                                      in (labels, {}, config, {"sampling_rate": RATE, "do_normalize": True})]
        dictionary = Mock(open=Mock(return_value=StringIO(
            "a'ternoon\tEY1 T ER0 N UW1 N\n've\tV\nvan\t0.99\t0.15\t1.18\t0.96\tV AE1 N\n"
            "read\t9.9e-1\t0.23\t0.67\t1.05\tR EH1 D\nvan\tV AE2 N\n"
        )))
        with patch("onnxruntime.InferenceSession") as session:
            session.return_value.get_inputs.return_value = [Mock(type="tensor(float)")]
            parsed = _HuBERT((Path("unused.onnx"), vocab, extra, configuration, preprocessing, dictionary), {}).dictionary
        self.assertEqual(parsed["a'ternoon"], [("EY", "T", "ER", "N", "UW", "N")])
        self.assertEqual(parsed["'ve"], [("V",)])
        self.assertEqual(parsed["van"], [("V", "AE", "N"), ("V", "AE", "N")])
        self.assertEqual(parsed["read"], [("R", "EH", "D")])

    def test_word_windows_check_reference_offsets_and_timeline(self):
        first = {"word_id": 3, "text": "van", "start_offset": 5, "end_offset": 8,
                 "start_seconds": 0.65, "end_seconds": 0.9}
        second = {"word_id": 4, "text": "can", "start_offset": 5, "end_offset": 8,
                  "start_seconds": 0.92, "end_seconds": 1}
        late = dict(first, word_id=5, start_seconds=1.2, end_seconds=3)
        duplicate = dict(first, word_id=6, start_seconds=0.70, end_seconds=0.85)
        self.assertEqual(_windows([first, second, late, duplicate], "This van", RATE), [
            _Window(3, "van", 5, 8, 10400, 14400),
        ])

    def test_unforced_model_prediction_keeps_original_audio_coordinates(self):
        window = _Window(3, "van", 5, 8, RATE, RATE + 960)
        labels = ("AE", "N", "V", "W", "[PAD]")
        probabilities = np.array([
            [.01, .01, .04, .92, .02],
            [.93, .01, .01, .02, .03],
            [.01, .96, .01, .01, .01],
        ])
        samples = np.full(RATE + 1280, 0.03, dtype=np.float32)
        observations, ignored = _decode(probabilities, labels, [16000, 16320, 16640], 320, samples)
        evidence, metrics = _evidence(window, (("V", "AE", "N"),), observations, ignored, len(samples))
        first = evidence[0]
        self.assertEqual((first["expected_phone"], first["observed_phone"]), ("V", "W"))
        self.assertEqual((first["start_seconds"], first["end_seconds"]), (1, 1.02))
        self.assertEqual(first["context"]["end_sample"], len(samples))
        self.assertEqual(first["quality"], "candidate")
        self.assertEqual(metrics["matches"], 2)

    def test_silent_peak_and_ctc_blank_cannot_create_phone_evidence(self):
        probabilities = np.array([[.90, .03, .07], [.01, .02, .97], [.01, .97, .02]])
        samples = np.zeros(960, dtype=np.float32)
        samples[640:] = 0.03
        observations, ignored = _decode(probabilities, ("V", "N", "[PAD]"), [0, 320, 640], 320, samples)
        window = _Window(3, "van", 5, 8, 0, len(samples))
        evidence, _ = _evidence(window, (("V", "N"),), observations, ignored, len(samples))
        self.assertEqual([phone["observed_phone"] for phone in evidence], ["N"])

    def test_ctc_control_tokens_do_not_become_phone_candidates(self):
        labels = ("<s>", "N", "</s>", "[UNK]", "[PAD]")
        probabilities = np.full((5, 5), .01)
        np.fill_diagonal(probabilities, .96)
        observations, ignored = _decode(probabilities, labels, [0, 320, 640, 960, 1280], 320,
                                        np.full(1600, .03))
        self.assertEqual([entry.phone for entry in observations], ["N"])
        self.assertEqual(ignored, 3)

    def test_equally_good_lexicon_variants_expose_a_shared_mapping_only(self):
        probabilities = np.array([[.96, .01, .01, .01, .01]])
        samples = np.full(320, .03)
        observations, ignored = _decode(probabilities, ("W", "R", "Y", "S", "[PAD]"), [0], 320, samples)
        evidence, metrics = _evidence(
            _Window(4, "word", 0, 4, 0, 320), (("R",), ("Y",)), observations, ignored, 320,
        )
        self.assertEqual(evidence, [])
        self.assertEqual(metrics["matched_target_positions"], 0)

    def test_unavailable_never_returns_a_numeric_score(self):
        report = unavailable("model_unavailable")
        self.assertEqual((report["status"], report["scores"], report["phones"]), ("unavailable", None, []))
        self.assertEqual(report["score_status"], "unavailable")
        analyzer = PronunciationAnalyzer(Path("does-not-exist-for-pronunciation-test"))
        self.assertEqual(analyzer.analyze(Path("no.wav"), {"word_timings": []}, "Words")["scores"], None)


class CalibrationTests(unittest.TestCase):
    def examples(self):
        # A synthetic calibration fixture verifies protocol and validation logic only.
        rows = []
        for speaker in range(12):
            for trial in range(6):
                agreement = 0.35 + trial / 10
                rows.append({
                    "speaker": f"speaker-{speaker}", "split": "train" if speaker < 8 else "holdout",
                    "features": {"phone_agreement": agreement, "phone_rate": .25 + (speaker % 4) / 12,
                                 "pause_share": .02 + (trial ** 2) / 150},
                    "ratings": [{"rater": "first", "pronunciation_accuracy": 20 + 60 * agreement},
                                {"rater": "second", "pronunciation_accuracy": 22 + 60 * agreement}],
                })
        return rows

    def test_validated_accuracy_requires_separate_labels_for_overall_and_abilities(self):
        pipeline_id = "1" * 64
        calibration = fit_calibration(self.examples(), pipeline_id, "2" * 64)
        metrics = {"phone_agreement": .65, "phone_rate": .5, "pause_share": .1}
        scores = calibrated_scores(calibration, pipeline_id, metrics)
        self.assertAlmostEqual(scores["pronunciation_accuracy"], 60.0)
        self.assertIsNone(scores["overall"])
        self.assertEqual(scores["dimensions"], {})
        self.assertEqual(len(scores["calibration_id"]), 64)
        self.assertEqual(scores["calibration_id"], calibrated_scores(calibration, pipeline_id, metrics)["calibration_id"])
        self.assertIsNone(calibrated_scores(calibration, "3" * 64, metrics))
        self.assertIsNone(calibrated_scores(calibration, pipeline_id, {"phone_agreement": .99}))
        calibration["models"]["pronunciation_accuracy"]["validation"]["mae"] = 60
        self.assertIsNone(calibrated_scores(calibration, pipeline_id, metrics))

    def test_overall_uses_its_own_calibration_and_requires_measured_timing_features(self):
        rows = self.examples()
        for row in rows:
            current = row["features"]
            target = 11 + 65 * current["phone_agreement"] + current["phone_rate"] * 9 - current["pause_share"] * 8
            for rating in row["ratings"]:
                rating["overall"] = target
        pipeline_id = "1" * 64
        calibration = fit_calibration(rows, pipeline_id, "2" * 64)
        scores = calibrated_scores(calibration, pipeline_id, {"phone_agreement": .65, "phone_rate": .4, "pause_share": .11})
        self.assertAlmostEqual(scores["overall"], 56.0)
        self.assertAlmostEqual(scores["pronunciation_accuracy"], 60.0)
        self.assertIsNone(calibrated_scores(calibration, pipeline_id, {"phone_agreement": .65})["overall"])

    def test_speaker_overlap_blocks_calibration_even_when_the_metrics_fit(self):
        rows = self.examples()
        rows[-1]["speaker"] = rows[0]["speaker"]
        with self.assertRaisesRegex(CalibrationError, "speaker"):
            fit_calibration(rows, "1" * 64, "2" * 64)

    def test_calibration_signature_changes_with_the_pause_threshold(self):
        analyzer = PronunciationAnalyzer(Path("does-not-exist-for-pronunciation-test"))
        pipeline_ids = set()
        for threshold in (.35, .40):
            result = {"coverage": {"target_words": 0}, "model": {"signature": "abcdef", "onnxruntime": "1"}}
            analyzer._measure_scores(result, {"target_phones": 0, "matched_target_positions": 0}, {
                "pause_analysis": {"basis": "silero_vad_v6", "minimum_seconds": threshold},
            }, RATE)
            pipeline_ids.add(result["calibration_pipeline"])
        self.assertEqual(len(pipeline_ids), 2)


if __name__ == "__main__":
    unittest.main()
