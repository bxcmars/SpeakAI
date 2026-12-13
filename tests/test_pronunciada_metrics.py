import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.pronunciation import pronunciada_metrics as metrics


def _row(key, label, prediction, *, split="test", speaker=None, **metadata):
    return {"id": key, "speaker": speaker or key, "split": split,
            "labels": {"overall": label}, "predictions": {"overall": prediction}, **metadata}


class PronunciadaMetricsTests(unittest.TestCase):
    def test_tied_ranks_and_undefined_constant_correlations(self):
        rows = [_row("one", 10, 5), _row("two", 10, 10), _row("three", 20, 10), _row("four", 30, 20)]
        summary = metrics.build_report(rows)["splits"]["test"]["axes"]["overall"]["utterance"]
        self.assertAlmostEqual(summary["pcc"], 0.899228803025897)
        self.assertAlmostEqual(summary["srcc"], 5 / 6)
        self.assertAlmostEqual(summary["mae"], 6.25)
        self.assertAlmostEqual(summary["rmse"], 7.5)
        constant = metrics.build_report([_row("one", 10, 20), _row("two", 30, 20)])
        summary = constant["splits"]["test"]["axes"]["overall"]["utterance"]
        self.assertIsNone(summary["pcc"])
        self.assertIsNone(summary["srcc"])

    def test_score_coverage_counts_predictions_even_when_an_axis_lacks_their_labels(self):
        rows = [_row("one", 40, 50), _row("two", None, 99), _row("three", 30, None, reason="no_evidence")]
        rows[1]["labels"]["fluency"] = 100
        rows[2]["predictions"]["fluency"] = 30
        axes = metrics.build_report(rows)["splits"]["test"]["axes"]
        self.assertEqual(axes["overall"]["predicted"], 2)
        self.assertEqual(axes["overall"]["matched"], 1)
        self.assertAlmostEqual(axes["overall"]["coverage"], 2 / 3)
        self.assertEqual(axes["overall"]["abstentions"], {"no_evidence": 1})
        self.assertEqual(axes["overall"]["utterance"]["mae"], 10)
        self.assertEqual(axes["fluency"]["predicted"], 1)
        self.assertEqual(axes["fluency"]["matched"], 0)
        self.assertIsNone(axes["fluency"]["utterance"]["mae"])

    def test_training_mean_uses_unscored_training_labels_and_exact_test_pairs(self):
        rows = [_row("train1", 10, None, speaker="train-a", split="train"),
                _row("train2", 10, 60, speaker="train-a", split="train"),
                _row("train3", 70, None, speaker="train-b", split="train"),
                _row("test1", 0, 10, speaker="test-a"),
                _row("test2", 80, 80, speaker="test-a"),
                _row("test3", 80, 60, speaker="test-b"),
                _row("test4", 100, None, speaker="test-b")]
        report = metrics.build_report(rows)
        prior = report["training_priors"]["overall"]
        self.assertEqual((prior["utterance_mean"], prior["speaker_mean"]), (30, 40))
        results = report["splits"]["test"]["axes"]["overall"]
        self.assertEqual(results["utterance"]["mae"], 10)
        self.assertAlmostEqual(results["utterance"]["mean_prior_mae"], 130 / 3)
        self.assertAlmostEqual(results["utterance"]["relative_mae_improvement"], 10 / 13)
        self.assertEqual(results["speaker_weighted"]["mae"], 12.5)
        self.assertEqual(results["speaker_weighted"]["mean_prior_mae"], 40)
        self.assertEqual(results["speaker_weighted"]["worst_speaker_mae"], 20)
        by_speaker = report["splits"]["test"]["speaker_errors"]["overall"]
        self.assertEqual((by_speaker["test-a"]["matched"], by_speaker["test-a"]["mae"]), (2, 5))
        self.assertEqual((by_speaker["test-b"]["matched"], by_speaker["test-b"]["mae"]), (1, 20))

    def test_fixed_score_length_quality_and_official_age_strata_include_abstentions(self):
        rows = [_row("one", 1, 2, speaker="adult", word_count=4, audio_quality="clear"),
                _row("two", 3, None, speaker="minor", word_count=5, audio_quality="clipped"),
                _row("three", None, 4, age_group="children", word_count=9, audio_quality="clipped"),
                _row("four", 4, 1, word_count=13)]
        report = metrics.build_report(rows, score_range=(0, 4), speaker_ages={"adult": 18, "minor": 17})
        strata = report["splits"]["test"]["axes"]["overall"]["strata"]
        self.assertEqual(strata["age_group"]["adult"]["utterance"]["mae"], 1)
        self.assertEqual(strata["age_group"]["child"]["speakers"], 2)
        self.assertEqual(strata["age_group"]["child"]["coverage"], .5)
        self.assertEqual(strata["age_group"]["unknown"]["recordings"], 1)
        self.assertEqual(strata["score"]["3-4"]["matched"], 1)
        self.assertEqual(strata["score"]["unlabeled"]["predicted"], 1)
        self.assertEqual(strata["length"]["5-8"]["predicted"], 0)
        self.assertEqual(strata["length"]["13+"]["matched"], 1)
        self.assertEqual(strata["audio_quality"]["clipped"]["labeled"], 1)

    def test_previous_metrics_are_recomputed_only_on_available_exact_test_pairs(self):
        rows = [_row("train", 30, 30, split="train"), _row("one", 10, 8), _row("two", 30, 30),
                _row("three", None, 40), _row("four", 40, None), _row("five", 90, 10)]
        previous = {key: {"overall": value} for key, value in
                    (("train", 10), ("one", 20), ("two", 10), ("three", 40), ("four", 40), ("other-corpus", 80))}
        comparison = metrics.build_report(rows, old_predictions=previous)["previous_comparison"]
        axis = comparison["axes"]["overall"]
        self.assertEqual(axis["matched"], 2)
        self.assertEqual(axis["current"]["utterance"]["mae"], 1)
        self.assertEqual(axis["previous"]["utterance"]["mae"], 15)
        self.assertAlmostEqual(axis["current"]["utterance"]["pcc"], 1)
        self.assertAlmostEqual(axis["previous"]["utterance"]["pcc"], -1)
        self.assertEqual(metrics.build_report(rows)["previous_comparison"]["status"], "unavailable")
        disjoint = metrics.build_report(rows, old_predictions={"different": {"overall": 12}})["previous_comparison"]
        self.assertEqual(disjoint["status"], "unavailable")
        self.assertEqual(disjoint["axes"]["overall"]["matched"], 0)

    def test_phone_error_counts_only_aligned_canonical_targets_with_both_decisions(self):
        phones = [{"reference": "AA", "candidate": "AA", "error": True, "predicted_error": True},
                  {"reference": "AA", "candidate": "AA", "error": True, "predicted_error": False},
                  {"reference": "S", "candidate": "S", "error": False, "predicted_error": True},
                  {"reference": "T", "candidate": "T", "error": False, "predicted_error": False},
                  {"reference": "B", "candidate": "P", "error": True, "predicted_error": True},
                  {"reference": "B", "candidate": "B", "error": True, "predicted_error": None},
                  {"reference": "F", "error": True}]
        report = metrics.build_report([_row("one", None, None, phones=phones), _row("two", 30, None)])
        summary = report["splits"]["test"]["phone_errors"]
        self.assertEqual(summary["recordings_with_phone_rows"], 1)
        self.assertEqual(summary["reference_phones"], 7)
        self.assertEqual(summary["canonical_matches"], 5)
        self.assertEqual(summary["evaluated_pairs"], 4)
        self.assertEqual(summary["counts"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        self.assertEqual((summary["precision"], summary["recall"], summary["f1"]), (.5, .5, .5))
        self.assertEqual(report["splits"]["train"]["phone_errors"]["status"], "unavailable")

    def test_missing_phone_error_positives_produce_undefined_rates(self):
        report = metrics.build_report([_row("one", 50, 50, phones=[
            {"reference": "F", "candidate": "F", "error": False, "predicted_error": False}])])
        summary = report["splits"]["test"]["phone_errors"]
        self.assertEqual(summary["evaluated_pairs"], 1)
        self.assertIsNone(summary["precision"])
        self.assertIsNone(summary["recall"])
        self.assertIsNone(summary["f1"])

    def test_word_accuracy_pools_reference_positions_and_stress_uses_its_own_pairs(self):
        rows = [_row("one", 40, 50, word_pairs=[{"label": 0, "prediction": 30,
                                                "stress_label": 100, "stress_prediction": 50}]),
                _row("two", 50, 50, word_pairs=[{"label": 10, "prediction": 10},
                                                {"labels": {"word_accuracy": 20}, "predictions": {"word_accuracy": 20}},
                                                {"label": 30, "prediction": 30}, {"prediction": 50}, {"label": 60}])]
        report = metrics.build_report(rows)["splits"]["test"]["unit_metrics"]["words"]
        self.assertEqual(report["reference_units"], 6)
        self.assertEqual(report["recordings_with_reference_units"], 2)
        accuracy = report["axes"]["word_accuracy"]
        self.assertEqual((accuracy["labeled"], accuracy["predicted"], accuracy["matched"]), (5, 5, 4))
        self.assertAlmostEqual(accuracy["coverage"], 5 / 6)
        self.assertEqual(accuracy["pooled"]["mae"], 7.5)
        self.assertEqual(accuracy["pooled"]["rmse"], 15)
        self.assertEqual(accuracy["speaker_weighted"]["mae"], 15)
        stress = report["axes"]["word_stress"]
        self.assertEqual(stress["matched"], 1)
        self.assertEqual(stress["pooled"]["mae"], 50)

    def test_phone_score_coverage_counts_unmatched_and_abstained_reference_positions(self):
        phones = [{"reference": "F", "candidate": "F", "label": 80, "prediction": 60},
                  {"reference": "L", "candidate": "R", "label": 20, "prediction": 100},
                  {"reference": "OW", "candidate": "OW", "prediction": 40},
                  {"reference": "T", "label": 40}]
        report = metrics.build_report([_row("one", 40, 50, phones=phones)])
        summary = report["splits"]["test"]["unit_metrics"]["phones"]["axes"]["phone_accuracy"]
        self.assertEqual(summary["reference_units"], 4)
        self.assertEqual((summary["labeled"], summary["predicted"], summary["matched"]), (3, 2, 1))
        self.assertEqual(summary["coverage"], .5)
        self.assertEqual(summary["pooled"]["mae"], 20)

    def test_resources_include_abstentions_and_report_sample_counts(self):
        rows = [_row("one", 40, 50, elapsed_seconds=1, duration_seconds=2, rss_bytes=20),
                _row("two", 60, None, elapsed_seconds=3, duration_seconds=2, cpu_seconds=2, rss_bytes=30,
                     peak_rss_bytes=45, model_load_seconds=.6),
                _row("three", 60, None)]
        report = metrics.build_report(rows, device="CPU")
        self.assertEqual(report["device"], "CPU")
        data = report["splits"]["test"]["resources"]
        self.assertEqual(data["elapsed_seconds"]["observations"], 2)
        self.assertEqual(data["elapsed_seconds"]["p50"], 2)
        self.assertAlmostEqual(data["elapsed_seconds"]["p95"], 2.9)
        self.assertEqual(data["real_time_factor"]["p50"], 1)
        self.assertEqual(data["cpu_seconds"]["observations"], 1)
        self.assertEqual(data["rss_bytes"]["max"], 30)
        self.assertEqual(data["peak_rss_bytes"]["max"], 45)
        self.assertEqual(data["model_load_seconds"]["p50"], .6)

    def test_rejects_duplicate_ids_leaked_speakers_and_nonfinite_predictions(self):
        invalid = ((_row("one", 40, 50), _row("one", 40, 50)),
                   (_row("one", 40, 50, split="train", speaker="x"), _row("two", 40, 50, speaker="x")),
                   (_row("one", 40, float("nan")),))
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                metrics.build_report(rows)

    def test_cli_reads_jsonl_and_spk2age_and_preserves_previous_output(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = directory / "rows.jsonl"
            old = directory / "old.jsonl"
            ages = directory / "spk2age"
            output = directory / "report.json"
            rows.write_text(json.dumps(_row("record", 45, 50, speaker="anon")) + "\n", encoding="utf-8")
            old.write_text('{"id":"record","predictions":{"overall":40}}\n', encoding="utf-8")
            ages.write_text("anon 16\n", encoding="utf-8")
            command = [str(rows), "--previous", str(old), "--spk2age", str(ages), "--output", str(output)]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(metrics.main(command), 0)
                saved = output.read_bytes()
                self.assertEqual(metrics.main(command), 1)
            self.assertEqual(output.read_bytes(), saved)
            report = json.loads(saved)
            self.assertEqual(report["previous_comparison"]["axes"]["overall"]["matched"], 1)
            self.assertEqual(report["splits"]["test"]["axes"]["overall"]["strata"]["age_group"]["child"]["predicted"], 1)
