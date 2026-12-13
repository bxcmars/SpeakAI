import unittest
from unittest.mock import Mock

from server.pronunciada_product import public_assessment
from server.pronunciada_provider import IDENTITY
from server.pronunciada_shadow import POLICY, evaluate
from test_pronunciada_shadow import _report, _native


ATTEMPT = "a" * 32
TEXT = "We read one sentence for practice."


def _attempt(**extra):
    return {"attempt_id": ATTEMPT, "article_id": 2, "version_id": 3, "scope": "sentence",
            "duration_seconds": 5, "start_offset": 0, "end_offset": len(TEXT), **extra}


def _receipt(**extra):
    native = _native(TEXT.rstrip(".").split())
    native["scores"]["accuracy"] = .84
    return {"attempt_id": ATTEMPT, "article_id": 2, "version_id": 3, "status": "complete", "scope": "sentence",
            "policy": "pronunciada_shadow_evidence_v1", "mode": "shadow", "model": IDENTITY,
            "scoring": {"status": "eligible", "scores": {"pronunciation_accuracy": 84, "fluency": 81,
                       "completeness": 100, "overall": 90, "vowels": 89}},
            "raw": native | {"internal": "private"}, **extra}


class ProductAssessmentTests(unittest.TestCase):
    def test_single_sentence_first_read_keeps_its_identity_and_short_gates(self):
        words = TEXT.rstrip(".").split()
        first = _attempt(**_report(words, TEXT))
        first.pop("start_offset")
        first.pop("end_offset")
        provider = Mock()
        provider.score.return_value = {"model_load_seconds": 0, "probes": [
            {"raw": _native(words), "audio": {"rms_dbfs": -24}}]}
        receipt = _receipt(scope="article", policy=POLICY) | evaluate(provider, None, TEXT, first)
        result = public_assessment(first, TEXT, receipt)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["scope"], "short_sentence")
        self.assertEqual(result["origin"], "single_sentence_article")
        self.assertEqual(result["dimensions"]["pronunciation_accuracy"]["tier"], "reference")
        self.assertEqual(first["scope"], "article")
        self.assertNotIn("start_offset", first)
        for invalid in [dict(first, duration_seconds=16), dict(first, findings=[{"kind": "alignment_review"}]),
                        dict(first, version_id=4), dict(first, first_attempt_id="wrong")]:
            self.assertNotEqual(public_assessment(invalid, TEXT, receipt)["status"], "ready")
        for text in (TEXT + " Also.", "Hi.", TEXT + " " + TEXT):
            self.assertNotEqual(public_assessment(first, text, receipt)["status"], "ready")
        self.assertNotEqual(public_assessment(first, TEXT, _receipt(scope="article"))["status"], "ready")

    def test_preview_checks_scope_and_explicit_axis_policy(self):
        result = public_assessment(_attempt(), TEXT, _receipt())
        self.assertEqual(result["status"], "ready")
        axes = result["dimensions"]
        self.assertEqual(axes["pronunciation_accuracy"]["tier"], "reference")
        for key in ("overall", "completeness", "vowels", "fluency"):
            self.assertEqual(axes[key]["tier"], "unavailable")
            self.assertNotIn("score", axes[key])
        self.assertNotIn("raw", result)
        self.assertNotIn("calibration_id", result)
        self.assertFalse(any(axis["tier"] == "formal" for axis in axes.values()))

    def test_mismatched_attempt_model_and_content_withhold_numeric_values(self):
        for receipt in (_receipt(version_id=4), _receipt(model=IDENTITY | {"sha256": "wrong"}),
                        _receipt(scoring={"status": "withheld", "issues": ["reference_mismatch"], "scores": {"fluency": 93}})):
            result = public_assessment(_attempt(), TEXT, receipt)
            self.assertEqual(result["status"], "unavailable")
            self.assertFalse(any("score" in axis for axis in result["dimensions"].values()))

    def test_partial_sentence_never_inherits_short_scope_preview(self):
        result = public_assessment(_attempt(end_offset=len(TEXT)-2), TEXT, _receipt())
        self.assertEqual(result["reason"], "short_sentence_out_of_scope")

    def test_short_accuracy_outside_calibration_support_is_not_clamped(self):
        source = _receipt(scoring={"status": "eligible", "scores": {"pronunciation_accuracy": 98}})
        source["raw"]["scores"]["accuracy"] = .98
        result = public_assessment(_attempt(), TEXT, source)
        self.assertEqual(result["reason"], "outside_feature_range")
        self.assertNotIn("score", result["dimensions"]["pronunciation_accuracy"])

    def test_old_short_receipt_cannot_hide_omitted_words_or_different_parent(self):
        source = _receipt()
        source["raw"]["words"][1]["omitted"] = True
        result = public_assessment(_attempt(), TEXT, source)
        self.assertEqual(result["reason"], "insufficient_phone_evidence")
        result = public_assessment(_attempt(first_attempt_id="parent"), TEXT, _receipt(first_attempt_id="another"))
        self.assertEqual(result["reason"], "receipt_mismatch")

    def test_reference_requires_timings_compatible_with_the_benchmark(self):
        source = _receipt(raw={"words": [{"start": 0, "end": 1, "phones": [{"start": .7, "end": 1.3}]}]})
        result = public_assessment(_attempt(), TEXT, source)
        self.assertEqual(result["reason"], "insufficient_recording_evidence")

    def test_article_uses_new_aggregation_only_and_exposes_coverage_when_insufficient(self):
        reading = _attempt(scope="article")
        article = (TEXT + " ") * 6
        old = _receipt(scope="article", article={"scope": "article_experiment", "covered_words": 32, "target_words": 36})
        result = public_assessment(reading, article, old)
        self.assertEqual(result["reason"], "article_reanalysis_required")
        current = old | {"article": old["article"] | {"coverage_ratio": 32/36, "target_windows": 4, "scored_windows": 3,
                          "reference_candidates": {"pronunciation_accuracy": 83, "overall": 99}}}
        self.assertEqual(public_assessment(reading, article, current)["reason"], "article_reanalysis_required")
        current["policy"] = POLICY
        self.assertEqual(public_assessment(reading, TEXT, current)["reason"], "receipt_mismatch")
        self.assertEqual(public_assessment(reading, article, current)["reason"], "receipt_mismatch")
        words = TEXT.rstrip(".").split()
        reading.update(_report(words * 6, article), duration_seconds=60)
        provider = Mock()
        rows = [{"raw": _native(words, offset=.1), "audio": {"rms_dbfs": -25}} for _ in range(6)]
        provider.score.return_value = {"model_load_seconds": 0, "probes": rows}
        current = _receipt(scope="article", policy=POLICY) | evaluate(provider, None, article, reading)
        result = public_assessment(reading, article, current)
        self.assertEqual(result["dimensions"]["pronunciation_accuracy"], {"tier": "reference", "score": 82})
        self.assertEqual(result["dimensions"]["overall"]["tier"], "unavailable")
        current["article"]["reference_candidates"]["pronunciation_accuracy"] = 100
        self.assertEqual(public_assessment(reading, article, current)["reason"], "receipt_mismatch")
        rows[:4] = [{"error": "missing"}] * 4
        current = _receipt(scope="article", policy=POLICY) | evaluate(provider, None, article, reading)
        result = public_assessment(reading, article, current)
        self.assertEqual(result["reason"], "insufficient_article_coverage")
        self.assertEqual(result["coverage"]["covered_words"], 12)
        reading["word_timings"] = []
        current = _receipt(scope="article", policy=POLICY, raw=None) | evaluate(provider, None, article, reading)
        skipped = public_assessment(reading, article, current)
        self.assertEqual(skipped["coverage"], {"covered_words": 0, "target_words": 36})

    def test_corrupt_and_missing_receipts_never_expose_candidate_data(self):
        self.assertEqual(public_assessment(_attempt(), TEXT, None)["reason"], "no_receipt")
        self.assertEqual(public_assessment(_attempt(), TEXT, "invalid")["reason"], "receipt_mismatch")
        self.assertEqual(public_assessment(_attempt(), TEXT, _receipt(policy=[]))["reason"], "receipt_mismatch")
        invalid_times = [{"start": True, "end": True}, {"start": .2, "end": 1, "phones": 4},
                         {"start": .2, "end": 10**500}]
        for words in invalid_times:
            result = public_assessment(_attempt(), TEXT, _receipt(raw={"words": [words]}))
            self.assertEqual(result["reason"], "insufficient_recording_evidence")
        invalid_score = _receipt(scoring={"status": "eligible", "scores": {"pronunciation_accuracy": 10**500}})
        self.assertEqual(public_assessment(_attempt(), TEXT, invalid_score)["reason"], "insufficient_recording_evidence")
        self.assertEqual(public_assessment(_attempt(), TEXT, _receipt(status="queued"))["status"], "pending")
