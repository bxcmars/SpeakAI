import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from experiments.pronunciation import calibrate_app_scores as runner
from server.asr import Transcription


def _recording(directory, index, speaker=None, split="train", *, exists=True, accuracy=70, reference=None):
    name = f"sample-{index}"
    if exists:
        with wave.open(str(directory / f"{name}.wav"), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(index.to_bytes(2, "little") * 1600)
    return {"id": name, "speaker": speaker or name, "split": split, "source": "human", "wav": f"{name}.wav",
            "reference": reference or "These careful readers have a short recording.",
            "ratings": [{"rater": "A", "pronunciation_accuracy": accuracy},
                        {"rater": "B", "pronunciation_accuracy": accuracy + 5}]}


def _manifest(directory, rows):
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"rubric_version": "reading_rubric_0_100_v1", "score_scope": "short_sentence",
                                    "dataset": "speechocean762", "recordings": rows}), encoding="utf-8")
    return manifest


class _Analyzer:
    def __init__(self, local):
        pass

    def analyze(self, wav, report, reference):
        if report.get("scope") != "sentence" or report.get("end_offset") != len(reference):
            raise AssertionError("short utterance needs production sentence scope and offsets")
        agreement = .1 + .2 * (int(wav.stem.split("-")[-1]) % 5)
        return {"status": "evidence", "reason": "acoustic_candidates", "score_reason": "calibration_required",
                "coverage": {"target_words": 7, "timed_words": 6, "dictionary_words": 6,
                             "words_with_evidence": 5, "paired_phones": 18, "target_phones": 24},
                "calibration_pipeline": "a" * 64, "calibration_features": {"phone_agreement": agreement},
                "score_exclusions": []}


def _run(directory, manifest, *options):
    stdout, stderr = io.StringIO(), io.StringIO()
    with (patch.object(runner, "PronunciationAnalyzer", _Analyzer),
          patch.dict("os.environ", {"SPEAKAI_ASR_ENGINE": "faster-whisper"}),
          patch("server.parakeet.ParakeetAsr.transcribe") as transcribe,
          patch("experiments.pronunciation.calibrate_app_scores.analyze_pauses", return_value={}),
          redirect_stdout(stdout), redirect_stderr(stderr)):
        transcribe.return_value = Transcription("", (), {"engine": "test"})
        code = runner.main([str(manifest), "--local", str(directory), *options])
    return code, stdout.getvalue(), stderr.getvalue()


class ScoreCalibrationRunnerTests(unittest.TestCase):
    def test_pilot_never_opens_holdout_audio_and_counts_acoustic_coverage(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = [_recording(directory, i) for i in range(1, 4)]
            rows.append(_recording(directory, 4, split="holdout", exists=False))
            audit_file = directory / "pilot.json"
            code, _, stderr = _run(directory, _manifest(directory, rows), "--pilot", "2", "--audit", str(audit_file))
            self.assertEqual(code, 0, stderr)
            audit = json.loads(audit_file.read_text(encoding="utf-8"))
            train = audit["splits"]["train"]
            self.assertEqual(train["speakers"], 2)
            self.assertEqual(train["recordings"], 2)
            self.assertEqual(train["coverage"]["timed_words"], 12)
            self.assertEqual(train["coverage"]["dictionary_words"], 12)
            self.assertEqual(train["coverage"]["paired_phones"], 36)
            self.assertEqual(train["recordings_with_evidence"], 2)
            self.assertNotIn("holdout", audit["splits"])
            self.assertFalse((directory / "data/pronunciation/short-sentence-calibration.json").exists())

    def test_pilot_samples_distinct_speakers_in_a_stable_order(self):
        rows = [_recording(Path(), i, f"speaker-{i % 4}", exists=False, accuracy=20 + (i % 7) * 10,
                           reference="Practice reading this short sample aloud." if i % 3 else "Read this aloud.")
                for i in range(1, 17)]
        selected = runner._pilot_rows(rows, 4)
        self.assertEqual(len({row["speaker"] for row in selected}), 4)
        self.assertEqual(selected, runner._pilot_rows(list(reversed(rows)), 4))

    def test_full_evaluation_keeps_an_audit_when_no_axis_qualifies(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = [_recording(directory, 1), _recording(directory, 2, split="holdout", accuracy=40)]
            audit_file = directory / "audit.json"
            code, _, stderr = _run(directory, _manifest(directory, rows), "--audit", str(audit_file))
            self.assertEqual(code, 1, stderr)
            audit = json.loads(audit_file.read_text(encoding="utf-8"))
            self.assertEqual(audit["splits"]["holdout"]["recordings"], 1)
            accuracy = audit["axes"]["pronunciation_accuracy"]
            self.assertIn("too_few_recordings", accuracy["gate_failures"]["train"])
            self.assertEqual(accuracy["holdout"]["mean_rater_gap"], 5)
            self.assertIsNone(accuracy["holdout"]["mae"])
            vowels = audit["axes"]["vowels"]
            self.assertEqual(vowels["train"]["exclusions"], {"missing_independent_ratings": 1})
            self.assertIsNone(vowels["holdout"]["rating_span"])
            self.assertFalse((directory / "data/pronunciation/short-sentence-calibration.json").exists())

    def test_validated_short_accuracy_uses_its_own_path_and_preserves_previous_result(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = [_recording(directory, i, f"speaker-{(i - 1) // 5}", "train" if i <= 40 else "holdout",
                               accuracy=20 + 15 * (i % 5)) for i in range(1, 61)]
            manifest = _manifest(directory, rows)
            code, _, stderr = _run(directory, manifest)
            self.assertEqual(code, 0, stderr)
            output = directory / "data/pronunciation/short-sentence-calibration.json"
            previous = output.read_bytes()
            score = json.loads(previous)
            self.assertEqual(score["scope"], "short_sentence")
            self.assertEqual(set(score["models"]), {"pronunciation_accuracy"})
            self.assertEqual(score["models"]["pronunciation_accuracy"]["validation"]["mae"], 0)
            self.assertFalse(output.with_name("score-calibration.json").exists())
            code, _, stderr = _run(directory, manifest, "--audit", str(directory / "repeat-audit.json"))
            self.assertEqual(code, 1, stderr)
            self.assertEqual(output.read_bytes(), previous)
            self.assertTrue((directory / "repeat-audit.json").exists())


if __name__ == "__main__":
    unittest.main()
