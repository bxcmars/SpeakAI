import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave


class SpeechOcean762Test(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "speech"
        self.manifest = self.root / "output" / "scores.json"
        self.manifest.parent.mkdir()
        self.audit = self.manifest.with_suffix(".audit.json")
        self.scores = {}
        for name in ("train", "test"):
            (self.dataset / name).mkdir(parents=True)
        (self.dataset / "WAVE").mkdir()
        (self.dataset / "resource").mkdir()
        self.annotation_path = self.dataset / "resource/scores-detail.json"

    def _record(self, split, key, speaker, *, reference="BEAR", annotation=None, sample=1, wav_entry=None):
        file_name = f"WAVE/{key}.WAV"
        with wave.open(str(self.dataset / file_name), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(sample.to_bytes(2, "little") * 32)
        for filename, value in (("text", reference), ("utt2spk", speaker), ("wav.scp", wav_entry or file_name)):
            with (self.dataset / split / filename).open("a", encoding="utf-8") as output:
                output.write(f"{key}\t{value}\n")
        if annotation is not None:
            self.scores[key] = annotation

    def _run_converter(self, *options):
        self.annotation_path.write_text(json.dumps(self.scores), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", "-m", "experiments.pronunciation.convert_speechocean762",
             str(self.dataset), str(self.manifest), *options],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8",
        )

    def _read_outputs(self, *options):
        result = self._run_converter(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return tuple(json.loads(path.read_text(encoding="utf-8")) for path in (self.manifest, self.audit))

    def _simple_holdout(self):
        self._record("test", "000030012", "0003", reference="I", sample=9, annotation={
            "accuracy": [10] * 5, "total": [9] * 5,
            "words": [{"text": "I", "ref-phones": "AY1", "phones": ["AY2"] * 5}],
        })

    def test_official_example_preserves_five_experts_and_maps_reference_phones(self):
        raw = {
            "text": "WE CALL IT BEAR",
            "accuracy": [7.0, 9.0, 8.0, 8.0, 9.0],
            "completeness": [1.0, 1.0, 1.0, 1.0, 1.0],
            "fluency": [10.0, 9.0, 8.0, 8.0, 10.0],
            "prosodic": [10.0, 9.0, 7.0, 8.0, 9.0],
            "total": [7.6, 9.0, 7.9, 8.0, 9.1],
            "words": [
                {"text": "WE", "ref-phones": "W IY0", "phones": ["W IY0"] * 5,
                 "accuracy": [10.0] * 5, "stress": [10.0] * 5, "total": [10.0] * 5},
                {"text": "CALL", "ref-phones": "K AO0 L",
                 "phones": ["K AO0 L", "K {AO0} L", "K AO0 L", "K AO0 L", "K AO0 {L}"],
                 "accuracy": [10.0, 8.0, 10.0, 10.0, 8.0],
                 "stress": [10.0] * 5, "total": [10.0, 8.4, 10.0, 10.0, 8.4]},
                {"text": "IT", "ref-phones": "IH0 T", "phones": ["IH0 T"] * 5,
                 "accuracy": [10.0] * 5, "stress": [10.0] * 5, "total": [10.0] * 5},
                {"text": "BEAR", "ref-phones": "B EH0 R",
                 "phones": ["B (EH0) (R)", "B {EH0} {R}", "B EH0 R", "B (EH0) (R)", "B EH0 [L] R"],
                 "accuracy": [3.0, 7.0, 10.0, 2.0, 6.0], "stress": [10.0] * 5,
                 "total": [4.4, 7.6, 10.0, 3.6, 6.8]},
            ],
        }
        self._record("train", "000010011", "0001", reference=raw["text"], annotation=raw)
        self._simple_holdout()
        manifest, audit = self._read_outputs()

        self.assertEqual(manifest["rubric_version"], "reading_rubric_0_100_v1")
        self.assertEqual(manifest["dataset"], "speechocean762")
        self.assertEqual(manifest["score_scope"], "short_sentence")
        train, holdout = manifest["recordings"]
        self.assertEqual([train[field] for field in ("id", "speaker", "split", "source", "reference")],
                         ["000010011", "0001", "train", "human", "WE CALL IT BEAR"])
        self.assertEqual((self.manifest.parent / train["wav"]).resolve(), self.dataset / "WAVE/000010011.WAV")
        self.assertFalse(Path(train["wav"]).is_absolute())
        self.assertEqual(train["raw"], raw)
        self.assertEqual([rating["rater"] for rating in train["ratings"]],
                         ["expert_1", "expert_2", "expert_3", "expert_4", "expert_5"])
        self.assertEqual([rating["pronunciation_accuracy"] for rating in train["ratings"]], [70, 90, 80, 80, 90])
        self.assertEqual([rating["overall"] for rating in train["ratings"]], [76, 90, 79, 80, 91])
        self.assertEqual([rating["vowels"] for rating in train["ratings"]], [75, 75, 100, 75, 100])
        for rating, expected in zip(train["ratings"], (83 + 1/3, 91 + 2/3, 100, 83 + 1/3, 91 + 2/3), strict=True):
            self.assertAlmostEqual(rating["consonants"], expected, places=5)
        self.assertEqual(holdout["split"], "holdout")
        self.assertEqual(holdout["ratings"][0]["vowels"], 100)
        self.assertNotIn("consonants", holdout["ratings"][0])
        self.assertEqual(audit["source_score_file"], "resource/scores-detail.json")
        self.assertEqual(audit["splits"]["holdout"]["axes"]["consonants"]["missing_ratings"], 5)

    def test_partial_record_retains_available_scores_and_counts_each_missing_label(self):
        self._record("train", "1", "0001", annotation={
            "accuracy": [0, None, "7", 11, 6],
            "total": [10, -1, 5.5, None, 7],
            "words": [{"text": "BEAR", "ref-phones": "T AE1", "phones": ["T WUT", "T {AE0}", None, "", None]}],
        })
        self._simple_holdout()
        manifest, audit = self._read_outputs()

        ratings = manifest["recordings"][0]["ratings"]
        self.assertEqual(ratings, [
            {"rater": "expert_1", "pronunciation_accuracy": 0, "overall": 100, "consonants": 100},
            {"rater": "expert_2", "vowels": 50, "consonants": 100},
            {"rater": "expert_3", "overall": 55},
            {"rater": "expert_5", "pronunciation_accuracy": 60, "overall": 70},
        ])
        axes = audit["splits"]["train"]["axes"]
        for name, counts in {"pronunciation_accuracy": (2, 1, 2), "overall": (3, 1, 1),
                             "vowels": (1, 3, 1), "consonants": (2, 3, 0)}.items():
            with self.subTest(axis=name):
                self.assertEqual(
                    tuple(axes[name][f"{status}_ratings"] for status in ("valid", "missing", "unparseable")), counts,
                )

    def test_rejects_speaker_overlap_even_without_labels(self):
        self._record("train", "1", "0001", sample=1)
        self._record("test", "2", "0001", sample=2)
        result = self._run_converter()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("speaker appears in both", result.stderr)
        self.assertFalse(self.manifest.exists())

    def test_truncated_phone_annotation_cannot_relabel_a_complete_sentence(self):
        raw = {"text": "WE READ", "accuracy": [7] * 5, "total": [7] * 5,
               "words": [{"text": "WE", "ref-phones": "W IY0", "phones": ["W IY0"] * 5}]}
        self._record("train", "1", "0001", reference="WE READ", annotation=raw)
        self._simple_holdout()
        manifest, audit = self._read_outputs()
        self.assertEqual(manifest["recordings"][0]["raw"], raw)
        self.assertNotIn("vowels", manifest["recordings"][0]["ratings"][0])
        self.assertEqual(audit["splits"]["train"]["axes"]["vowels"]["unparseable_ratings"], 5)

    def test_training_conversion_does_not_need_a_test_index_or_wav(self):
        self._record("train", "1", "0001", annotation={"accuracy": [7] * 5})
        manifest, audit = self._read_outputs("--train-only")
        self.assertTrue(manifest["training_only"])
        self.assertEqual([row["split"] for row in manifest["recordings"]], ["train"])
        self.assertIsNone(audit["source_pcm_disjoint"])

    def test_checks_cross_split_pcm_before_excluding_unlabeled_audio(self):
        self._record("train", "1", "0001")
        self._record("test", "2", "0002")
        path = self.dataset / "WAVE/2.WAV"
        data = path.read_bytes()
        chunk = b"JUNK\x04\x00\x00\x00xxxx"
        path.write_bytes(data[:4] + (len(data) + len(chunk) - 8).to_bytes(4, "little") + data[8:] + chunk)

        result = self._run_converter()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("audio appears in both", result.stderr)
        self.assertFalse(self.manifest.exists())

    def test_deduplicates_within_partition_by_score_coverage_then_id(self):
        best = {"accuracy": [5] * 5, "total": [6] * 5}
        self._record("train", "3", "0001", annotation=best)
        self._record("train", "1", "0001", annotation={"accuracy": [5] * 5})
        self._record("train", "2", "0001", annotation=best)
        self._simple_holdout()
        manifest, audit = self._read_outputs()

        self.assertEqual([row["id"] for row in manifest["recordings"]], ["2", "000030012"])
        train = audit["splits"]["train"]
        self.assertEqual(train["source_recordings"], 3)
        self.assertEqual(train["retained_recordings"], 1)
        self.assertEqual(
            [(row["id"], row["retained_id"]) for row in train["duplicates"]], [("1", "2"), ("3", "2")],
        )

    def test_keeps_raw_labels_in_audit_if_only_one_expert_can_be_used(self):
        raw = {"accuracy": [8, None, None, None, None]}
        self.annotation_path = self.dataset / "scores-detail.json"
        self._record("train", "1", "0001", annotation=raw)
        self._simple_holdout()
        manifest, audit = self._read_outputs()
        self.assertEqual([row["split"] for row in manifest["recordings"]], ["holdout"])
        self.assertEqual(audit["splits"]["train"]["insufficient_ratings"], [{"id": "1", "raw": raw}])
        self.assertEqual(audit["source_score_file"], "scores-detail.json")

    def test_rejects_escaping_or_command_wav_entries(self):
        self._record("train", "1", "0001", wav_entry="../1.WAV")
        (self.root / "1.WAV").write_bytes((self.dataset / "WAVE/1.WAV").read_bytes())
        self._simple_holdout()
        for wav_entry in ("../1.WAV", "C:\\media\\1.WAV", "type WAVE/1.WAV |"):
            with self.subTest(wav_entry=wav_entry):
                (self.dataset / "train/wav.scp").write_text(f"1\t{wav_entry}\n", encoding="utf-8")
                result = self._run_converter()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("dataset-relative WAV path", result.stderr)
                self.assertFalse(self.manifest.exists())


if __name__ == "__main__":
    unittest.main()
