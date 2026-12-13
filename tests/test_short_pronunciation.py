from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from server.asr import RATE
from server.pronunciation import PronunciationAnalyzer, _Observation, _Window
from server.short_pronunciation import align_phone_runs


def _run(phone, start):
    return _Observation(phone, start, start + 320, .95, .03)


class ShortPronunciationAlignmentTests(unittest.TestCase):
    def test_uses_each_acoustic_run_once_when_a_boundary_cuts_the_word(self):
        covered = [
            (_Window(1, "Jack", 0, 4, 0, 960), (("JH", "AE", "K"),)),
            (_Window(2, "has", 5, 8, 960, 2880), (("HH", "AH", "Z"),)),
        ]
        observations = [_run(phone, first) for phone, first in zip(
            ("JH", "AE", "K", "HH", "AH", "Z"), (160, 480, 960, 1280, 1600, 1920), strict=True)]
        groups, unpaired = align_phone_runs(covered, observations, "Jack has", padding=640, stride=320)
        self.assertEqual([paired for _, paired in groups], [
            list(zip(("JH", "AE", "K"), observations[:3], strict=True)),
            list(zip(("HH", "AH", "Z"), observations[3:], strict=True)),
        ])
        self.assertEqual(unpaired, 0)

    def test_keeps_ambiguous_repeated_target_positions_unpaired(self):
        covered = [(_Window(1, "that", 0, 4, 0, 960), (("T", "T"),))]
        groups, unpaired = align_phone_runs(covered, [_run("T", 320)], "that", padding=640, stride=320)
        self.assertEqual(groups, [((("T", "T"),), [])])
        self.assertEqual(unpaired, 1)

    def test_boundary_run_shared_by_two_words_stays_unpaired(self):
        covered = [
            (_Window(1, "at", 0, 2, 0, 960), (("T",),)),
            (_Window(2, "two", 3, 6, 960, 1920), (("T",),)),
        ]
        groups, unpaired = align_phone_runs(covered, [_run("T", 800)], "at two", padding=640, stride=320)
        self.assertEqual([paired for _, paired in groups], [[], []])
        self.assertEqual(unpaired, 1)

    def test_model_prediction_resolves_a_lexicon_variant_without_relabeling(self):
        covered = [(_Window(1, "read", 0, 4, 0, 1280), (("R", "IY", "D"), ("R", "EH", "D")))]
        observations = [_run("R", 0), _run("EH", 320), _run("D", 640)]
        groups, unpaired = align_phone_runs(covered, observations, "read", padding=640, stride=320)
        self.assertEqual(groups, [((("R", "EH", "D"),), [
            ("R", observations[0]), ("EH", observations[1]), ("D", observations[2]),
        ])])
        self.assertEqual(unpaired, 0)

    def test_suppresses_substitution_outside_its_own_stable_anchor(self):
        covered = [(_Window(1, "van", 0, 3, 320, 960), (("V",),))]
        outside = _run("W", 960)
        inside = _run("W", 640)
        groups, unpaired = align_phone_runs(covered, [inside, outside], "van", padding=640, stride=320)
        self.assertEqual(groups, [((("V",),), [("V", inside)])])
        self.assertEqual(unpaired, 1)

    def test_does_not_borrow_runs_across_an_unanchored_word(self):
        covered = [
            (_Window(1, "talk", 0, 4, 0, 640), (("T",),)),
            (_Window(3, "again", 12, 17, 1280, 1920), (("G",),)),
        ]
        between = [_run("T", 640), _run("G", 960)]
        groups, unpaired = align_phone_runs(covered, between, "talk or try again", padding=640, stride=320)
        self.assertEqual([paired for _, paired in groups], [[], []])
        self.assertEqual(unpaired, 0)


class _Emissions:
    stride = 320
    field = 400
    identity = {"engine": "test HuBERT phoneme CTC", "device": "cpu", "onnxruntime": "test",
                "signature": "a" * 64, "assets_sha256": {}, "stride_samples": stride, "receptive_field_samples": field}
    dictionary = {"van": [("V", "AE", "N")]}
    labels = ("V", "AE", "N", "[PAD]")

    def emissions(self, samples):
        self_shape = 1 + (len(samples) - self.field) // self.stride
        if self_shape != 4:
            raise ValueError("Test PCM should yield four phone frames")
        return np.array([[.96, .01, .01, .02], [.01, .96, .01, .02],
                         [.01, .01, .96, .02], [.01, .01, .02, .96]])


class ShortPronunciationEntryPointTests(unittest.TestCase):
    def test_short_sentence_keeps_candidate_pcm_and_rejects_constant_frames(self):
        text = "Van."
        report = {"scope": "sentence", "start_offset": 0, "end_offset": len(text),
                  "audio_url": "/api/attempts/5/audio",
                  "word_timings": [{"word_id": 1, "text": "Van", "start_offset": 0, "end_offset": 3,
                                    "start_seconds": 0, "end_seconds": 680 / RATE}]}
        with tempfile.TemporaryDirectory() as directory:
            analyzer = PronunciationAnalyzer(Path(directory))
            wav = Path(directory) / "attempt.wav"
            results = []
            with patch.object(analyzer, "_backend", return_value=_Emissions()):
                for samples in (np.tile([2000, -2000], 680), np.zeros(1360), np.full(1360, 2000)):
                    with wave.open(str(wav), "wb") as output:
                        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        output.writeframes(samples.astype("<i2").tobytes())
                    results.append(analyzer.analyze(wav, report, text))
                    if len(results) == 1:
                        article = analyzer.analyze(wav, report | {"scope": "article"}, text)
        voiced, muted, dc_signal = results
        self.assertEqual(voiced["basis"], "hubert_ctc_short_anchor_v1")
        self.assertEqual(article["basis"], "hubert_ctc_word_window_v2")
        self.assertEqual([item["observed_phone"] for item in article["phones"]], ["V", "AE"])
        self.assertEqual([item["observed_phone"] for item in voiced["phones"]], ["V", "AE", "N"])
        tail = voiced["phones"][-1]
        self.assertEqual((tail["start_seconds"], tail["end_seconds"]), (680 / RATE, 1000 / RATE))
        self.assertEqual(tail["audio_url"], "/api/attempts/5/phones/3/audio")
        self.assertEqual((tail["context"]["start_sample"], tail["context"]["end_sample"]), (0, 1360))
        for result in (muted, dc_signal):
            self.assertEqual(result["phones"], [])
            self.assertIsNone(result["scores"])


if __name__ == "__main__":
    unittest.main()
