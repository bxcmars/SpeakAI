from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_phone_ctc import dictionary_targets
from verify_phone_evidence import compare_target, read_pcm, target_positions


class OriginalTimelineTests(unittest.TestCase):
    def make_variant(self, interval):
        receipt = {"sample_count": 40, "ctc_run": {"elapsed_seconds": 0.2}}
        return {"offset": 80, "grid": None, "receipt": receipt, "ctc_words": [{
            "word": "fan", "phones": [{"phone": "F", "sample_span": interval, "greedy_phones_in_span": ["F"],
                                       "peak_phone_posterior": 0.9}],
        }]}

    def test_cropped_interval_converts_to_original_pcm(self):
        original = bytes(range(240))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clip"
            result = compare_target(self.make_variant([15, 27]), 0, "fan", "F", (100, 110), path, original)
            self.assertEqual(result["ctc_run"]["elapsed_seconds"], 0.2)
            evidence = result["ctc"]
            self.assertEqual(evidence["original_sample_span"], [95, 107])
            self.assertEqual(evidence["reference_overlap_samples"], 7)
            self.assertEqual(evidence["reference_gap_samples"], 0)
            self.assertEqual(read_pcm(path.with_name(evidence["original_audio"])), original[190:214])

    def test_interval_cannot_extend_past_its_excerpt_even_inside_original(self):
        original = bytes(range(248))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clip"
            with self.assertRaisesRegex(ValueError, "outside its input"):
                compare_target(self.make_variant([20, 43]), 0, "fan", "F", (100, 110), path, original)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_repeated_word_cannot_be_selected_in_the_wrong_sentence(self):
        case = {"word_index": 3, "sentence_index": 2, "word": "fan", "phone": "F"}
        with self.assertRaisesRegex(ValueError, "does not match the selected sentence"):
            target_positions(case, ["I say fan.", "I say fan."])

    def test_ctc_dictionary_and_excerpt_preserve_contractions(self):
        case = {"word_index": 3, "sentence_index": 2, "word": "can't", "phone": "K"}
        self.assertEqual(target_positions(case, ["Stop.", "I can’t."]), (1, 2, 1))
        with TemporaryDirectory() as directory:
            text = Path(directory) / "recording.lab"
            dictionary = Path(directory) / "recording.dict"
            text.write_text("Can’t.", encoding="utf-8")
            dictionary.write_text("can't\t1\t1\t1\t1\tK AE1 N T\n", encoding="utf-8")
            self.assertEqual(dictionary_targets(text, dictionary), [("can't", ["K", "AE", "N", "T"])])
