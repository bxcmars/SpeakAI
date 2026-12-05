from io import BytesIO
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
import wave

from experiments.asr.benchmark import (
    CASES, Word, evaluate, normalize, parse_cpp, transcribe_faster, write_context,
)


class BenchmarkTests(unittest.TestCase):
    def test_clean_reading_does_not_flag_aloud(self):
        words = [Word(text, index / 10, (index + 1) / 10)
                 for index, text in enumerate(CASES["R01"])]
        result = evaluate("R01", words, 3)
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["aloud"]["status"], "matched")
        self.assertIsNone(result["aloud"]["context"])

    def test_omitted_aloud_uses_the_adjacent_spoken_words(self):
        words = [Word(text, index / 10, (index + 1) / 10)
                 for index, text in enumerate(CASES["R02"])]
        result = evaluate("R02", words, 3)
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["aloud"]["status"], "deleted")
        self.assertEqual(result["aloud"]["context"],
                         {"start": 0.2, "end": 0.7, "text": "read after"})

    def test_context_tail_stays_within_the_recording(self):
        words = [Word(text) for text in CASES["R02"]]
        words[2] = Word("read", 0.4, 0.6)
        words[3] = Word("after", 0.6, 0.95)

        result = evaluate("R02", words, duration=1.0)

        self.assertEqual(result["aloud"]["context"]["end"], 1.0)

    def test_extended_context_reaches_the_gap_before_the_next_sentence(self):
        words = [Word(text) for text in CASES["R06"]]
        words[2:6] = [Word("read", 1.60, 2.22), Word("after", 2.22, 2.76),
                      Word("class", 2.76, 3.40), Word("it", 4.28, 4.30)]

        result = evaluate("R06", words, duration=10.30)["aloud"]

        self.assertAlmostEqual(result["context"]["end"], 3.06)
        self.assertIn("extended_context", result)
        self.assertEqual(result["extended_context"]["start"], 1.60)
        self.assertAlmostEqual(result["extended_context"]["end"], 4.18)

    def test_extended_context_uses_the_sentence_end_when_next_sentence_is_untimed(self):
        words = [Word(text) for text in CASES["R06"]]
        words[2:5] = [Word("read", 1.60, 2.22), Word("after", 2.22, 2.76),
                      Word("class", 2.76, 3.40)]

        result = evaluate("R06", words, duration=3.50)["aloud"]

        self.assertIn("extended_context", result)
        self.assertEqual(result["extended_context"]["end"], 3.50)

    def test_context_requires_valid_word_intervals(self):
        words = [Word(text, index / 10, (index + 1) / 10)
                 for index, text in enumerate(CASES["R02"])]
        words[3] = Word("after", 4, 5)
        self.assertIsNone(evaluate("R02", words, 3)["aloud"]["context"])

    def test_manual_boundaries_only_count_correctly_matched_words(self):
        result = evaluate("R02", [Word("usually", 0.3, 0.5)], 3, {1: (0, 0.2), 2: (0.2, 0.4)})
        timing = result["annotated_boundaries"]
        self.assertEqual(timing["coverage"], 0.5)
        self.assertAlmostEqual(timing["start_mae_seconds"], 0.1)
        self.assertAlmostEqual(timing["end_mae_seconds"], 0.1)

    def test_cpp_does_not_offer_segment_times_for_individual_words(self):
        transcript, words = parse_cpp({"transcription": [
            {"text": " Read,", "offsets": {"from": 400, "to": 650}},
            {"text": " after class.", "offsets": {"from": 650, "to": 1100}},
        ]})
        self.assertEqual(transcript, "Read, after class.")
        self.assertEqual(words, [Word("read", 0.4, 0.65), Word("after"), Word("class")])

    def test_hallucinated_aloud_is_visible_in_the_omission_case(self):
        result = evaluate("R02", [Word(text) for text in CASES["R01"]], 3)
        self.assertEqual(result["aloud"]["status"], "matched")
        self.assertEqual(result["word_errors"]["inserted"], 1)

    def test_r03_reports_the_intentional_substitution_against_the_article(self):
        self.assertIn("R03", CASES)
        spoken = "i usually read aloud after class it helps me count the words i miss".split()

        result = evaluate("R03", [Word(text) for text in spoken], 3)

        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["article_differences"], [{
            "status": "substituted",
            "reference_word_index": 10,
            "expected": "notice",
            "recognized_word_index": 10,
            "recognized": "count",
        }])

    def test_r04_reports_the_extra_copy_against_the_article(self):
        self.assertIn("R04", CASES)
        spoken = "i usually read aloud after class it helps me notice notice the words i miss".split()

        result = evaluate("R04", [Word(text) for text in spoken], 3)

        self.assertEqual(result["wer"], 0)
        differences = result["article_differences"]
        self.assertEqual(len(differences), 1)
        self.assertEqual(differences[0]["status"], "inserted")
        self.assertEqual(differences[0]["recognized"], "notice")
        self.assertIn(differences[0]["recognized_word_index"], (10, 11))

    def test_reports_timed_repetition_when_article_alignment_uses_a_substitution(self):
        transcript = "i usually read a lot after class it helps me notice notice what i mean"
        words = [Word(text) for text in transcript.split()]
        words[10] = Word("notice", 6.56, 7.08)
        words[11] = Word("notice", 7.58, 8.14)

        result = evaluate("R04", words, duration=12.6)

        self.assertIn("repetitions", result)
        self.assertEqual(result["repetitions"], [{
            "text": "notice",
            "reference_word_index": 10,
            "recognized_word_indices": [11, 12],
            "start": 6.56,
            "end": 8.14,
        }])

    def test_repetition_needs_two_separate_timed_tokens(self):
        words = [Word(text) for text in CASES["R04"]]
        words[9] = Word("notice", 6.56, 7.08)
        words[10] = Word("notice", 6.90, 8.14)

        result = evaluate("R04", words, duration=12.6)

        self.assertIn("repetitions", result)
        self.assertEqual(result["repetitions"], [])

    def test_r05_reports_an_inserted_word_against_the_article(self):
        self.assertIn("R05", CASES)
        transcript = "i usually read aloud after class it helps me quickly notice the words i miss"

        result = evaluate("R05", [Word(text) for text in transcript.split()], 3)

        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["article_differences"], [{
            "status": "inserted",
            "reference_word_index": None,
            "expected": None,
            "recognized_word_index": 10,
            "recognized": "quickly",
        }])

    def test_r06_keeps_the_clean_recording_spoken_reference(self):
        self.assertIn("R06", CASES)
        spoken = "i usually read after class it helps me notice the words i miss".split()

        result = evaluate("R06", [Word(text) for text in spoken], 3)

        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["aloud"]["status"], "deleted")

    def test_context_audio_copies_samples_at_the_requested_seconds(self):
        source, clip = BytesIO(), BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setparams((1, 2, 10, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(range(20)))
        source.seek(0)
        write_context(source, clip, {"start": 0.2, "end": 0.4})
        clip.seek(0)
        with wave.open(clip, "rb") as wav:
            self.assertEqual(wav.getnframes(), 2)
            self.assertEqual(wav.readframes(2), bytes(range(4, 8)))

    @unittest.skipUnless(find_spec("av"), "Requires the ASR environment")
    def test_resamples_input_to_shared_mono_pcm(self):
        source, normalized = BytesIO(), BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x10\x00\x20\x00" * 1600)
        source.seek(0)
        self.assertEqual(normalize(source, normalized), 0.2)
        normalized.seek(0)
        with wave.open(normalized, "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            self.assertEqual(wav.getnframes(), 3200)

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy from the ASR environment")
    def test_faster_whisper_gets_the_same_pcm_samples_without_decoding_again(self):
        audio = BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x00\x80\x00\x40")
        audio.seek(0)

        def transcribe(samples, **_options):
            self.assertEqual(str(samples.dtype), "float32")
            self.assertEqual(samples.tolist(), [-1.0, 0.5])
            return iter(()), None

        transcript, words, _ = transcribe_faster(SimpleNamespace(transcribe=transcribe), audio)
        self.assertEqual((transcript, words), ("", []))

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy from the ASR environment")
    def test_faster_whisper_word_intervals_produce_a_json_compatible_count(self):
        from numpy import float64

        audio = BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 16000)
        audio.seek(0)

        word = SimpleNamespace(word=" I", start=float64(0.1), end=float64(0.3))
        segment = SimpleNamespace(text=" I", words=[word])
        model = SimpleNamespace(transcribe=lambda *_args, **_options: (iter([segment]), None))
        _, words, _ = transcribe_faster(model, audio)

        count = evaluate("R01", words, duration=1.0)["valid_word_interval_count"]
        self.assertIs(type(count), int)
        self.assertEqual(count, 1)
