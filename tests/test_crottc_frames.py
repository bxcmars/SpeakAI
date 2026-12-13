"""Run the decoder and real process deadlines without importing Torch or private data."""

from base64 import b64encode
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import unittest
from unittest.mock import patch
import wave

import numpy as np

from experiments.pronunciation.crottc import worker
from experiments.pronunciation.crottc.annotations import epadb
from experiments.pronunciation.crottc.bundle import digest
from experiments.pronunciation.crottc.deadline import supervised
from experiments.pronunciation.crottc.frame_decode import (
    collapse, GEOMETRY, inventory, replay, smooth,
)
from experiments.pronunciation.crottc.frame_review import audit, distinction, screen
from experiments.pronunciation.pronunciada_eval import _IPA


def mock_model(delay=0):
    sleep(delay)

    def predict(key):
        if key == "hang":
            sleep(60)
        return dict(id=key, pid=os.getpid())

    return {"pid": os.getpid()}, predict


def write_audio(path, n):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, n, "NONE", ""))
        wav.writeframes(bytes(n * 2))


def vocabulary():
    labels = [k.lower() for k in _IPA]
    labels.insert(0, "<blank>")
    labels.insert(9, "sil")
    labels.insert(37, "err")
    return labels + ["<bos>", "<eos>"]


class Deadlines(unittest.TestCase):
    def test_timeout_keeps_previous_and_resumes_in_new_process(self):
        with TemporaryDirectory() as directory:
            rows = dict(supervised(mock_model, {}, ["a", "b", "hang", "c"], directory, timeout=.5))
            self.assertEqual(list(rows), ["a", "b", "hang", "c"])
            self.assertEqual(rows["a"]["pid"], rows["b"]["pid"])
            self.assertEqual(rows["hang"]["failed"], "Timeout")
            self.assertNotIn("peaks", rows["hang"])
            self.assertEqual(rows["c"]["id"], "c")
            self.assertIsNotNone(rows["c"]["meta"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_startup_and_invalid_deadlines(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(TimeoutError):
                list(supervised(mock_model, dict(delay=60), ["a"], directory, startup=.1))
            for value in (0, -1, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    list(supervised(mock_model, {}, ["a"], directory, timeout=value))

    def test_reject_disguised_article_and_truncated_clip(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "short.wav"
            write_audio(path, worker.MAX_SAMPLES + 1)
            for size in (worker.MAX_SAMPLES + 1, 400):
                with self.assertRaises(ValueError):
                    worker.check_clip(path, size)
            write_audio(path, 400)
            worker.check_clip(path, 400)
        for mode in ("all", "quick", "public", "bench"):
            self.assertEqual(worker.select_ids({"P05": dict(reference="text")}, mode), [])

    def test_only_approved_windows(self):
        with TemporaryDirectory() as temp, patch.object(worker, "LOCAL", Path(temp)), \
                patch.object(worker, "OUT", Path(temp) / "E032"):
            worker.OUT.mkdir()
            audit_path = worker.OUT.parent / "E031-audit"
            audit_path.mkdir()
            valid = dict(status="scored", start_sample=100, end_sample=500)
            receipt = dict(article=dict(windows=[valid, dict(valid, status="pending")]))
            (audit_path / "P05.json").write_text(json.dumps(receipt))
            wav = worker.OUT / "P05-00.wav"
            write_audio(wav, 400)
            row = dict(wav=str(wav), sha256=digest(wav), samples=400)
            self.assertIn("P05-00", worker.checked_sources({"P05-00": row}, ["P05-00"]))
            for key, item in (("P05-00", dict(row, samples=401)), ("P05-01", row),
                              ("P05-00", dict(row, sha256="x"))):
                with self.assertRaises(ValueError):
                    worker.checked_sources({key: item}, [key])


class FrameDecoding(unittest.TestCase):
    def test_smoothing_matches_exhaustive_transition_objective(self):
        logits = np.full((5, 44), -20.)
        logits[:, 1:3] = [[3, 0], [0, .5], [1, 0], [0, 5], [3, 0]]

        def score(path):
            return sum(logits[t, i] for t, i in enumerate(path)) - np.log(2) * sum(
                x != y for x, y in zip(path, path[1:]))

        self.assertAlmostEqual(score(smooth(logits)), max(map(score, product((1, 2), repeat=5))))

    def test_protect_twin_phones_and_supported_repetition(self):
        labels = vocabulary()
        ids = [1, 1, 0, 1, 9, 1, 2, 1, 2, 42, 1, 43]
        logits = np.eye(44)[ids] * 10
        expected = [labels[i].upper() for i in (1, 1, 1, 2, 1, 2, 1)]
        for path in (ids, smooth(logits)):
            self.assertEqual(collapse(path, labels), expected)
        with self.assertRaises(ValueError):
            inventory(labels[::-1])

    def test_replay_checks_geometry_and_observed_peaks(self):
        labels = vocabulary()
        logits = np.eye(44, dtype="<f4")[[1, 9, 2]] * 3
        confidence = np.exp(3) / (np.exp(3) + 43)
        peaks = worker.extract_peaks([1, 9, 2], [float(confidence)] * 3, labels, 1040, GEOMETRY)
        row = dict(logits_f32=b64encode(logits.tobytes()), frames=[1, 3, 44], peaks=peaks)
        greedy, alternative, _ = replay(row, 1040, labels)
        self.assertEqual(greedy["sequence"], alternative["sequence"])
        self.assertEqual(alternative["peaks"], [])
        with self.assertRaises(ValueError):
            replay(row, 1039, labels)
        with self.assertRaises(ValueError):
            replay(dict(row, logits_f32=b64encode(np.full_like(logits, np.nan).tobytes())), 1040, labels)
        peaks[0]["start"] = .5
        with self.assertRaises(ValueError):
            replay(row, 1040, labels)

    def test_preserve_human_distinctions(self):
        labels = "a Th T -\nb TH T -\nc HH X -\nd AX AH -\ne N 0 -\nf AA AO +"
        with patch.object(Path, "read_text", return_value=labels), \
                patch("experiments.pronunciation.crottc.annotations.tier", return_value=[]):
            rows = epadb("abc_1")
        self.assertEqual([distinction(p) for p in rows[:5]],
                         ["collapsed", "in_inventory", "outside", "collapsed", "deletion"])
        self.assertEqual(rows[0]["raw_target"], "Th")
        self.assertEqual(rows[1]["raw_target"], "TH")
        self.assertEqual(rows[-1]["tag"], "correct")

    def test_review_needs_a_unique_word_and_overlapping_evidence(self):
        phones = inventory(vocabulary())
        prob = np.zeros((1, 44))
        prob[0, [phones.index("K"), phones.index("G"), 9, 37]] = [.45, .1, .25, .2]
        peak = dict(phone="K", start=0, end=.025, peak=.45)
        native = dict(ipa="k", start=0, end=.02, score=.99)

        def pick(variants=(("K",),), word="key", **changes):
            src = dict(text="key", words=[dict(text=word, phones=[dict(native, **changes)])])
            return screen(src, {"key": variants}, [peak], prob, phones)[0]

        self.assertEqual(pick()["alternate"], "G")
        self.assertEqual(pick()["status"], "review_only")
        self.assertIsNone(pick((("K",), ("G",))))
        self.assertIsNone(pick(score=.3))
        self.assertIsNone(pick(start=.1, end=.2))
        self.assertIsNone(pick(word="wrong"))

    def test_single_span_across_two_native_targets_is_withheld(self):
        native = dict(text="a b", words=[
            dict(text="a", phones=[dict(ipa="n", start=0, end=.04, score=.99)]),
            dict(text="b", phones=[dict(ipa="n", start=.06, end=.1, score=.99)])])
        dictionary = {"a": [("N",)], "b": [("N",)]}
        peak = dict(phone="N", start=0, end=.105)
        args = (np.zeros((5, 44)), inventory(vocabulary()))
        self.assertEqual(screen(native, dictionary, [peak], *args), (None, {(0, 1)}))
        self.assertEqual(screen(native, dictionary, [dict(peak, end=.045)], *args), (None, set()))

    def test_miss_changes_and_ranking_do_not_modify_the_prediction(self):
        p = dict(comparable=True, tag="s", baseline=False, predicted=False, target="K", actual="G",
                 index=0, raw_target="K", raw_actual="G")
        prior = dict(details=[p])
        found = dict(details=[dict(p, predicted=True)])
        counts, _ = audit(prior, prior, found, dict(text_index=0, alternate="G"), {0: 0})
        self.assertEqual((counts["old_miss"], counts["new_miss"], counts["smooth_miss"]), (1, 1, 0))
        self.assertEqual((counts["hit"], counts["exact"]), (1, 1))
        self.assertFalse(p["predicted"])
        counts, _ = audit(prior, found, found, None, {})
        self.assertEqual((counts["recovered"], counts["new_miss"]), (1, 0))
