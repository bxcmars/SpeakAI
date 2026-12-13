"""Small logic tests only. Performance is evaluated separately against human annotations."""

from collections import Counter
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.pronunciation.crottc import bundle
from experiments.pronunciation.crottc.alignment import align, evaluate_case
from experiments.pronunciation.crottc.annotations import epadb, normalize, read_rows, text_targets
from experiments.pronunciation.crottc.compare import (
    audit_status, bootstrap, compare_devices, confusion, ctc_result, gates, group_report,
    summary, timing, validate,
)
from experiments.pronunciation.crottc.worker import block_network, extract_peaks, select_ids
from server.pronunciation import _edit_paths


def trial(target="K", actual="G", tag="s", variants=1, score=.1):
    return dict(id="x", speaker="s", language="L", group="epa",
                gold=[dict(target=target, actual=actual, tag=tag, score=score, native_time=[.1, .2],
                           time=[.09, .22], location=dict(variants=variants))],
                expected=[target], projection={0: 0})


def decode(sequence="g", phone="G", start=.12):
    return dict(sequence=sequence, peaks=[dict(phone=phone, start=start, end=start+.025, peak=.99)])


class CrottcStudy(unittest.TestCase):
    def test_minimum_edits_with_repeated_phones(self):
        strings = [s for n in range(4) for s in product(("T", "K"), repeat=n)]
        for reference, hypothesis in product(strings, repeat=2):
            assigned, gaps, edits = align(reference, hypothesis)
            self.assertEqual(sum(edits.values()), _edit_paths(reference, hypothesis)[0])
            used = [j for j in assigned if j is not None]
            self.assertEqual(used, sorted(set(used)))
            self.assertEqual(len(used) + sum(gaps.values()), len(hypothesis))
        self.assertEqual(align(["K"], ["K", "K"])[:2], ([1], Counter({(0, "K"): 1})))

    def test_variant_and_character_offsets(self):
        self.assertEqual([normalize(t) for t in ("Th", "TH", "Ph", "AH0", "AX", "DX")],
                         ["T", "TH", "P", "AH", "AH", "DX"])
        phones, where = text_targets("“A” cat.", {"a": [("AH",), ("EY",)], "cat": [("K", "AE", "T")]})
        self.assertEqual(phones, ["AH", "K", "AE", "T"])
        self.assertEqual(where[0]["variants"], 2)
        self.assertEqual(where[2]["chars"], (4, 7))
        self.assertEqual(text_targets("OOV", {}), ([], []))

    def test_null_variant_and_unmerged_human_error(self):
        with patch.object(Path, "read_text", return_value="x 0 0 +\ny Th T -\nz 0 F -\n"), \
                patch("experiments.pronunciation.crottc.annotations.tier", return_value=[]):
            self.assertEqual([p["tag"] for p in epadb("abc_1")], ["s", "a"])

    def test_ctc_geometry_blank_repeated_and_silence(self):
        cfg = dict(conv_stride=[5, 2, 2, 2, 2, 2, 2], conv_kernel=[10, 3, 3, 3, 3, 2, 2])
        ids = [1, 1, 0, 1, 2, 42, 43]
        args = (ids, [.2, .8, 0, .7, .1, 0, 0], ["blank", "k", "sil"])
        result = extract_peaks(*args, 2320, cfg)
        self.assertEqual([r["phone"] for r in result], ["K", "K"])
        self.assertAlmostEqual(result[0]["end"], .045)
        self.assertAlmostEqual(result[1]["start"], .06)
        self.assertEqual(result[0]["peak"], .8)
        self.assertIsNone(extract_peaks(*args, 2319, cfg))

    def test_disagreement_ambiguity_and_nonoverlap_cannot_give_advice(self):
        for case, result, status in (
                (trial(), decode(), "listen_only"), (trial(score=.99), decode(), "disagree"),
                (trial(), decode("g g"), "ambiguous_or_variant"),
                (trial(variants=2), decode(), "ambiguous_or_variant"),
                (trial(), decode(start=.25), "no_overlap"), (trial(), decode(phone="T"), "no_time"),
                (trial(), decode("err", "ERR"), "no_time"), (trial(), {"failed": "OOM"}, "abstain")):
            detail = evaluate_case(case, result)["details"][0]
            self.assertEqual(audit_status(detail), status)

    def test_failure_is_not_deletion_and_unpaired_is_not_correct(self):
        failed = evaluate_case(trial(), decode("sil"))
        unpaired = evaluate_case(trial(score=None), decode())
        self.assertIsNone(failed["details"][0]["predicted_tag"])
        result = summary([failed, unpaired])
        self.assertEqual(result["paired"], 0)
        self.assertEqual(result["predicted"]["all_recall"], .5)
        self.assertEqual(result["failed"], 1)
        self.assertIsNone(result["predicted"]["precision"])
        self.assertEqual(result["heard"], 1)
        self.assertEqual(result["per"], 0)

    def test_distinct_insertion_and_deletion_evidence(self):
        case = trial("K", "K", "correct")
        case["gold"].append(dict(target=None, actual="G", tag="a"))
        result = evaluate_case(case, decode("k g"))
        self.assertEqual(result["added"], dict(actual=1, predicted=1, exact=1, at_gap=1))
        case["gold"].insert(0, dict(target="T", actual=None, tag="d", time=[0, .09]))
        result = evaluate_case(case, decode("k g"))
        # TK -> KG can be two substitutions or delete + match + insert.
        self.assertFalse(result["details"][0]["stable"])
        self.assertIsNone(result["details"][0]["frame"])
        result = evaluate_case(case, decode("k", "K"))
        self.assertEqual(result["details"][0]["predicted_tag"], "d")
        self.assertIsNone(result["details"][0]["frame"])
        self.assertEqual(timing(result["details"], "native_time")["eligible"], 1)

    def test_unknown_phones_do_not_match_control_err(self):
        result = evaluate_case(trial(actual="ERR"), decode("err"))
        self.assertEqual(result["edits"]["s"], 1)
        self.assertEqual(result["unknown"], 1)

    def test_monotonic_alignment_does_not_invent_a_time(self):
        detail = evaluate_case(trial(), dict(sequence="g", peaks=decode()["peaks"] * 2))["details"][0]
        self.assertIsNone(detail["frame"])
        self.assertEqual(audit_status(detail), "no_time")

    def test_paired_bootstrap_and_zero_denominator(self):
        c = confusion([dict(tag="s", flag=True), dict(tag="correct", flag=True)], "flag")
        b = bootstrap([dict(baseline=c, predicted=c)])
        self.assertEqual(b["f1"]["difference"]["ci"], [0, 0])
        self.assertIsNone(confusion([dict(tag="s", flag=None)], "flag")["f1"])

    def test_goals_do_not_use_rounded_values_or_offset_a_failed_metric(self):
        self.assertTrue(all(gates(dict(precision=.8, recall=.65, f1=.7)).values()))
        self.assertFalse(all(gates(dict(precision=.79999, recall=1, f1=.9)).values()))
        self.assertFalse(all(gates(dict(precision=None, recall=1, f1=.9)).values()))

    def test_public_summary_separates_cohorts_and_omits_local_fields(self):
        trials = [dict(trial(), id=f"private-file-{i}", group=group, speaker=f"s{i}")
                  for i, group in enumerate(("epa", "upstream6", "overlap12"))]
        gpu = {r["id"]: dict(decode(), tokens=[1]) for r in trials}
        cpu = {r["id"]: dict(decode("k", "K"), tokens=[2]) for r in trials}
        groups = group_report([evaluate_case(r, gpu[r["id"]]) for r in trials])
        devices = compare_devices(trials, gpu, cpu)
        self.assertEqual(devices["mixed18"]["changed"], 2)
        self.assertEqual(groups["epa"]["predicted"]["tp"], 1)
        self.assertEqual(groups["mixed18"]["predicted"]["tp"], 2)
        result = json.dumps(dict(main=groups, devices=devices), allow_nan=False)
        self.assertNotIn("private-file", result)
        self.assertNotIn("details", result)

    def test_repeat_pattern_stays_in_the_primary_sequence(self):
        r = evaluate_case(trial(), decode("sil k g k g"))
        self.assertEqual(r["output_count"], 4)
        self.assertEqual(r["repeated_pairs"], 1)
        self.assertEqual(r["added"]["predicted"], 3)

    def test_unconfirmed_ctc_path_and_incomplete_run(self):
        self.assertIn("failed", ctc_result(dict(ctc_paths=[dict(wrapper=False, sequence=["g"])])))
        paths = [dict(wrapper=True, sequence=["g"]), dict(wrapper=True, sequence=["k"])]
        self.assertIn("failed", ctc_result(dict(ctc_paths=paths)))
        row = dict(id="x", sha256="a")
        meta = dict(offline=True, revision=bundle.REVISION, device="cpu", labels=["K"])
        ok = dict(row, meta=meta, sequence="K", tokens=[0])
        self.assertEqual(validate([row], {"x": ok}, "cpu"), meta)
        with self.assertRaises(ValueError):
            validate([row], {"x": dict(ok, meta=dict(meta, frames_only=True))}, "cpu")
        for bad in ({}, {"x": dict(ok, sha256="b")}, {"x": dict(ok, sequence="T")}):
            with self.assertRaises(ValueError):
                validate([row], bad, "cpu")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                read_rows(path)

    def test_bundle_cache_refuses_partial_tampered_and_extra_files(self):
        with TemporaryDirectory() as tmp, patch.object(bundle, "ROOT", Path(tmp)), \
                patch.object(bundle, "HASHES", {"w": bundle.__name__}):
            path = Path(tmp) / "w"
            with self.assertRaises(FileNotFoundError):
                bundle.verify()
            with patch.object(bundle, "urlopen", return_value=BytesIO(b"bad")), self.assertRaises(ValueError):
                bundle.verify(download=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            path.write_bytes(b"ok")
            bundle.HASHES["w"] = bundle.digest(path)
            bundle.verify()
            (Path(tmp) / "injected.py").touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                bundle.verify()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Wrong cached"):
                bundle.verify(download=True)

    def test_offline_hook(self):
        for event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
            with self.assertRaises(PermissionError):
                block_network(event, ())

    def test_whole_article_is_never_scheduled_by_default(self):
        cases = {k: {"reference": None} for k in ("P05", "P01", "P05-00", "P05-03")}
        cases["sample"] = {"reference": "text"}
        for mode in ("all", "bench", "quick", "public"):
            self.assertNotIn("P05", select_ids(cases, mode))
        self.assertEqual(select_ids(cases, "all"), ["P01", "P05-00", "P05-03", "sample"])
        self.assertEqual(select_ids(cases, "bench"), ["P01", "P05-00", "P05-03"])
        self.assertEqual(select_ids(cases, "public"), ["sample"])

    def test_stopped_whole_is_not_permission_to_drop_a_window(self):
        rows = [dict(id=k, sha256=k, speaker="local") for k in ("P05", "P05-00", "P05-01")]
        meta = dict(offline=True, revision=bundle.REVISION, device="cpu", labels=["K"])
        result = {r["id"]: dict(r, meta=meta, sequence="K", tokens=[0]) for r in rows[1:]}
        self.assertEqual(validate(rows, result, "cpu"), meta)
        del result["P05-01"]
        with self.assertRaises(ValueError):
            validate(rows, result, "cpu")


if __name__ == "__main__":
    unittest.main()
