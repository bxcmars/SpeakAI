"""Compare two local phoneme aligners on intact, sentence-only, and partly muted PCM."""

import argparse
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter
import wave

from praatio import textgrid

from prepare_mfa_dictionary import transcript_words


RATE = 16_000
SAMPLE_BYTES = 2
SCRIPTS = Path(__file__).resolve().parent


class AlignmentUnavailable(ValueError):
    """The engine did not provide a unique interval for the requested target."""


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, SAMPLE_BYTES):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        return audio.readframes(audio.getnframes())


def save_pcm(path, pcm):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, SAMPLE_BYTES, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    if read_pcm(path) != pcm:
        raise ValueError(f"Reopened WAV samples differ: {path}")


def sample_interval(pcm, seconds):
    start, end = (round(value * RATE) for value in seconds)
    if not 0 <= start < end <= len(pcm) // SAMPLE_BYTES:
        raise ValueError(f"Interval outside the input: {seconds}")
    return start, end


def original_pcm(pcm, interval):
    start, end = interval
    return pcm[start * SAMPLE_BYTES:end * SAMPLE_BYTES]


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def run_logged(command, log, environment, *, required=True):
    started = perf_counter()
    with log.open("wb") as output:
        process = subprocess.run([str(part) for part in command], stdout=output, stderr=subprocess.STDOUT,
                                 timeout=90, env=environment)
    result = {"command": [str(part) for part in command], "exit_code": process.returncode,
              "elapsed_seconds": round(perf_counter() - started, 3), "log": log.name}
    if process.returncode and required:
        raise RuntimeError(f"Command failed. See {log}")
    return result


def mfa_word_phone(grid_path, position, expected, target):
    grid = textgrid.openTextgrid(str(grid_path), includeEmptyIntervals=False)
    words = [word for word in grid.getTier("words").entries if word.label != "<eps>"]
    if not 0 <= position < len(words):
        raise AlignmentUnavailable(f"MFA did not return word {position + 1}")
    word = words[position]
    if word.label != expected:
        raise AlignmentUnavailable(f"MFA word {position + 1} was {word.label}, expected {expected}")
    phones = [entry for entry in grid.getTier("phones").entries
              if word.start <= entry.start < entry.end <= word.end and entry.label.rstrip("012") == target]
    if len(phones) != 1:
        raise AlignmentUnavailable(f"MFA returned {len(phones)} intervals for {expected}/{target}")
    phone = phones[0]
    return tuple(round(seconds * RATE) for seconds in (phone.start, phone.end))


def analyze_variant(folder, pcm, text, dictionary, arguments, environment, *, offset=0, required=True):
    folder.mkdir(parents=True)
    recording = folder / "input.wav"
    transcript = folder / "input.lab"
    save_pcm(recording, pcm)
    transcript.write_text(text, encoding="utf-8")
    grid = folder / "alignment.TextGrid"
    mfa = run_logged([arguments.mfa, "align_one", recording, transcript, dictionary,
                      arguments.mfa_dir / "english_us_arpa.zip", grid, "--no_tokenization", "--num_jobs", "1"],
                     folder / "mfa.log", environment, required=required)
    ctc = run_logged([sys.executable, "-B", SCRIPTS / "compare_phone_ctc.py", "--model-dir", arguments.ctc_dir,
                      "--transcript", transcript, "--dictionary", dictionary, "--output", folder, recording],
                     folder / "ctc.log", environment, required=required)
    receipt = {"input_sha256": sha256(recording), "start_sample_in_original": offset,
               "sample_count": len(pcm) // SAMPLE_BYTES, "mfa_run": mfa, "ctc_run": ctc}
    variant = {"offset": offset, "grid": grid if mfa["exit_code"] == 0 else None, "ctc_words": None, "receipt": receipt}
    if ctc["exit_code"]:
        return variant
    ctc_metrics, = folder.glob("ctc-*/metrics.json")
    details = json.loads(ctc_metrics.read_text(encoding="utf-8"))
    sample, = details["samples"]
    if sample["input_sha256"] != receipt["input_sha256"]:
        raise ValueError("CTC input differs from the WAV used by MFA")
    variant["ctc_words"] = sample["words"]
    receipt.update(ctc_model_load_seconds=details["load_seconds"], ctc_inference_seconds=sample["inference_seconds"],
                   ctc_alignment_seconds=sample["alignment_seconds"])
    return variant


def compare_target(variant, position, expected, target, reference, review, original, *, required=True):
    result = dict(variant["receipt"])
    intervals = {}
    if variant["ctc_words"] is not None:
        ctc_word = variant["ctc_words"][position]
        if ctc_word["word"] != expected:
            raise ValueError(f"Unexpected CTC word {ctc_word['word']}, expected {expected}")
        phones = [phone for phone in ctc_word["phones"] if phone["phone"] == target]
        if len(phones) == 1:
            ctc = phones[0]
            intervals["ctc"] = ctc["sample_span"]
            result["ctc_greedy_labels"] = ctc["greedy_phones_in_span"]
            result["ctc_target_peak_posterior"] = ctc["peak_phone_posterior"]
        elif required:
            raise AlignmentUnavailable(f"CTC returned {len(phones)} intervals for {expected}/{target}")
        else:
            result["ctc_unavailable"] = f"Expected one interval for {expected}/{target}, found {len(phones)}"
    else:
        result["ctc_unavailable"] = "See ctc.log"
    if variant["grid"] is not None:
        try:
            intervals["mfa"] = mfa_word_phone(variant["grid"], position, expected, target)
        except AlignmentUnavailable as error:
            if required:
                raise
            result["mfa_unavailable"] = str(error)
    else:
        result["mfa_unavailable"] = "See mfa.log"
    for name, interval in intervals.items():
        if not 0 <= interval[0] < interval[1] <= variant["receipt"]["sample_count"]:
            raise ValueError(f"{name} returned interval outside its input: {interval}")
        start, end = (sample + variant["offset"] for sample in interval)
        if not 0 <= start < end <= len(original) // SAMPLE_BYTES:
            raise ValueError(f"{name} returned invalid source interval: {(start, end)}")
        overlap = max(0, min(end, reference[1]) - max(start, reference[0]))
        gap = max(0, start - reference[1], reference[0] - end)
        evidence = review.with_name(f"{review.name}-{name}.wav")
        save_pcm(evidence, original_pcm(original, (start, end)))
        result[name] = {"original_sample_span": [start, end], "seconds": [start / RATE, end / RATE],
                        "reference_overlap_samples": overlap, "reference_gap_samples": gap,
                        "original_audio": evidence.name}
    return result


def target_positions(case, sentences):
    position = case["word_index"] - 1
    sentence_index = case["sentence_index"] - 1
    if position < 0 or not 0 <= sentence_index < len(sentences):
        raise ValueError("Word and sentence positions must be valid one-based indices")
    first_word = len(transcript_words(" ".join(sentences[:sentence_index])))
    words = transcript_words(sentences[sentence_index])
    local_position = position - first_word
    if not 0 <= local_position < len(words) or words[local_position] != case["word"]:
        raise ValueError(f"Word {position + 1} does not match the selected sentence")
    if not re.fullmatch(r"[A-Z]+", case["phone"]):
        raise ValueError(f"Invalid target phone: {case['phone']}")
    return sentence_index, position, local_position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--mfa", default="mfa")
    parser.add_argument("--mfa-dir", type=Path, default=Path("local/models/pronunciation/mfa"))
    parser.add_argument("--ctc-dir", type=Path, default=Path("local/models/pronunciation/ctc/hubert-base-phoneme-en-onnx"))
    parser.add_argument("--output", type=Path, default=Path("local/audio/pronunciation/alignment"))
    arguments = parser.parse_args()
    cases = json.loads(arguments.cases.read_text(encoding="utf-8"))["recordings"]
    if not cases:
        raise ValueError("The case file contains no recordings")
    run = arguments.output / f"phone-evidence-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    environment = dict(os.environ, HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       PYTHONIOENCODING="utf-8")
    environment["MFA_ROOT_DIR"] = str((Path("local/cache/mfa") / run.name).resolve())
    environment.setdefault("NUMBA_CACHE_DIR", str(Path("local/cache/mfa/numba").resolve()))
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "platform": platform.platform(), "python": platform.python_version(),
        "dependencies": {package: version(package) for package in ("montreal-forced-aligner", "praatio", "onnxruntime", "numpy")},
        "case_file_sha256": sha256(arguments.cases),
        "model_sha256": {path.name: sha256(path) for path in (
            arguments.mfa_dir / "english_us_arpa.zip", arguments.mfa_dir / "english_us_arpa.dict",
            *(arguments.ctc_dir / name for name in ("hubert_phoneme_int8.onnx", "config.json",
                                                   "preprocessor_config.json", "vocab.json", "added_tokens.json")),
        )},
        "windows_cpu_settings": {"mfa_jobs": 1, "openmp_threads": 1, "openblas_threads": 1, "ctc_threads": 4},
        "recordings": [],
    }
    partial = run / "partial.json"
    for entry in cases:
        identifier = entry["id"]
        if not re.fullmatch("[A-Za-z0-9_-]+", identifier):
            raise ValueError(f"Invalid recording ID: {identifier}")
        folder = run / identifier
        folder.mkdir()
        audio, transcript = Path(entry["wav"]), Path(entry["transcript"])
        pcm = read_pcm(audio)
        text = transcript.read_text(encoding="utf-8").strip()
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text)]
        positions = [target_positions(case, sentences) for case in entry["targets"]]
        dictionary = folder / f"{identifier}.dict"
        run_logged([sys.executable, "-B", SCRIPTS / "prepare_mfa_dictionary.py", transcript,
                    arguments.mfa_dir / "english_us_arpa.dict", dictionary], folder / "dictionary.log", environment)
        baseline = analyze_variant(folder / "full", pcm, text, dictionary, arguments, environment)
        recording = {"id": identifier, "source_sha256": sha256(audio), "transcript_sha256": sha256(transcript),
                     "dictionary_sha256": sha256(dictionary), "evidence": []}
        for case, (sentence_index, position, local_position) in zip(entry["targets"], positions, strict=True):
            word, phone = case["word"], case["phone"]
            sentence_bounds = sample_interval(pcm, (case["sentence_start"], case["sentence_end"]))
            reference = sample_interval(pcm, case["reference"])
            if not sentence_bounds[0] <= reference[0] < reference[1] <= sentence_bounds[1]:
                raise ValueError("Reference must be inside the sentence excerpt")
            target_dir = folder / f"word-{position + 1}-{phone}"
            excerpt = analyze_variant(target_dir / "sentence", original_pcm(pcm, sentence_bounds),
                                      sentences[sentence_index], dictionary, arguments, environment,
                                      offset=sentence_bounds[0], required=False)
            start, end = (sample * SAMPLE_BYTES for sample in reference)
            muted_pcm = pcm[:start] + bytes(end - start) + pcm[end:]
            muted = analyze_variant(target_dir / "muted", muted_pcm, text, dictionary, arguments, environment, required=False)
            save_pcm(target_dir / "manual-or-earlier-reference.wav", original_pcm(pcm, reference))
            details = {**case, "reference_samples": reference, "variants": {}}
            for name, variant, index in (("full", baseline, position), ("sentence", excerpt, local_position),
                                         ("muted", muted, position)):
                compared = compare_target(variant, index, word, phone, reference, target_dir / name, pcm,
                                          required=name == "full")
                if name == "muted":
                    for engine in ("mfa", "ctc"):
                        if engine in compared:
                            interval = compared[engine]["original_sample_span"]
                            compared[engine]["muted_input_has_nonzero_samples"] = any(original_pcm(muted_pcm, interval))
                details["variants"][name] = compared
            recording["evidence"].append(details)
            print(f"Checked {identifier} {word} {phone}", flush=True)
        report["recordings"].append(recording)
        partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output = run / "acceptance.json"
    partial.replace(output)
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
