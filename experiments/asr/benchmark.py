"""Compare offline English ASR timing on SpeakAI's test recordings."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
from itertools import chain, groupby, pairwise
from math import ceil, floor
from pathlib import Path
from statistics import mean
from time import perf_counter
import csv
import json
import os
import platform
import re
import subprocess
import wave


ROOT = Path(__file__).resolve().parents[2]
RATE = 16000
THREADS = 4
BEAM = 5
CONTEXT_TAIL_SECONDS = 0.30
NEXT_SENTENCE_GUARD_SECONDS = 0.10
RECORDING_FORMATS = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm"}
ARTICLE = tuple("i usually read aloud after class it helps me notice the words i miss".split())
ALOUD = ARTICLE.index("aloud")
NOTICE = ARTICLE.index("notice")
FIRST_SENTENCE_LAST_WORD = ARTICLE.index("class")
OMISSION_READING = ARTICLE[:ALOUD] + ARTICLE[ALOUD + 1:]
DEFAULT_SAMPLES = ("R01", "R02")
CASES = {
    "R01": ARTICLE,
    "R02": OMISSION_READING,
    "R03": ARTICLE[:NOTICE] + ("count",) + ARTICLE[NOTICE + 1:],
    "R04": ARTICLE[:NOTICE + 1] + ARTICLE[NOTICE:],
    "R05": ARTICLE[:NOTICE] + ("quickly",) + ARTICLE[NOTICE:],
    "R06": OMISSION_READING,
}
TOKEN = re.compile(r"[a-zA-Z0-9]+(?:['’][a-zA-Z0-9]+)*")


@dataclass(frozen=True)
class Word:
    text: str
    start: float | None = None
    end: float | None = None

    def has_interval(self, duration):
        return self.start is not None and self.end is not None and 0 <= self.start < self.end <= duration


def tokens(text):
    return [token.lower().replace("’", "'") for token in TOKEN.findall(text)]


def timed_words(text, start=None, end=None):
    words = tokens(text)
    if len(words) == 1:
        return [Word(words[0], start, end)]
    return [Word(word) for word in words]


def align(reference, words):
    """Return minimum-cost edit operations and zero-based indices into both sequences."""
    costs = [list(range(len(words) + 1))]
    for i, expected in enumerate(reference, start=1):
        row = [i]
        for j, word in enumerate(words, start=1):
            row.append(min(costs[-1][j] + 1, row[-1] + 1,
                           costs[-1][j - 1] + (expected != word.text)))
        costs.append(row)

    edits = []
    i, j = len(reference), len(words)
    while i or j:
        if i and j:
            different = reference[i - 1] != words[j - 1].text
            if costs[i][j] == costs[i - 1][j - 1] + different:
                edits.append(("substituted" if different else "matched", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i and costs[i][j] == costs[i - 1][j] + 1:
            edits.append(("deleted", i - 1, None))
            i -= 1
        else:
            edits.append(("inserted", None, j - 1))
            j -= 1
    return edits[::-1]


def find_repetitions(words, article_edits, duration):
    matched = {recognized: reference for status, reference, recognized in article_edits
               if status == "matched"}
    repetitions = []
    for text, group in groupby(enumerate(words), key=lambda entry: entry[1].text):
        copies = list(group)
        if len(copies) < 2:
            continue
        reference_indices = [matched[index] for index, _ in copies if index in matched]
        timed = [word for _, word in copies]
        if (len(reference_indices) != 1 or not all(word.has_interval(duration) for word in timed)
                or any(left.end > right.start for left, right in pairwise(timed))):
            continue
        repetitions.append({
            "text": text,
            "reference_word_index": reference_indices[0] + 1,
            "recognized_word_indices": [index + 1 for index, _ in copies],
            "start": timed[0].start,
            "end": timed[-1].end,
        })
    return repetitions


def extend_context(context, matched, duration):
    next_sentence = matched.get(FIRST_SENTENCE_LAST_WORD + 1)
    if next_sentence and next_sentence.has_interval(duration):
        end = next_sentence.start - NEXT_SENTENCE_GUARD_SECONDS
    else:
        last_word = matched.get(FIRST_SENTENCE_LAST_WORD)
        if last_word is None or not last_word.has_interval(duration):
            return None
        end = last_word.end + CONTEXT_TAIL_SECONDS
    end = min(duration, end)
    if end <= context["end"]:
        return None
    return {**context, "end": end}


def evaluate(case, words, duration, annotations=None):
    spoken = CASES[case]
    spoken_edits = align(spoken, words)
    article_edits = align(ARTICLE, words)
    matched = {i: words[j] for status, i, j in article_edits if status == "matched"}
    aloud_status = next(status for status, i, _ in article_edits if i == ALOUD)
    left, right = matched.get(ALOUD - 1), matched.get(ALOUD + 1)
    context = None
    if (aloud_status == "deleted" and left and right and left.has_interval(duration)
            and right.has_interval(duration) and left.start < right.start and left.end <= right.end):
        context = {
            "start": left.start,
            "end": min(duration, right.end + CONTEXT_TAIL_SECONDS),
            "text": f"{left.text} {right.text}",
        }

    errors = {kind: sum(edit[0] == kind for edit in spoken_edits)
              for kind in ("deleted", "inserted", "substituted")}
    article_differences = [
        {
            "status": status,
            "reference_word_index": reference_index + 1 if reference_index is not None else None,
            "expected": ARTICLE[reference_index] if reference_index is not None else None,
            "recognized_word_index": recognized_index + 1 if recognized_index is not None else None,
            "recognized": words[recognized_index].text if recognized_index is not None else None,
        }
        for status, reference_index, recognized_index in article_edits
        if status != "matched"
    ]
    annotated = None
    if annotations:
        spans = {i + 1: words[j] for status, i, j in spoken_edits
                 if status == "matched" and words[j].has_interval(duration)}
        pairs = [(spans[i], span) for i, span in annotations.items() if i in spans]
        annotated = {
            "manual_word_count": len(annotations),
            "matched_timed_word_count": len(pairs),
            "coverage": len(pairs) / len(annotations),
            "start_mae_seconds": mean(abs(word.start - span[0]) for word, span in pairs) if pairs else None,
            "end_mae_seconds": mean(abs(word.end - span[1]) for word, span in pairs) if pairs else None,
        }
    return {
        "wer": sum(errors.values()) / len(spoken),
        "word_errors": errors,
        "article_differences": article_differences,
        "repetitions": find_repetitions(words, article_edits, duration),
        "recognized_word_count": len(words),
        "valid_word_interval_count": sum(word.has_interval(duration) for word in words),
        "annotated_boundaries": annotated,
        "aloud": {
            "status": aloud_status,
            "context": context,
            "extended_context": extend_context(context, matched, duration) if context else None,
        },
    }


def parse_cpp(payload):
    chunks = payload["transcription"]
    words = []
    for chunk in chunks:
        text = chunk["text"]
        offsets = chunk.get("offsets") or {}
        end = offsets.get("to")
        start = offsets.get("from")
        words.extend(timed_words(text, start / 1000 if start is not None else None,
                                 end / 1000 if end is not None else None))
    return " ".join(chunk["text"].strip() for chunk in chunks if chunk["text"].strip()), words


def required_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    return path


def recordings(directory, samples=DEFAULT_SAMPLES):
    if not directory.is_dir():
        raise ValueError(f"Recording folder does not exist: {directory}")
    found = {}
    for case in samples:
        matches = [path for path in directory.iterdir() if path.stem.upper() == case
                   and path.suffix.lower() in RECORDING_FORMATS and path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one {case} audio file in {directory}; found {len(matches)}")
        found[case] = required_file(matches[0])
    return found


def normalize(source, target):
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    samples = 0
    try:
        with av.open(str(source) if isinstance(source, Path) else source, mode="r") as container:
            if not container.streams.audio:
                raise ValueError(f"No audio track: {source}")
            with wave.open(str(target) if isinstance(target, Path) else target, "wb") as pcm:
                pcm.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                for frame in chain(container.decode(audio=0), (None,)):
                    if frame is not None:
                        frame.pts = None
                    for converted in resampler.resample(frame):
                        pcm.writeframesraw(converted.to_ndarray().astype("<i2", copy=False).tobytes())
                        samples += converted.samples
    except av.error.FFmpegError as error:
        raise ValueError(f"Could not decode {source}: {error}") from error
    if samples == 0:
        raise ValueError(f"Audio has no samples: {source}")
    return samples / RATE


def write_context(source, clip, context):
    with wave.open(source, "rb") as wav:
        rate = wav.getframerate()
        first = floor(context["start"] * rate)
        end = min(wav.getnframes(), ceil(context["end"] * rate))
        wav.setpos(first)
        frames = wav.readframes(end - first)
        with wave.open(clip, "wb") as output:
            output.setparams(wav.getparams())
            output.writeframes(frames)


def read_annotations(path, duration_by_case):
    annotations = {case: {} for case in CASES}
    if path is None:
        return annotations
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        for row in rows:
            case = row["sample_id"].strip().upper()
            if case not in CASES:
                raise ValueError(f"Unknown sample in {path}: {case}")
            if case not in duration_by_case:
                continue
            i = int(row["word_index"])
            start, end = float(row["start_seconds"]), float(row["end_seconds"])
            if not 1 <= i <= len(CASES[case]) or i in annotations[case]:
                raise ValueError(f"Invalid or repeated word index for {case}: {i}")
            if not 0 <= start < end <= duration_by_case[case]:
                raise ValueError(f"Invalid manual interval for {case}, word {i}: {start}–{end}")
            annotations[case][i] = (start, end)
    return annotations


def fingerprint(path):
    with path.open("rb") as stream:
        return {"file": path.name, "sha256": file_digest(stream, "sha256").hexdigest()}


def load_faster(model_path):
    from faster_whisper import WhisperModel

    started = perf_counter()
    model = WhisperModel(str(model_path), device="cpu", compute_type="float32",
                         cpu_threads=THREADS, local_files_only=True)
    return model, perf_counter() - started


def transcribe_faster(model, audio):
    import numpy as np

    started = perf_counter()
    with wave.open(str(audio) if isinstance(audio, Path) else audio, "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    stream, _ = model.transcribe(samples, language="en", beam_size=BEAM,
                                temperature=0.0, word_timestamps=True, vad_filter=False,
                                condition_on_previous_text=False)
    segments = list(stream)
    elapsed = perf_counter() - started
    words = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                words.extend(timed_words(word.word, float(word.start), float(word.end)))
        else:
            words.extend(timed_words(segment.text))
    return " ".join(segment.text.strip() for segment in segments), words, elapsed


def run_cpp(executable, model, audio, output):
    command = [str(executable), "-m", str(model), "-f", str(audio), "-l", "en",
               "-t", str(THREADS), "-bs", str(BEAM), "-ng", "-nf", "-mc", "0",
               "-ml", "1", "-sow", "-oj", "-of", str(output)]
    started = perf_counter()
    process = subprocess.run(command, capture_output=True, encoding="utf-8",
                             errors="replace", check=False)
    elapsed = perf_counter() - started
    log = output.with_suffix(".log")
    log.write_text(process.stderr + "\n" + process.stdout, encoding="utf-8")
    raw_json = output.with_suffix(".json")
    if process.returncode or not raw_json.is_file():
        raise RuntimeError(f"whisper-cli did not produce JSON (exit={process.returncode}); see {log}")
    transcript, words = parse_cpp(json.loads(raw_json.read_text(encoding="utf-8")))
    return transcript, words, elapsed, command


def evaluate_run(options, inputs):
    assets = options.assets_dir.resolve()
    models = assets / "models" / "asr"
    cpp_executable = (options.cpp_executable or assets / "tools" / "asr" / "whisper-cli.exe").resolve()
    cpp_model = models / "ggml-base.en.bin"
    faster_path = models / "faster-whisper-base.en"
    use_cpp = options.engine in ("whisper.cpp", "both")
    use_faster = options.engine in ("faster-whisper", "both")
    if use_cpp:
        required_file(cpp_executable)
        required_file(cpp_model)
    faster_files = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
    if use_faster:
        for name in faster_files:
            required_file(faster_path / name)

    os.environ["HF_HUB_OFFLINE"] = "1"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = (options.output_dir / run_id).resolve()
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    cases = {}
    durations = {}
    for case, source in inputs.items():
        audio = run / f"{case}.wav"
        durations[case] = normalize(source, audio)
        cases[case] = {"source": fingerprint(source), "pcm": fingerprint(audio),
                       "seconds": durations[case], "expected_spoken_words": CASES[case],
                       "recognition": {}}
    annotations = read_annotations(options.labels, durations)

    manifest = {"platform": platform.platform(), "python": platform.python_version(),
                "pyav": version("av"),
                "language": "en", "device": "cpu", "threads": THREADS, "beam_size": BEAM,
                "sample_rate_hz": RATE, "model_family": "Whisper base.en", "cases": cases}
    if use_faster:
        model, load_seconds = load_faster(faster_path)
        manifest["faster-whisper"] = {
            "version": version("faster-whisper"), "ctranslate2": version("ctranslate2"),
            "compute_type": "float32", "model_load_seconds": load_seconds,
            "files": [fingerprint(faster_path / name) for name in faster_files],
        }
        for case in cases:
            transcript, words, seconds = transcribe_faster(model, run / f"{case}.wav")
            cases[case]["recognition"]["faster-whisper"] = {
                "transcript": transcript, "words": [asdict(word) for word in words],
                "transcription_seconds": seconds,
                **evaluate(case, words, durations[case], annotations[case]),
            }
        del model
    if use_cpp:
        version_result = subprocess.run([str(cpp_executable), "--version"], capture_output=True,
                                        text=True, encoding="utf-8", errors="replace", check=False)
        manifest["whisper.cpp"] = {"version": (version_result.stdout + version_result.stderr).strip(),
                                   "files": [fingerprint(cpp_executable), fingerprint(cpp_model)]}
        for case in cases:
            transcript, words, seconds, command = run_cpp(
                cpp_executable, cpp_model, run / f"{case}.wav", run / f"{case}-whisper-cpp")
            cases[case]["recognition"]["whisper.cpp"] = {
                "transcript": transcript, "words": [asdict(word) for word in words],
                "process_seconds_including_load": seconds, "command": command,
                **evaluate(case, words, durations[case], annotations[case]),
            }
    for case, results in cases.items():
        for engine, recognition in results["recognition"].items():
            for field in ("context", "extended_context"):
                context = recognition["aloud"][field]
                if context is None:
                    continue
                name = f"{case}-{engine.replace('.', '-')}-{field.replace('_', '-')}.wav"
                with (run / f"{case}.wav").open("rb") as source, (run / name).open("wb") as clip:
                    write_context(source, clip, context)
                context["wav"] = name
    metrics = run / "metrics.json"
    metrics.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {metrics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "local" / "audio" / "asr" / "input")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "local")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "local" / "audio" / "asr" / "runs")
    parser.add_argument("--engine", choices=["faster-whisper", "whisper.cpp", "both"], default="both")
    parser.add_argument("--sample", choices=CASES, help="Run one sample. Defaults to R01 and R02.")
    parser.add_argument("--cpp-executable", type=Path, help="Use this executable if the archive has a nested folder.")
    parser.add_argument("--labels", type=Path, help="Optional CSV of manually checked word boundaries.")
    parser.add_argument("--check-inputs", action="store_true", help="Check that the selected recordings are present.")
    args = parser.parse_args()
    try:
        samples = (args.sample,) if args.sample else DEFAULT_SAMPLES
        inputs = recordings(args.input_dir, samples)
        if args.check_inputs:
            for case, path in inputs.items():
                print(f"{case}: {path.name} ({path.stat().st_size} bytes)")
        else:
            evaluate_run(args, inputs)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"ASR experiment: {error}\n")


if __name__ == "__main__":
    main()
