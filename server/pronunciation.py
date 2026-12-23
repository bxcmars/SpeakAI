"""Produce local phone candidates on a reading's saved PCM timeline."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import dropwhile
import json
import logging
from math import isfinite
from pathlib import Path
from threading import Lock
import wave

import numpy as np

from .asr import AsrUnavailable, MAX_SECONDS, RATE, TOKEN, model_asset_hash, model_asset_stamp, normalize_token, read_pcm_samples
from .pronunciation_calibration import ARTICLE_SCORE_SCOPE, SHORT_SENTENCE_SCOPE, evaluate_calibration, pipeline_signature
from .short_pronunciation import align_phone_runs
from .text import article_segments


BASIS = "hubert_ctc_word_window_v2"
SHORT_BASIS = "hubert_ctc_short_anchor_v1"
_LOGGER = logging.getLogger(__name__)
_VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
_CHUNK_SAMPLES = RATE * 8
_CONTEXT_SAMPLES = RATE * 240 // 1_000
_MIN_POSTERIOR = 0.55
_MIN_RMS = 10 ** (-55 / 20)
_SHORT_MAX_WORDS = 20
_SHORT_MAX_SAMPLES = 15 * RATE
_MESSAGES = {
    "no_word_windows": "没有可定位到原文和录音的词，暂时无法提供音素证据。",
    "no_dictionary_words": "本机词典未覆盖可定位的词，暂时无法提供音素证据。",
    "no_supported_phones": "这些词的录音片段缺少可用的音素候选。可以回听原录音。",
    "model_unavailable": "本机音素模型或词典不可用。录音和词句回放仍可使用。",
    "invalid_audio": "录音的 PCM 时间轴无法用于音素分析。",
    "analysis_failed": "本机音素分析运行失败。可以先回听原录音。",
}


def unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason, "message": _MESSAGES.get(reason, _MESSAGES["analysis_failed"]),
            "basis": BASIS, "phones": [], "scores": None, "score_status": "unavailable", "score_reason": reason,
            "score_exclusions": [reason],
            "coverage": {"target_words": 0, "timed_words": 0, "dictionary_words": 0, "words_with_evidence": 0}}


@dataclass(frozen=True)
class _Window:
    word_id: int
    text: str
    start_offset: int
    end_offset: int
    first: int
    last: int


@dataclass(frozen=True)
class _Observation:
    phone: str
    first: int
    last: int
    posterior: float
    rms: float


def _windows(timings, text, frames):
    result = []
    last_offset = last_sample = 0
    for timing in timings:
        try:
            word_id = timing["word_id"]
            start = timing["start_offset"]
            end = timing["end_offset"]
            word = timing["text"]
            first = round(timing["start_seconds"] * RATE)
            last = round(timing["end_seconds"] * RATE)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (type(word_id) is int and type(start) is type(end) is int
                and last_offset <= start < end <= len(text) and text[start:end] == word
                and TOKEN.fullmatch(word) and last_sample <= first < last <= frames
                and last - first <= RATE * 3):
            result.append(_Window(word_id, word, start, end, first, last))
            last_offset, last_sample = end, last
    return result


def _decode(probabilities, labels, starts, stride, samples, *, remove_dc=False):
    """Collapse the unforced greedy CTC path. Admit peaks with signal on their own PCM frame."""
    if not len(probabilities):
        return [], 0
    greedy = probabilities.argmax(axis=1)
    boundaries = np.r_[0, np.flatnonzero(np.diff(greedy)) + 1, len(greedy)]
    result, ignored = [], 0
    rms_for = np.std if remove_dc else lambda audio: np.sqrt(np.mean(audio ** 2))
    for first, end in zip(boundaries[:-1], boundaries[1:]):
        phone_id = greedy[first]
        phone = labels[phone_id]
        if phone.startswith(("[", "<")):
            ignored += int(phone != "[PAD]")
            continue
        scores = probabilities[first:end, phone_id]
        peak = first + scores.argmax()
        peak_audio = samples[starts[peak]:starts[peak] + stride]
        rms = float(rms_for(peak_audio))
        if scores.max() < _MIN_POSTERIOR or rms < _MIN_RMS:
            ignored += 1
            continue
        # Exclude low-signal or uncertain tails even when the peak is usable.
        usable = []
        for frame in range(first, end):
            audio = samples[starts[frame]:starts[frame] + stride]
            usable.append(probabilities[frame, phone_id] >= _MIN_POSTERIOR and rms_for(audio) >= _MIN_RMS)
        left, right = peak - first, peak - first
        while left > 0 and usable[left - 1]:
            left -= 1
        while right + 1 < len(usable) and usable[right + 1]:
            right += 1
        result.append(_Observation(phone, int(starts[first + left]), int(starts[first + right] + stride),
                                   float(scores.max()), rms))
    return result, ignored


def _edit_paths(expected, observed):
    """Return edit distance and the expected positions possible in any optimal alignment."""
    costs = [list(range(len(observed) + 1))]
    for i, target in enumerate(expected, 1):
        row = [i]
        for j, phone in enumerate(observed, 1):
            row.append(min(costs[-1][j] + 1, row[-1] + 1, costs[-1][j - 1] + (target != phone)))
        costs.append(row)

    choices = [set() for _ in observed]
    pending = [(len(expected), len(observed))]
    visited = set(pending)
    while pending:
        i, j = pending.pop()
        previous = []
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]):
            choices[j - 1].add((i - 1, expected[i - 1]))
            previous.append((i - 1, j - 1))
        if i and costs[i][j] == costs[i - 1][j] + 1:
            previous.append((i - 1, j))
        if j and costs[i][j] == costs[i][j - 1] + 1:
            choices[j - 1].add(None)
            previous.append((i, j - 1))
        for position in previous:
            if position not in visited:
                visited.add(position)
                pending.append(position)
    return costs[-1][-1], choices


def _evidence(window, variants, observations, ignored, sample_count):
    observed = [item.phone for item in observations]
    distances = [(_edit_paths(expected, observed), expected) for expected in variants]
    minimum = min(distance for (distance, _), _ in distances)
    best = [(choices, expected) for (distance, choices), expected in distances if distance == minimum]
    certain = []
    for index, observation in enumerate(observations):
        choices = set().union(*(paths[index] for paths, _ in best))
        if len(choices) == 1 and None not in choices:
            _, target = next(iter(choices))
            certain.append((target, observation))

    evidence, metrics = _paired_evidence(window, tuple(expected for _, expected in best), certain, sample_count)
    return evidence, metrics | {"unpaired": len(observations) - len(certain), "ignored": ignored}


def _paired_evidence(window, variants, certain, sample_count):
    evidence = []
    for target, observation in certain:
        start = max(0, observation.first - _CONTEXT_SAMPLES)
        end = min(sample_count, observation.last + _CONTEXT_SAMPLES)
        evidence.append({
            "word_id": window.word_id, "word": window.text, "start_offset": window.start_offset,
            "end_offset": window.end_offset, "expected_phone": target, "observed_phone": observation.phone,
            "start_seconds": observation.first / RATE, "end_seconds": observation.last / RATE,
            "context": {"start_sample": start, "end_sample": end, "start_seconds": start / RATE,
                        "end_seconds": end / RATE},
            "quality": "candidate", "posterior": round(observation.posterior, 4),
            "rms_dbfs": round(20 * np.log10(observation.rms), 1),
        })
    expected = min(variants, key=len)
    identical_variants = len(variants) == 1
    return evidence, {
        "target_phones": len(expected), "matched_target_positions": len(certain),
        "matches": sum(target == sample.phone for target, sample in certain),
        "vowel_targets": sum(phone in _VOWELS for phone in expected) if identical_variants else 0,
        "consonant_targets": sum(phone not in _VOWELS for phone in expected) if identical_variants else 0,
        "vowel_matches": sum(target in _VOWELS and target == sample.phone for target, sample in certain)
        if identical_variants else 0,
        "consonant_matches": sum(target not in _VOWELS and target == sample.phone for target, sample in certain)
        if identical_variants else 0,
    }


def _lexicon_weight(value):
    try:
        return isfinite(float(value))
    except ValueError:
        return False


class _HuBERT:
    def __init__(self, paths, hashes):
        import onnxruntime as ort

        model, vocabulary, extra_tokens, configuration, preprocessor, dictionary = paths
        tokens = json.loads(vocabulary.read_text(encoding="utf-8"))
        extras = json.loads(extra_tokens.read_text(encoding="utf-8"))
        config = json.loads(configuration.read_text(encoding="utf-8"))
        preprocessing = json.loads(preprocessor.read_text(encoding="utf-8"))
        by_index = {value: key for key, value in (tokens | extras).items()}
        if (set(by_index) != set(range(config["vocab_size"])) or tokens["[PAD]"] != config["pad_token_id"]
                or preprocessing["sampling_rate"] != RATE or not preprocessing["do_normalize"]):
            raise ValueError("Unexpected phone model labels or preprocessing")
        self.labels = tuple(by_index[index] for index in range(len(by_index)))
        self.stride = self.field = 1
        for kernel, stride in zip(config["conv_kernel"], config["conv_stride"], strict=True):
            self.field += (kernel - 1) * self.stride
            self.stride *= stride
        if (self.stride, self.field) != (320, 400):
            raise ValueError("Unexpected phone model time grid")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Expected one float32 phone model input")
        self.input = inputs[0].name
        self.dictionary = {}
        phonemes = {label for label in tokens if not label.startswith(("[", "<"))}
        with dictionary.open(encoding="utf-8") as source:
            for line in source:
                if not (parts := line.split()):
                    continue
                word, *fields = parts
                phones = tuple(value.rstrip("012") for value in dropwhile(_lexicon_weight, fields))
                if phones and phonemes.issuperset(phones):
                    self.dictionary.setdefault(word, []).append(phones)
        if not self.dictionary:
            raise ValueError("The phone dictionary is empty or incompatible")
        signature = sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
        self.identity = {"engine": "HuBERT phoneme CTC", "device": "cpu", "onnxruntime": ort.__version__,
                         "signature": signature, "assets_sha256": hashes, "stride_samples": self.stride,
                         "receptive_field_samples": self.field}

    def emissions(self, samples):
        signal = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
        logits, = self.session.run(["logits"], {self.input: signal[np.newaxis, :]})
        expected = 1 + (len(samples) - self.field) // self.stride
        if logits.shape != (1, expected, len(self.labels)) or not np.isfinite(logits).all():
            raise ValueError("Unexpected phone model output")
        probabilities = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)


class PronunciationAnalyzer:
    def __init__(self, local: Path):
        directory = local / "models/pronunciation"
        hubert = directory / "ctc/hubert-base-phoneme-en-onnx"
        self._paths = (*(hubert / name for name in (
            "hubert_phoneme_int8.onnx", "vocab.json", "added_tokens.json", "config.json", "preprocessor_config.json",
        )), directory / "mfa/english_us_arpa.dict")
        calibrations = local / "data/pronunciation"
        self._calibrations = {ARTICLE_SCORE_SCOPE: calibrations / "score-calibration.json",
                              SHORT_SENTENCE_SCOPE: calibrations / "short-sentence-calibration.json"}
        self._lock = Lock()
        self._model = self._stamp = None

    def _backend(self):
        stamp = model_asset_stamp(self._paths)
        if self._stamp != stamp:
            hashes = {asset.name: model_asset_hash(asset) for asset in self._paths}
            model = _HuBERT(self._paths, hashes)
            if model_asset_stamp(self._paths) != stamp:
                raise AsrUnavailable("Phone model files changed while loading")
            self._stamp, self._model = stamp, model
        return self._model

    def review_anchors(self, wav, candidates):
        """Look for contradictory timing after ambiguous edits, without forcing the transcript."""
        samples = read_pcm_samples(wav)
        with self._lock:
            model = self._backend()
            reviews = {}
            chunk_end = 0
            for index, word, left, right in candidates:
                variants = model.dictionary.get(word.text, ())
                if not variants or right - left > _CHUNK_SAMPLES / RATE or right * RATE > len(samples):
                    continue
                if round(right * RATE) > chunk_end:
                    origin = max(0, round(left * RATE) - _CONTEXT_SAMPLES, round(right * RATE) - _CHUNK_SAMPLES)
                    chunk_end = min(len(samples), origin + _CHUNK_SAMPLES)
                    probs = model.emissions(samples[origin:chunk_end])
                    starts = origin + (model.field - model.stride) // 2 + np.arange(len(probs)) * model.stride
                    observed, _ = _decode(probs, model.labels, starts, model.stride, samples, remove_dc=True)
                if evidence := _unsupported_anchor(word, variants, left, right, observed):
                    reviews[index] = evidence | {"model_signature": model.identity["signature"]}
            return reviews

    def analyze(self, wav: Path, report: dict, reference_text: str) -> dict:
        scope, scope_reason = _scope_for(report, reference_text)
        scope_data = {"score_scope": scope}
        target_words = _target_count(report, reference_text)
        result = unavailable("no_word_windows") | scope_data
        result["coverage"]["target_words"] = target_words
        timings = report.get("word_timings", [])
        if not timings:
            return result
        try:
            with wave.open(str(wav), "rb") as audio:
                frames = audio.getnframes()
                if ((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2)
                        or not 0 < frames <= MAX_SECONDS * RATE):
                    return unavailable("invalid_audio") | scope_data
                pcm = audio.readframes(frames)
            if len(pcm) != frames * 2:
                return unavailable("invalid_audio") | scope_data
        except (OSError, EOFError, wave.Error):
            return unavailable("invalid_audio") | scope_data

        scope, scope_reason = _scope_for(report, reference_text, frames)
        windows = _windows(timings, reference_text, frames)
        if scope == SHORT_SENTENCE_SCOPE and not scope_reason:
            windows = [window for window in windows
                       if report["start_offset"] <= window.start_offset and window.end_offset <= report["end_offset"]]
        result["coverage"]["timed_words"] = len(windows)
        if not windows:
            return result
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        with self._lock:
            try:
                model = self._backend()
            except Exception:
                _LOGGER.exception("Cannot load the local phone model")
                return unavailable("model_unavailable") | scope_data | {"coverage": result["coverage"]}
            try:
                return self._analyze(model, samples, windows, report, result["coverage"], scope, scope_reason,
                                     reference_text) | scope_data
            except Exception:
                _LOGGER.exception("Cannot produce local phone evidence")
                return unavailable("analysis_failed") | scope_data | {"coverage": result["coverage"]}

    def _analyze(self, model, samples, windows, reading_report, coverage, scope, scope_reason, reference_text):
        short = scope == SHORT_SENTENCE_SCOPE and not scope_reason
        basis = SHORT_BASIS if short else BASIS
        covered = [(window, tuple(dict.fromkeys(model.dictionary.get(normalize_token(window.text), ()))))
                   for window in windows]
        covered = [(window, variants) for window, variants in covered if variants]
        coverage["dictionary_words"] = len(covered)
        if not covered:
            return unavailable("no_dictionary_words") | {"coverage": coverage, "model": model.identity, "basis": basis}

        phones, totals = [], {}
        if short:
            evidence_by_word, extra = _short_evidence(model, samples, covered, reference_text, reading_report)
            totals.update(extra)
        else:
            evidence_by_word = _article_evidence(model, samples, covered)
        for evidence, metrics in evidence_by_word:
            coverage["words_with_evidence"] += bool(evidence)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0) + value
            phones.extend(evidence)

        if "target_phones" in totals:
            coverage.update(target_phones=totals["target_phones"], paired_phones=totals["matched_target_positions"],
                            unpaired_candidates=totals["unpaired"], suppressed_runs=totals["ignored"])
        if not phones:
            return unavailable("no_supported_phones") | {"coverage": coverage, "model": model.identity, "basis": basis}
        audio_url = reading_report.get("audio_url", "")
        prefix = audio_url.removesuffix("/audio") if audio_url.endswith("/audio") else None
        for number, evidence in enumerate(phones, start=1):
            evidence["id"] = number
            evidence["audio_url"] = f"{prefix}/phones/{number}/audio" if prefix else None
        result = {"status": "evidence", "reason": "acoustic_candidates", "basis": basis,
                  "message": "可回听本机模型给出的音素候选。标签含原文词典目标和录音中的模型预测。",
                  "phones": phones, "model": model.identity, "coverage": coverage, "scores": None,
                  "score_status": "unavailable", "score_reason": "calibration_required"}
        self._measure_scores(result, totals, reading_report, len(samples), scope=scope, scope_reason=scope_reason)
        return result

    def _measure_scores(self, result, totals, report, sample_count, *, scope=ARTICLE_SCORE_SCOPE, scope_reason=None):
        coverage = result["coverage"]
        if scope_reason:
            result.update(score_reason=scope_reason, score_exclusions=[scope_reason])
            return
        pause = report.get("pause_analysis") or {}
        pause_configuration = {key: pause.get(key) for key in ("basis", "minimum_seconds")}
        assumptions = pipeline_signature(result.get("basis", BASIS), result["model"], report.get("asr"), pause_configuration)
        result["calibration_pipeline"] = assumptions
        exclusions = _score_exclusions(coverage)
        if exclusions:
            result.update(score_reason="insufficient_acoustic_coverage", score_exclusions=exclusions)
            return
        features = _score_features(totals, pause, sample_count)
        result["calibration_features"] = features
        self._apply_calibration(result, scope, assumptions, features)

    def _apply_calibration(self, result, scope, pipeline, features):
        try:
            with self._calibrations[scope].open("rb") as source:
                payload = source.read(65537)
            if len(payload) > 65536:
                raise ValueError("Calibration metadata exceeds 64 KiB")
            calibration = json.loads(payload)
        except FileNotFoundError:
            result["score_reason"] = scope + "_calibration_required"
            return
        except (OSError, ValueError, RecursionError):
            result["score_reason"] = "invalid_calibration"
            return
        scores, reasons, status = evaluate_calibration(calibration, pipeline, features, scope=scope)
        result.update(score_reason=status, score_axis_reasons=reasons)
        if scores is not None:
            result.update(scores=scores, score_status="validated")


def _unsupported_anchor(word, variants, left, right, observed):
    expected = {phone for variant in variants for phone in variant}
    vowels = expected & _VOWELS
    runs = [(item.phone, (item.first + item.last) / (2 * RATE)) for item in observed]
    if (not vowels or not any(left <= t < word.start for _, t in runs)
            or not any(word.end <= t < right for _, t in runs)):
        return None
    # Nearby vowels can fall outside Whisper's word boundaries. A matching
    # vowel there, or any target phone inside the word, vetoes a review.
    padding = _CONTEXT_SAMPLES / RATE
    if any((word.start <= t < word.end and phone in expected)
           or (word.start - padding <= t < word.end + padding and phone in vowels) for phone, t in runs):
        return None
    return {"start_seconds": word.start, "end_seconds": word.end,
            "observed_phones": [phone for phone, t in runs if word.start <= t < word.end]}


def _article_evidence(model, samples, covered):
    offset = (model.field - model.stride) // 2
    position = 0
    while position < len(covered):
        first = max(0, covered[position][0].first - _CONTEXT_SAMPLES)
        limit = first + _CHUNK_SAMPLES
        end = position + 1
        while end < len(covered) and covered[end][0].last + _CONTEXT_SAMPLES <= limit:
            end += 1
        last = min(len(samples), covered[end - 1][0].last + _CONTEXT_SAMPLES)
        if last - first < model.field:
            break
        probabilities = model.emissions(samples[first:last])
        starts = first + offset + np.arange(len(probabilities)) * model.stride
        for window, variants in covered[position:end]:
            # Replay frames remain wholly within the source word window.
            mask = (window.first <= starts) & (starts + model.stride <= window.last)
            observed, ignored = _decode(probabilities[mask], model.labels, starts[mask], model.stride, samples)
            yield _evidence(window, variants, observed, ignored, len(samples))
        position = end


def _short_evidence(model, samples, covered, text, report):
    if len(samples) < model.field:
        return [], {}
    probabilities = model.emissions(samples)
    starts = (model.field - model.stride) // 2 + np.arange(len(probabilities)) * model.stride
    observed, ignored = _decode(probabilities, model.labels, starts, model.stride, samples, remove_dc=True)
    groups, unpaired = align_phone_runs(covered, observed, text, padding=_CONTEXT_SAMPLES, stride=model.stride,
                                        start_offset=report["start_offset"], end_offset=report["end_offset"])
    evidence = (_paired_evidence(window, variants, paired, len(samples))
                for (window, _), (variants, paired) in zip(covered, groups, strict=True))
    return evidence, {"unpaired": unpaired, "ignored": ignored}


def _scope_for(report, reference, sample_count=None):
    if report.get("scope") == "selection":
        return ARTICLE_SCORE_SCOPE, "selection_not_calibrated"
    if report.get("scope") != "sentence":
        return ARTICLE_SCORE_SCOPE, None
    start, end = report.get("start_offset"), report.get("end_offset")
    if (type(start) is int and type(end) is int
            and any((start, end) == (first, last) for kind, first, last in article_segments(reference) if kind == "sentence")
            and _target_count(report, reference) <= _SHORT_MAX_WORDS
            and (sample_count is None or sample_count <= _SHORT_MAX_SAMPLES)):
        return SHORT_SENTENCE_SCOPE, None
    return SHORT_SENTENCE_SCOPE, "short_sentence_out_of_scope"


def _score_exclusions(coverage):
    words, phones = coverage["target_words"], coverage.get("target_phones", 0)
    return [reason for reason, passes in (
        ("too_few_reference_words", words >= 5),
        ("insufficient_dictionary_coverage", coverage.get("dictionary_words", 0) >= .9 * words),
        ("insufficient_word_evidence", coverage.get("words_with_evidence", 0) >= .75 * words),
        ("too_few_target_phones", phones >= 16),
        ("insufficient_paired_phones", coverage.get("paired_phones", 0) >= .55 * phones),
    ) if not passes]


def _score_features(totals, pause, sample_count):
    target_phones = totals["target_phones"]
    paired = totals["matched_target_positions"]
    features = {"phone_agreement": totals["matches"] / (target_phones + totals["unpaired"])}
    for axis in ("vowel", "consonant"):
        count = totals[f"{axis}_targets"]
        if count >= 6:
            features[f"{axis}_agreement"] = totals[f"{axis}_matches"] / count
    speech = pause.get("speech_seconds")
    if (pause.get("basis") == "silero_vad_v6" and pause.get("status") == "measured"
            and type(speech) in (int, float) and 0 < speech <= sample_count / RATE):
        durations = [entry.get("duration_seconds") for entry in pause.get("pauses", [])]
        if all(type(value) in (int, float) and 0 < value <= sample_count / RATE for value in durations):
            gaps = sum(durations)
            if 0 <= gaps <= sample_count / RATE - speech + 1 / RATE and 0 < paired / speech <= 25:
                features.update(phone_rate=paired / (25 * speech), pause_share=gaps / (speech + gaps))
    return features


def _target_count(report, reference):
    if report.get("scope") in ("sentence", "selection"):
        start, end = report.get("start_offset"), report.get("end_offset")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(reference):
            return 0
        reference = reference[start:end]
    return len(TOKEN.findall(reference))
