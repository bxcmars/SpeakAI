"""Run an offline HuBERT phoneme CTC alignment on recordings of one transcript."""

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
import wave

import numpy as np
import onnxruntime as ort

from prepare_mfa_dictionary import transcript_words


def dictionary_targets(transcript, dictionary):
    words = transcript_words(transcript.read_text(encoding="utf-8"))
    entries = defaultdict(list)
    with dictionary.open(encoding="utf-8") as source:
        for line in source:
            word, probability, _, _, _, pronunciation = line.rstrip().split("\t")
            phones = [phone.rstrip("012") for phone in pronunciation.split()]
            entries[word].append((float(probability), phones))

    target_words = []
    for index, word in enumerate(words):
        options = entries[word]
        if not options:
            raise ValueError(f"No pronunciation for {word!r}")
        if word == "read" and index > 0 and words[index - 1] == "usually":
            phones = ["R", "IY", "D"]
            if not any(candidate == phones for _, candidate in options):
                raise ValueError("The dictionary is missing the present-tense pronunciation of read")
        else:
            _, phones = max(options, key=lambda entry: entry[0])
        target_words.append((word, phones))
    return target_words


def ctc_path(log_probs, target, blank):
    """Return the state index per frame for the best standard CTC path."""
    if not target or not len(log_probs):
        raise ValueError("CTC requires a nonempty target and emissions")
    states = np.full(len(target) * 2 + 1, blank)
    states[1::2] = target
    indices = np.arange(len(states))
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    scores = np.full(len(states), -np.inf)
    scores[:2] = log_probs[0, states[:2]]
    back = np.zeros((len(log_probs), len(states)), dtype=np.uint8)

    for frame in range(1, len(log_probs)):
        advance = np.r_[-np.inf, scores[:-1]]
        skip = np.r_[-np.inf, -np.inf, scores[:-2]]
        skip[~can_skip] = -np.inf
        choices = np.stack((scores, advance, skip))
        steps = choices.argmax(axis=0)
        back[frame] = steps
        scores = choices[steps, indices] + log_probs[frame, states]

    state = len(states) - 2 + int(scores[-1] > scores[-2])
    if not np.isfinite(scores[state]):
        raise ValueError("No CTC path reaches the end of the transcript")
    path = np.empty(len(log_probs), dtype=int)
    for frame in range(len(log_probs) - 1, -1, -1):
        path[frame] = state
        state -= int(back[frame, state])
    return path


def summarize_frames(log_probs, path, words, tokens, labels, sample_rate, stride, field):
    offset = (field - stride) // 2
    greedy = log_probs.argmax(axis=1)
    result = []
    token_index = 0
    for word, pronunciation in words:
        intervals = []
        for phone in pronunciation:
            frames = np.flatnonzero(path == 2 * token_index + 1)
            first, end = int(frames[0]), int(frames[-1]) + 1
            sample_span = (offset + first * stride, offset + end * stride)
            phone_probabilities = np.exp(log_probs[frames, tokens[phone]])
            intervals.append({
                "phone": phone,
                "sample_span": sample_span,
                "seconds": [sample / sample_rate for sample in sample_span],
                "greedy_phones_in_span": [labels[index] for index in greedy[frames]],
                "peak_phone_posterior": round(float(phone_probabilities.max()), 5),
            })
            token_index += 1
        result.append({"word": word, "phones": intervals})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("local/audio/pronunciation/alignment"))
    args = parser.parse_args()
    model = args.model_dir / "hubert_phoneme_int8.onnx"
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((args.model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    tokens = json.loads((args.model_dir / "vocab.json").read_text(encoding="utf-8"))
    extra_tokens = json.loads((args.model_dir / "added_tokens.json").read_text(encoding="utf-8"))
    labels = {index: label for label, index in (tokens | extra_tokens).items()}
    blank = config["pad_token_id"]
    if blank != tokens["[PAD]"] or set(labels) != set(range(config["vocab_size"])):
        raise ValueError("Unexpected blank or output classes in the pinned HuBERT configuration")
    sample_rate = preprocessing["sampling_rate"]
    if not preprocessing["do_normalize"]:
        raise ValueError("Expected the normalized HuBERT waveform input")
    stride, field = 1, 1
    for kernel, step in zip(config["conv_kernel"], config["conv_stride"], strict=True):
        field += (kernel - 1) * stride
        stride *= step

    words = dictionary_targets(args.transcript, args.dictionary)
    target = [tokens[phone] for _, pronunciation in words for phone in pronunciation]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    started = perf_counter()
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    load_seconds = perf_counter() - started
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)":
        raise ValueError("Expected one float32 audio model input")
    report = {
        "model": model.as_posix(),
        "onnxruntime": ort.__version__,
        "providers": session.get_providers(),
        "threads": options.intra_op_num_threads,
        "load_seconds": round(load_seconds, 4),
        "sample_rate": sample_rate,
        "stride_samples": stride,
        "receptive_field_samples": field,
        "blank_id": blank,
        "output_classes": len(labels),
        "samples": [],
    }
    for recording in args.recordings:
        with recording.open("rb") as source:
            input_hash = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            with wave.open(source, "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (sample_rate, 1, 2):
                    raise ValueError(f"Expected mono PCM16 WAV at {sample_rate} Hz: {recording}")
                signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32)
        signal /= 32768
        signal = (signal - signal.mean()) / np.sqrt(signal.var() + 1e-7)
        started = perf_counter()
        logits, = session.run(["logits"], {inputs[0].name: signal[np.newaxis, :]})
        inference_seconds = perf_counter() - started
        expected_frames = 1 + (signal.size - field) // stride
        if logits.shape != (1, expected_frames, len(labels)):
            raise ValueError(f"Unexpected HuBERT output shape: {logits.shape}")
        log_probs = logits[0] - logits[0].max(axis=1, keepdims=True)
        log_probs -= np.log(np.exp(log_probs).sum(axis=1, keepdims=True))
        started = perf_counter()
        path = ctc_path(log_probs, target, blank)
        alignment_seconds = perf_counter() - started
        report["samples"].append({
            "input": recording.as_posix(),
            "input_sha256": input_hash,
            "inference_seconds": round(inference_seconds, 4),
            "alignment_seconds": round(alignment_seconds, 4),
            "words": summarize_frames(log_probs, path, words, tokens, labels, sample_rate, stride, field),
        })

    run = args.output / f"ctc-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    path = run / "metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {path.resolve()}")


if __name__ == "__main__":
    main()
