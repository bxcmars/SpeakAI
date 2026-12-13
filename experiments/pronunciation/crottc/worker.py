"""Offline study worker. This module is run only in the isolated CROTTC environment."""

import argparse
from base64 import b64encode
from itertools import groupby
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import wave

from .bundle import ROOT, REVISION, verify, digest
from .deadline import supervised

LOCAL = Path("local")
OUT = Path("local/reports/pronunciada/E032")
FRAMES = OUT.parent / "E033"
MAX_SAMPLES = 15 * 16000


def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise PermissionError("CROTTC inference is offline")


def offline():
    sys.addaudithook(block_network)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      HF_HUB_DISABLE_TELEMETRY="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
                      MPLBACKEND="Agg")


def extract_peaks(ids, probabilities, labels, samples, config):
    """Convert observed CTC runs to convolution support, not forced phoneme boundaries."""
    width = stride = 1
    for kernel, step in zip(config["conv_kernel"], config["conv_stride"], strict=True):
        width += (kernel - 1) * stride
        stride *= step
    if (width, stride) != (400, 320) or len(ids) != 1 + (samples - width) // stride:
        return None
    peaks, pos = [], 0
    for token, group in groupby(ids):
        end = pos + sum(1 for _ in group)
        if token not in (0, 42, 43) and labels[token] != "sil":
            peaks.append(dict(phone=labels[token].upper(), start=pos * stride / 16000,
                              end=((end - 1) * stride + width) / 16000,
                              peak=max(probabilities[pos:end])))
        pos = end
    return peaks


class CrottcProvider:
    def __init__(self, bundle, device):
        import custom_interface

        self.model = custom_interface.from_pretrained(bundle, device=device)
        self.labels = self.model.label_encoder.decode_ndim(list(range(44)))
        self.config = json.loads((bundle / "wavlm/config.json").read_text())
        self.frames = []
        # The projection is called in two code paths. Retain only
        # confidence from a tensor matching the wrapper's actual argmax.
        self.handle = self.model.brain.modules.ctc_lin.register_forward_hook(self._observe)

    def _observe(self, module, inputs, logits):
        self.frames.append(logits.detach())

    def emissions(self, path, samples, capture=False):
        """Time the pinned no-GT frame branch by itself. Not a replacement for transcribe_file."""
        import torch
        import torchaudio

        self.frames.clear()
        with torch.inference_mode():
            wav, rate = torchaudio.load(str(path))
            if rate != 16000 or tuple(wav.shape) != (1, samples):
                raise ValueError("Expected a prepared mono 16 kHz recording")
            brain = self.model.brain
            modules = brain.modules
            features = modules.perceived_ssl(wav.float().to(self.model.device))
            if features.ndim == 4:
                features = features[brain.hparams.preceived_ssl_emb_layer]
            projected = modules.enc(features)
            if hasattr(modules, "ConformerEncoder"):
                projected, _ = modules.ConformerEncoder(projected)
            logits = modules.ctc_lin(projected)
            confidence, labels = logits[0].float().softmax(-1).max(-1)
            peaks = extract_peaks(labels.tolist(), confidence.tolist(), self.labels, samples, self.config)
        self.frames.clear()
        if not peaks or logits.shape[-1] != 44 or not torch.isfinite(logits).all():
            raise ValueError("Invalid frame geometry, logits or empty CTC path")
        row = dict(frames=list(logits.shape), peaks=peaks)
        if capture:
            values = logits[0].float().cpu().numpy().astype("<f4", copy=False)
            row["logits_f32"] = b64encode(values.tobytes()).decode("ascii")
        return row

    def transcribe(self, path, samples):
        self.frames.clear()
        result = self.model.transcribe_file(path)
        sequence, = result["sequence_text"]
        row = dict(sequence=sequence, tokens=result["sequence_tokens"][0],
                   raw_keys=sorted(result), frames=None, peaks=None)
        if not sequence.strip():
            raise ValueError("Empty sequence")
        ids = result.get("ctc_argmax_tokens", [[]])[0]
        row["frames"] = result.get("logits_shape")
        row["ctc_paths"] = []
        for frame in self.frames:
            if frame.ndim != 3 or frame.shape[0] != 1 or frame.shape[2] != 44:
                continue
            confidence, path = frame[0].float().softmax(-1).max(-1)
            tokens = path.tolist()
            row["ctc_paths"].append({"wrapper": tokens == ids,
                                     "sequence": [self.labels[i] for i, _ in groupby(tokens)
                                                  if i not in (0, 9, 42, 43)]})
            if tokens == ids and row["frames"] == [1, len(ids), 44] and row["peaks"] is None:
                row["peaks"] = extract_peaks(ids, confidence.tolist(), self.labels, samples, self.config)
        self.frames.clear()
        return row


def select_ids(cases, mode):
    public = [k for k, r in cases.items() if r["reference"] and not k.startswith("P05")]
    if mode == "public":
        return public
    ids = [k for k in ("P01", "P02", "P03", "P04", "P06") if k in cases]
    if mode == "quick":
        return (ids or public)[:1]
    windows = [k for k in cases if k.startswith("P05-")]
    if ids and not windows:
        raise ValueError("Private benchmark requires approved P05 windows")
    ids.extend(windows)
    if mode == "all":
        ids.extend(public)
    return ids


def check_clip(path, samples):
    with wave.open(str(path), "rb") as audio:
        if (not 400 <= samples <= MAX_SAMPLES or audio.getnframes() != samples
                or (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2)):
            raise ValueError("Expected a short mono PCM16 clip at 16 kHz (maximum 15 s)")


def checked_sources(cases, ids):
    windows = {k for k in ids if k.startswith("P05")}
    if windows:
        audit = OUT.parent / "E031-audit/P05.json"
        article = json.loads(audit.read_text(encoding="utf-8"))["article"]
        spans = {f"P05-{i:02d}": w["end_sample"] - w["start_sample"]
                 for i, w in enumerate(article["windows"]) if w["status"] == "scored"}
        if windows != spans.keys():
            raise ValueError("Require exactly the scored P05 windows")
    sources = {}
    for key in ids:
        item = cases[key]
        path = Path(item["wav"]).resolve()
        if not path.is_relative_to(LOCAL.resolve()) or path.suffix.lower() != ".wav":
            raise ValueError(key)
        if key in windows and (item["samples"] != spans[key] or path != (OUT / (key + ".wav")).resolve()):
            raise ValueError("Wrong P05 window")
        check_clip(path, item["samples"])
        if digest(path) != item["sha256"]:
            raise ValueError("PCM source changed")
        sources[key] = (path, item["samples"], item["sha256"])
    return sources


def initialize(device, sources, scratch, frames_only, capture):
    offline()
    verify()
    bundle = ROOT.resolve()
    os.chdir(scratch)
    sys.path.insert(0, str(bundle))
    import psutil
    import torch

    torch.set_num_threads(4)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    loaded = perf_counter()
    provider = CrottcProvider(bundle, device)
    if cuda:
        torch.cuda.synchronize()
    meta = dict(device=device, revision=REVISION, load_s=perf_counter() - loaded,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name() if cuda else None,
                load_gpu_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                labels=provider.labels, offline=True, frames_only=frames_only, capture=capture)

    def infer(key):
        path, size, checksum = sources[key]
        if digest(path) != checksum:
            raise ValueError("PCM source changed")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        before = perf_counter()
        result = (provider.emissions(path, size, capture) if frames_only
                  else provider.transcribe(path, size))
        if cuda:
            torch.cuda.synchronize()
        mem = process.memory_info()
        result.update(elapsed_s=perf_counter() - before, peak_rss=getattr(mem, "peak_wset", mem.rss),
                      peak_gpu=torch.cuda.max_memory_allocated() if cuda else None)
        return result

    return meta, infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda:0"))
    parser.add_argument("run", help="New local output stem")
    parser.add_argument("--set", choices=("quick", "bench", "public", "all"), default="quick")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frames-only", action="store_true", help="E032 latency probe")
    mode.add_argument("--capture", action="store_true", help="E033 direct CTC with all frame logits")
    parser.add_argument("--timeout", type=float, default=30, help="Seconds per clip including serialization")
    parser.add_argument("--startup", type=float, default=150, help="Seconds per model initialization")
    args = parser.parse_args()
    if not args.run.replace("-", "").isalnum():
        parser.error("Use a simple run name")
    manifest = json.loads((OUT / "inputs.json").read_text(encoding="utf-8"))
    cases = {r["id"]: r for r in manifest}
    ids = select_ids(cases, args.set)
    if not ids or len(cases) != len(manifest) or len(ids) != len(set(ids)):
        parser.error("Empty selection or duplicate input ID")
    folder = FRAMES if args.capture else OUT
    folder.mkdir(parents=True, exist_ok=True)
    scratch = Path("local/cache") / folder.name / "runs" / args.run
    scratch.mkdir(parents=True, exist_ok=True)
    config = dict(device=args.device, sources=checked_sources(cases, ids), scratch=scratch.resolve(),
                  frames_only=args.frames_only or args.capture, capture=args.capture)
    failures = 0
    with (folder / (args.run + ".jsonl")).open("x", encoding="utf-8") as output:
        stream = supervised(initialize, config, ids, scratch.resolve(), startup=args.startup,
                            timeout=args.timeout)
        for index, (key, result) in enumerate(stream):
            if result["meta"]:
                print(json.dumps(result["meta"]), flush=True)
            result.update(id=key, sha256=cases[key]["sha256"])
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
            failures += int("failed" in result)
            if index % 20 == 0 or key.startswith("P") or "failed" in result:
                print(index + 1, key, round(result["elapsed_s"], 3), result.get("frames"),
                      result.get("failed", result.get("sequence", "")[:80]), flush=True)
    if failures:
        raise SystemExit(f"{failures} failed clip(s), retained completed rows")


if __name__ == "__main__":
    main()
