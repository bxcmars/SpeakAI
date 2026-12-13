"""Offline study worker. This module is run only in the isolated CROTTC environment."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from .bundle import ROOT, REVISION, verify, digest

OUT = Path("local/reports/pronunciada/E032")


def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise PermissionError("E032 inference is offline")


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

    def emissions(self, path, samples):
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
        return dict(frames=list(logits.shape), peaks=peaks)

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


def select_ids(cases, mode, include_whole=False):
    if mode == "public":
        return [key for key, r in cases.items() if r["reference"]]
    ids = [k for k in ("P01", "P02", "P03", "P04", "P06") if k in cases]
    if mode == "quick":
        return (ids or [k for k in cases if k != "P05"])[:1]
    ids.extend(k for k in cases if k.startswith("P05-"))
    if mode == "all":
        ids.extend(k for k in cases if k not in ids and k != "P05")
    if include_whole and "P05" in cases:
        ids.append("P05")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda:0"))
    parser.add_argument("run", help="New output stem under local/reports/pronunciada/E032")
    parser.add_argument("--set", choices=("quick", "bench", "public", "all"), default="quick")
    parser.add_argument("--frames-only", action="store_true", help="Exploratory latency probe only")
    parser.add_argument("--include-whole", action="store_true",
                        help="Also run unwindowed P05. May require over an hour and exhaust GPU memory.")
    args = parser.parse_args()
    if not args.run.replace("-", "").isalnum():
        parser.error("Use a simple run name")
    start = perf_counter()
    folder = OUT.resolve()
    dest = folder / (args.run + ".jsonl")
    manifest = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    cases = {r["id"]: r for r in manifest}
    ids = select_ids(cases, args.set, args.include_whole)
    if not ids or len(cases) != len(manifest):
        parser.error("Empty selection or duplicate input ID")
    bundle = ROOT.resolve()
    offline()
    verify()
    files = {r["id"]: Path(r["wav"]).resolve() for r in manifest}
    for key, path in files.items():
        if not path.is_relative_to(Path("local").resolve()) or path.suffix.lower() != ".wav":
            raise ValueError(key)
    scratch = Path("local/cache/E032/runs") / args.run
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    sys.path.insert(0, str(bundle))
    import psutil
    import torch

    torch.set_num_threads(4)
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    loaded = perf_counter()
    provider = CrottcProvider(bundle, args.device)
    if cuda:
        torch.cuda.synchronize()
    meta = dict(device=args.device, revision=REVISION, load_s=perf_counter() - loaded,
                startup_s=perf_counter() - start, torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if cuda else None,
                load_gpu_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                labels=provider.labels, offline=True, frames_only=args.frames_only)
    print(json.dumps(meta), flush=True)
    with dest.open("x", encoding="utf-8") as output:
        for index, key in enumerate(ids):
            source = cases[key]
            if digest(files[key]) != source["sha256"]:
                raise ValueError("PCM source changed")
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            before = perf_counter()
            try:
                infer = provider.emissions if args.frames_only else provider.transcribe
                result = infer(files[key], source["samples"])
                if cuda:
                    torch.cuda.synchronize()
            except Exception as error:
                import traceback
                traceback.print_exc()
                result = {"failed": type(error).__name__}
                if args.set == "quick":
                    raise
            mem = process.memory_info()
            result.update(id=key, sha256=source["sha256"], elapsed_s=perf_counter() - before,
                          peak_rss=getattr(mem, "peak_wset", mem.rss),
                          peak_gpu=torch.cuda.max_memory_allocated() if cuda else None,
                          meta=meta if index == 0 else None)
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
            if index % 20 == 0 or key.startswith("P") or "failed" in result:
                print(index + 1, key, round(result["elapsed_s"], 3), result.get("frames"),
                      result.get("sequence", "")[:80], flush=True)
            if index == 0 and "failed" in result:
                raise RuntimeError("Cannot initialize decoder")


if __name__ == "__main__":
    main()
