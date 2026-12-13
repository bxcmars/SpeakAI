"""Exploratory P01–03 decoder audit using the E031 cuts. No reference is sent to the model."""

from itertools import groupby
import json
import os
from pathlib import Path
import sys
import wave

from .bundle import ROOT, REVISION, digest, verify
from .worker import OUT, CrottcProvider, offline

CUTS = {"P01": (1.77, 2.36), "P02": (2.20, 2.98), "P03": (1.66, 2.26)}


def remove(source, target, begin, end):
    with wave.open(str(source), "rb") as orig, wave.open(str(target), "wb") as dest:
        if (orig.getframerate(), orig.getnchannels(), orig.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        start, stop = round(begin * 16000), round(end * 16000)
        if not 0 < start < stop < orig.getnframes():
            raise ValueError("Outside the recording")
        dest.setparams(orig.getparams())
        dest.writeframes(orig.readframes(start))
        orig.setpos(stop)
        dest.writeframes(orig.readframes(orig.getnframes() - stop))
        return orig.getnframes() - stop + start


class Probe(CrottcProvider):
    def _observe(self, module, inputs, logits):
        super()._observe(module, inputs, logits)
        self.trace.append(logits.detach().float().cpu())

    def audit(self, path, samples):
        import torch

        self.trace = []
        row = self.transcribe(path, samples)
        first, search = self.trace
        frames = search[0].double().log_softmax(-1)
        ids = frames.argmax(-1).tolist()
        greedy = [t for t, _ in groupby(ids) if t != 0]
        searcher = self.model.brain.hparams.test_search

        def cost(tokens):
            # A diagnostic likelihood under standard CTC on the same projection as beam
            # search. Keep silence and use no human labels, LM or length normalization.
            return float(torch.nn.functional.ctc_loss(
                frames[:, None, :], torch.tensor(tokens), [len(frames)], [len(tokens)],
                blank=0, reduction="sum"))

        row.update(identical_logits=torch.equal(first, search), maximum_difference=float((first-search).abs().max()),
                   blank_frames=ids.count(0), mean_blank=float(frames[:, 0].exp().mean()),
                   ctc_weight=searcher.ctc_weight, beam=searcher.beam_size, frames_seen=len(ids),
                   ctc_nll_main=cost(row["tokens"]), ctc_nll_greedy=cost(greedy),
                   greedy=[self.labels[i] for i in greedy], source_sha256=digest(path), revision=REVISION)
        return row


def main():
    offline()
    verify()
    folder, bundle = OUT.resolve(), ROOT.resolve()
    inputs = {r["id"]: r for r in json.loads((folder / "inputs.json").read_text(encoding="utf-8"))}
    paths = {k: Path(inputs[k]["wav"]).resolve() for k in CUTS}
    scratch = Path("local/cache/E032/runs/contrast")
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    sys.path.insert(0, str(bundle))
    import torch

    torch.set_num_threads(4)
    model = Probe(bundle, "cpu")
    with (folder / "contrast.jsonl").open("x", encoding="utf-8") as output:
        for key, path in paths.items():
            if digest(path) != inputs[key]["sha256"]:
                raise ValueError(key)
            target = folder / (key + "-cut.wav")
            size = remove(path, target, *CUTS[key])
            for name, src, n in [(key, path, inputs[key]["samples"]), (key + "-cut", target, size)]:
                row = model.audit(src, n)
                print(json.dumps(dict(row, id=name), allow_nan=False), file=output, flush=True)
                print(name, row["blank_frames"], row["frames_seen"], row["maximum_difference"],
                      row["ctc_nll_main"], row["ctc_nll_greedy"], flush=True)


if __name__ == "__main__":
    main()
