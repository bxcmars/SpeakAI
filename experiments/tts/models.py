"""Prepare pinned reference voices once, then support offline experiments."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

LOCAL = Path(__file__).resolve().parents[2] / "local"
MODELS = LOCAL / "models" / "tts"
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en"
ASSETS = {
    "kokoro-v1.0.onnx": (f"{KOKORO}/kokoro-v1.0.onnx", "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a"),
    "voices-v1.0.bin": (f"{KOKORO}/voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}
for region, speaker, digest in [
    ("en_US", "lessac", "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"),
    ("en_GB", "alba", "401369c4a81d09fdd86c32c5c864440811dbdcc66466cde2d64f7133a66ad03b"),
]:
    name = f"{region}-{speaker}-medium.onnx"
    url = f"{PIPER}/{region}/{speaker}/medium/{name}"
    ASSETS[name] = (url, digest)
    ASSETS[name + ".json"] = (url + ".json", None)


def validate(path, name):
    if name.endswith(".json"):
        config = json.loads(path.read_text(encoding="utf-8"))
        if config["audio"]["sample_rate"] != 22050 or not config["phoneme_id_map"]:
            raise ValueError(f"Unexpected Piper configuration for {name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = ASSETS[name][1]
    if expected and digest != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return digest


def prepare():
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in ASSETS.items():
        target = MODELS / name
        if target.exists():
            try:
                validate(target, name)
                print("Cached:", name, flush=True)
                continue
            except (ValueError, KeyError, TypeError):
                print("Replacing invalid file:", name, flush=True)

        print("Downloading:", name, flush=True)
        with NamedTemporaryFile(dir=MODELS, delete=False) as temp:
            pending = Path(temp.name)
        try:
            with urlopen(url, timeout=90) as response, pending.open("wb") as output:
                shutil.copyfileobj(response, output)
            validate(pending, name)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)


if __name__ == "__main__":
    prepare()
