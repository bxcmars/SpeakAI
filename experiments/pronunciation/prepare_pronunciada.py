"""Prepare the pinned Windows/Python 3.12 Pronunciada shadow assets in local/."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from server.pronunciada_provider import MODEL, RELEASE, SHA256


WHEELS = {
    ("pronunciada", RELEASE): ("pronunciada-1.3.0-py3-none-any.whl", "5207edb42a2546ea9fe7e3cc72041549a05bc2a0c2722e250a9dc4255d14e9d8"),
    ("kaldi-native-fbank", "1.23.3"): ("kaldi_native_fbank-1.23.3-cp312-cp312-win_amd64.whl", "078b0b05925212ac43d1dc6a47af16f3a27c56bcd11f718a52d3943e4fbe174f"),
}
_MODEL_URL = f"https://huggingface.co/anyspeech/{MODEL}/resolve/dfe87c97662606fa6db90ad06f627d4363314744/model.fp16.onnx"


def _digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _wheel_url(package, release, filename, expected):
    with urlopen(f"https://pypi.org/pypi/{package}/{release}/json", timeout=30) as response:
        rows = json.load(response)["urls"]
    return next(row["url"] for row in rows if row["filename"] == filename and row["digests"]["sha256"] == expected)


def _prepare(path, expected, get_url, verify_only):
    if path.is_file():
        if _digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        print(f"Verified {path.name}")
        return
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", prefix=path.name + ".", suffix=".part", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            with urlopen(get_url(), timeout=60) as source:
                shutil.copyfileobj(source, output)
            output.close()
            if _digest(temporary) != expected:
                raise ValueError(f"Downloaded SHA-256 mismatch: {path}")
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    print(f"Verified {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("local/models/pronunciada"))
    parser.add_argument("--verify-only", action="store_true", help="check archive files without network or installation")
    args = parser.parse_args()
    if not args.verify_only and (sys.platform != "win32" or sys.version_info[:2] != (3, 12)):
        parser.error("Installation targets Windows x64 with SpeakAI Python 3.12")
    downloads = []
    for (package, release), (filename, expected) in WHEELS.items():
        wheel = args.cache / "downloads" / filename
        _prepare(wheel, expected, lambda: _wheel_url(package, release, filename, expected), args.verify_only)
        downloads.append(str(wheel))
    _prepare(args.cache / "models" / MODEL / "model.fp16.onnx", SHA256, lambda: _MODEL_URL, args.verify_only)
    if not args.verify_only:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target",
                        str(args.cache / "site"), *downloads], check=True)


if __name__ == "__main__":
    main()
