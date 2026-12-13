"""Fixed upstream inference bundle. Validate source, YAML, encoder and both checkpoints."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

REVISION = "9149e5107b3332b9aa3f5573f6328a4e312006ad"
SOURCE = f"https://huggingface.co/Haopeng/CROTTC-IF-l2-arctic/resolve/{REVISION}"
ROOT = Path("local/models/crottc-if")
HASHES = json.loads(Path(__file__).with_name("bundle-sha256.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(download=False):
    from tempfile import NamedTemporaryFile

    for relative, expected in HASHES.items():
        target = ROOT / relative
        if not target.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(relative)
        if download and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                part = Path(stream.name)
                try:
                    with urlopen(f"{SOURCE}/{relative}", timeout=150) as source:
                        shutil.copyfileobj(source, stream, length=1024 * 1024)
                    stream.close()
                    if digest(part) != expected:
                        raise ValueError(f"Wrong downloaded digest for {relative}")
                    part.replace(target)
                finally:
                    stream.close()
                    part.unlink(missing_ok=True)
        if digest(target) != expected:
            raise ValueError(f"Wrong cached digest for {relative}")
    extras = [p for p in ROOT.rglob("*") if p.is_file() and p.relative_to(ROOT).as_posix() not in HASHES]
    if extras:
        raise ValueError(f"Unexpected bundle file: {extras[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    verify(parser.parse_args().download)
    print(f"Verified {len(HASHES)} files at {REVISION}")
