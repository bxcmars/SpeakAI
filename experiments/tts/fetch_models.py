"""Prepare the local model files before running the offline benchmark."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from benchmark import MODELS, VOICES, assets_for, inspect_asset


def download(asset, root):
    destination = root / asset["file"]
    if destination.is_file():
        try:
            existing = inspect_asset(asset, destination)
        except ValueError as exc:
            print(f"Refreshing local file: {exc}", flush=True)
        else:
            print(f"Already present: {destination}", flush=True)
            return existing

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {destination}", flush=True)
    temporary = None
    try:
        size = 0
        with urlopen(asset["url"], timeout=90) as response, NamedTemporaryFile(
            dir=destination.parent, suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
                size += len(chunk)
            expected_size = response.headers.get("Content-Length")
        if not size or (expected_size and int(expected_size) != size):
            raise ValueError(f"Incomplete download: {asset['file']}")
        record = inspect_asset(asset, temporary)
        temporary.replace(destination)
        return record
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    for engine in VOICES:
        for asset in assets_for(engine):
            try:
                record = download(asset, args.models)
            except (OSError, ValueError) as exc:
                parser.exit(1, f"Download failed for {asset['file']}: {exc}\n")
            print(f"{record['file']}: {record['bytes']} bytes, SHA-256 {record['sha256']}")


if __name__ == "__main__":
    main()
