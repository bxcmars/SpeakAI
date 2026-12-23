from pathlib import Path
import hashlib
import os
import shutil

source = Path(__file__).resolve().parents[1] / "experiments/acoustic-research"
target = Path(os.environ.get("SPEAKAI_LOCAL_DIR") or source.parents[1] / "local") / "acoustic-research"


def main():
    paths = [f for f in source.rglob("*") if f.suffix in {".py", ".json", ".md"} and f != source/"README.md"]
    # Preflight the whole bundle before writing into an existing lab.
    pending = []
    for path in paths:
        dest = target / path.relative_to(source)
        if dest.exists():
            if path.read_bytes() != dest.read_bytes():
                raise SystemExit(f"Different local source, preserved: {dest}")
        else:
            pending.append((path, dest))
    for path, dest in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
    print(f"Verified {len(paths)} source files, installed {len(pending)} into {target}")
    lab = target / "R003"
    for name, digest in [("passage34/transfer44/bridge.json", "f32803ad74dfa2eea6d97b640c8388a75947e33cd1287a8e112abe96c9a6841c")]:
        f = lab / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed local parameters: {name}")
    print("Run coach.py --verify and passage44.py verify to validate local assets.")


if __name__ == "__main__":
    main()
