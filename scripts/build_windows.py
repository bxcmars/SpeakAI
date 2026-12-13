"""Build a private, portable Windows x64 test bundle using offline inputs only."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from .windows_app import ROOT, verify


def install(wheels, lock, target):
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--no-compile",
                    "--disable-pip-version-check", "--no-cache-dir", "--no-deps", "--require-hashes",
                    "--only-binary=:all:", "--find-links", str(wheels), "--target", str(target),
                    "-r", str(ROOT / "scripts" / lock)], check=True)
    # Console entry points can embed build-machine paths. The launcher uses modules.
    for name in ("bin", "Scripts"):
        if (target / name).is_dir():
            shutil.rmtree(target / name)


def runtime(bundle, wheels):
    base = Path(sys.base_prefix)
    metadata = json.loads(next((base / "conda-meta").glob("python-3.12.*.json")).read_text(encoding="utf-8"))
    target = bundle / "runtime"
    for name in metadata["files"]:
        rel = Path(name)
        if (rel.parts[0] not in {"Lib", "DLLs"} or rel.suffix not in {".py", ".pyd", ".txt", ".pem"}
                or set(rel.parts) & {"test", "tests", "site-packages", "idlelib", "tkinter", "ensurepip"}):
            continue
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / rel, target / rel)
    for name in ("python.exe", "python312.dll", "python3.dll", "LICENSE_PYTHON.txt", "zlib.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll",
                 "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "concrt140.dll"):
        shutil.copyfile(base / name, target / name)
    for name in ("ffi", "libcrypto-3-x64", "libssl-3-x64", "sqlite3", "liblzma", "libbz2", "libexpat"):
        shutil.copyfile(base / "Library/bin" / (name + ".dll"), target / (name + ".dll"))
    install(wheels, "windows-requirements.txt", target / "Lib/site-packages")
    install(ROOT / "local/models/pronunciada/downloads", "windows-reference.txt", bundle / "local/models/pronunciada/site")


def launcher(mode):
    return "\n".join([
        "@echo off", "setlocal", 'cd /d "%~dp0"', 'set "PYTHONPATH="', 'set "PYTHONHOME="',
        'set "PYTHONNOUSERSITE=1"', 'set "PYTHONUTF8=1"', 'set "PATH=%CD%\\runtime;%SystemRoot%\\System32;%SystemRoot%"',
        f'runtime\\python.exe -B -s -m scripts.windows_app {mode}', 'set "rc=%errorlevel%"',
        "pause" if mode else 'if not "%rc%"=="0" pause', "exit /b %rc%", "",
    ])


def build(bundle, wheels):
    assets = json.loads((ROOT / "scripts/windows-models.json").read_text(encoding="utf-8"))
    verify(ROOT, assets)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "server", "web/app", "web/recording-check"],
                                      cwd=ROOT).decode("utf-8").split("\0")
    sources = [ROOT / "scripts/windows_app.py", ROOT / "scripts/local_service.py", *(ROOT / asset for asset in assets)]
    for name in tracked:
        path = Path(name)
        if ((path.parent == Path("server") and path.suffix == ".py")
                or (path.parent in {Path("web/app"), Path("web/recording-check")}
                    and path.suffix in {".html", ".css", ".mjs", ".svg"})):
            sources.append(ROOT / name)
    for source in sources:
        dest = bundle / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    runtime(bundle, wheels)
    for command, mode in [("Check.cmd", "--check"), ("Start.cmd", "start"), ("Stop.cmd", "stop"), ("Restart.cmd", "restart")]:
        (bundle / command).write_text(launcher(mode), encoding="ascii", newline="\r\n")
    checksums = {}
    for path in sorted(bundle.rglob("*")):
        if path.is_file():
            with path.open("rb") as src:
                checksums[path.relative_to(bundle).as_posix()] = file_digest(src, "sha256").hexdigest()
    (bundle / "SHA256.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        parser.error("Run under the SpeakAI Windows x64 Python 3.12 Conda environment")
    out = ROOT / "local/dist"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        bundle = Path(folder) / "SpeakAI"
        build(bundle, args.wheels)
        archive = Path(folder) / "SpeakAI-Windows-x64.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as package:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    package.write(path, path.relative_to(folder))
        with archive.open("rb") as src:
            digest = file_digest(src, "sha256").hexdigest()
        result = archive.replace(out / archive.name)
        result.with_suffix(".zip.sha256").write_text(f"{digest}  {result.name}\n", encoding="ascii")
        print(result, digest)


if __name__ == "__main__":
    main()
