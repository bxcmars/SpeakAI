"""Activate one tested Git snapshot at an existing SpeakAI installation."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .local_service import ROOT, manage


def write_atomic(path, content):
    temporary = path.with_suffix(".new")
    temporary.write_bytes(content)
    temporary.replace(path)


def activate(project):
    data = project / "local"
    if not (data / "models").is_dir() or not (project / "server/main.py").is_file():
        raise SystemExit("请选择已有的 SpeakAI 项目根目录。")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    if git("status", "--porcelain"):
        raise SystemExit("请从干净的已验收提交更新。")
    version = git("rev-parse", "HEAD").decode().strip()
    archive = git("archive", "--format=zip", version, "server", "web", "scripts/local_service.py",
                  "scripts/start-local.ps1", "SpeakAI.cmd")
    release = data / "releases" / version
    release.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(archive)) as package:
        if not release.exists():
            with TemporaryDirectory(dir=release.parent) as tmp:
                staging = Path(tmp) / "app"
                package.extractall(staging)
                staging.rename(release)
        for file in package.infolist():
            if not file.is_dir() and (release / file.filename).read_bytes() != package.read(file):
                raise SystemExit(f"版本文件校验失败 {file.filename}")

    runtime = data / "runtime"
    runtime.mkdir(exist_ok=True)
    current = runtime / "current.txt"
    files = {project / name: (release / name).read_bytes() for name in ("SpeakAI.cmd", "scripts/start-local.ps1")}
    files[runtime / "python.txt"] = sys.executable.encode("utf8")
    files[current] = version.encode("ascii")
    previous = {file: file.read_bytes() if file.exists() else None for file in files}
    manage("status", data)
    try:
        for file, content in files.items():
            write_atomic(file, content)
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(project / "scripts/start-local.ps1"), "restart"], check=True)
    except (OSError, subprocess.CalledProcessError):
        for file, content in previous.items():
            if content is None:
                file.unlink(missing_ok=True)
            else:
                write_atomic(file, content)
        if previous[current]:
            subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(project / "scripts/start-local.ps1"), "start"], check=True)
        raise
    print("Activated", version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    activate(parser.parse_args().project.resolve())
