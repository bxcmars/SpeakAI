"""Verify pause timing and replay through the Windows application startup."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from time import monotonic, sleep
import wave


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "I usually read aloud after class. It helps me notice the words I miss."
BASELINE = {"R02": (4.224, 4.608), "R06": (3.744, 4.224)}


def request(port, method, path, body=None, headers=None, expected=200):
    headers = dict(headers or {})
    if isinstance(body, dict):
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode("utf-8")
    started = monotonic()
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        payload = response.read()
        assert response.status == expected, (method, path, response.status, payload[:200])
        if response.headers.get_content_type() == "application/json":
            payload = json.loads(payload)
        return payload, round(monotonic() - started, 4)
    finally:
        connection.close()


@contextmanager
def start(shell, run, label, *, overrides=None):
    with socket.socket() as visitor:
        visitor.bind(("127.0.0.1", 0))
        port = visitor.getsockname()[1]
    environment = dict(os.environ, SPEAKAI_LOCAL_DIR=str(run / "data"), PYTHONIOENCODING="utf-8")
    environment["SPEAKAI_DB_PATH"] = str(run / "data/db/pauses.sqlite3")
    environment["Path"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["Path"]
    environment.update(overrides or {})
    with (run / f"{label}.log").open("wb") as output:
        app = subprocess.Popen([shell, "-NoProfile", "-File", str(ROOT / "scripts/start-local.ps1"),
                                "-Port", str(port)], cwd=ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 12
            while app.poll() is None and monotonic() < deadline:
                try:
                    health, _ = request(port, "GET", "/api/health")
                except OSError:
                    sleep(0.1)
                    continue
                assert health == {"status": "ok"}
                yield port
                return
            raise RuntimeError(f"Windows service did not start. See {run / (label + '.log')}")
        finally:
            if app.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(app.pid), "/T", "/F"], capture_output=True, check=True)
            app.wait(timeout=8)


def submit(port, article, path):
    boundary = "speakai-pause-verification"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{article[name]}\r\n'.encode()
             for name in ("article_id", "version_id")]
    parts.extend([(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                  'Content-Type: audio/mp4\r\n\r\n').encode(), path.read_bytes(), f"\r\n--{boundary}--\r\n".encode()])
    return request(port, "POST", "/api/attempts", b"".join(parts),
                   {"Content-Type": f"multipart/form-data; boundary={boundary}"}, expected=201)


def verify_clip(full, clip, context):
    with wave.open(BytesIO(full), "rb") as original, wave.open(BytesIO(clip), "rb") as replay:
        rate = original.getframerate()
        assert replay.getframerate() == rate == 16_000
        start, end = context["start_sample"], context["end_sample"]
        assert 0 <= start < end <= original.getnframes()
        assert context["start_seconds"] == start / rate and context["end_seconds"] == end / rate
        original.setpos(start)
        assert replay.getnframes() == end - start
        assert replay.readframes(replay.getnframes()) == original.readframes(end - start)


def main():
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit("Usage: python -B tests/verify_pause_feedback.py <PowerShell.exe> [Edge.exe]")
    shell = sys.argv[1]
    edge = sys.argv[2] if len(sys.argv) == 3 else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = ROOT / "local/cache/app" / f"pause-feedback-{stamp}"
    evidence = ROOT / "local/audio" / f"pause-feedback-review-{stamp}"
    evidence.mkdir(parents=True)
    model = Path("models/asr/faster-whisper-base.en")
    local_model = run / "data" / model
    local_model.mkdir(parents=True)
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (local_model / name).hardlink_to(ROOT / "local" / model / name)
    with (ROOT / "local/data/pronunciation/pause-boundaries.csv").open(encoding="utf-8-sig", newline="") as source:
        manual = {row["sample_id"]: (float(row["start_seconds"]), float(row["end_seconds"])) for row in csv.DictReader(source)}

    cases = {}
    with start(shell, run, "start") as port:
        article, _ = request(port, "POST", "/api/articles", {"title": "Pause feedback", "body": SAMPLE}, expected=201)
        for name, bounds in BASELINE.items():
            raw = ROOT / "local/audio/asr/input" / f"{name}.m4a"
            report, elapsed = submit(port, article, raw)
            analysis = report["pause_analysis"]
            assert analysis["basis"] == "silero_vad_v6" and analysis["status"] == "measured", analysis
            pause, = [item for item in analysis["pauses"] if item["kind"] == "between_sentences"]
            actual = (pause["start_seconds"], pause["end_seconds"])
            assert actual == bounds, (name, actual, bounds)
            full, _ = request(port, "GET", report["audio_url"])
            replay, _ = request(port, "GET", pause["audio_url"])
            verify_clip(full, replay, pause["context"])
            (evidence / f"{name}-pause.wav").write_bytes(replay)
            cases[name] = {"report": report, "pause": pause, "request_seconds": elapsed,
                           "manual_seconds": manual[name], "offset_errors_ms": [round((a - b) * 1000) for a, b in zip(actual, manual[name])],
                           "replay_sha256": sha256(replay).hexdigest()}

    with start(shell, run, "restart") as port:
        for name, case in cases.items():
            report = case["report"]
            assert request(port, "GET", f'/api/attempts/{report["attempt_id"]}')[0] == report
            replay, _ = request(port, "GET", case["pause"]["audio_url"])
            assert replay == (evidence / f"{name}-pause.wav").read_bytes()
            if edge:
                browser_url = f'http://127.0.0.1:{port}/recording-check/?first_attempt_id={report["attempt_id"]}'
                browser = subprocess.run([edge, "--headless=new", "--no-first-run", "--disable-background-networking",
                                          f'--user-data-dir={run / ("edge-" + name)}', "--virtual-time-budget=5000",
                                          "--dump-dom", browser_url], capture_output=True, check=True, timeout=20)
                dom = browser.stdout.decode("utf-8")
                assert f'句间停顿 {case["pause"]["duration_seconds"]:.3f} 秒' in dom, name
                assert case["pause"]["audio_url"] in dom, name
                case["browser_verified"] = True

    result = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "windows": platform.platform(), "python": platform.python_version(), "cases": cases, "evidence": str(evidence)}
    output = run / "acceptance.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: case[key] for key in ("pause", "manual_seconds", "offset_errors_ms", "request_seconds")}
                      for name, case in cases.items()}, indent=2, ensure_ascii=False))
    print(output)
    print(evidence)


if __name__ == "__main__":
    main()
