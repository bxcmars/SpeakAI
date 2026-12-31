"""Check retired ASR settings through Windows startup and replay a saved first reading."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

from test_first_reading_api import post_audio
from verify_pause_feedback import ROOT, SAMPLE, request, start, submit


def gaps(report):
    return [(pause["start_seconds"], pause["end_seconds"]) for pause in report["pause_analysis"]["pauses"]]


def demo_cache_stamp(run):
    return {file.name: (file.stat().st_size, file.stat().st_mtime_ns)
            for file in (run / "data/audio/demo").glob("*.wav")}


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python -B tests/verify_model_switch.py <PowerShell.exe> [local-directory]")
    shell = sys.argv[1]
    local = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else ROOT / "local"
    sample = local / "audio/asr/input/R02.m4a"
    retry_wav = local / "audio/recorded-retry-review-20261204T175239922752Z/R08-reading.wav"
    run = local / "cache/app" / f'model-switch-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
    run.mkdir(parents=True)
    model = run / "data/acoustic-research/R003/runtime9/reference-asr"
    model.parent.mkdir(parents=True)
    subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command",
                    "New-Item -ItemType Junction -Path $env:TEST_LINK -Target $env:TEST_MODEL | Out-Null"],
                   env=dict(os.environ, TEST_LINK=str(model), TEST_MODEL=str(local / model.relative_to(run / "data"))),
                   check=True)
    default = {
        "SPEAKAI_ASR_ENGINE": "faster-whisper",
        "SPEAKAI_ASR_MODEL": str(local / "models/asr/faster-whisper-base.en"),
        "SPEAKAI_KOKORO_DIR": str(local / "models/tts/kokoro"),
    }
    alternate = {
        **default, "SPEAKAI_ASR_ENGINE": "whisper.cpp",
        "SPEAKAI_ASR_MODEL": str(local / "models/asr/ggml-base.en.bin"),
        "SPEAKAI_ASR_CLI": str(local / "tools/asr/b5907/Release/whisper-cli.exe"),
    }
    with start(shell, run, "faster-whisper", overrides=default) as port:
        article, _ = request(port, "POST", "/api/articles", {"title": "Local ASR switch", "body": SAMPLE}, expected=201)
        demo_url = f"/api/articles/{article['article_id']}/versions/{article['version_id']}/retry-segments/0/demo"
        demo, _ = request(port, "GET", demo_url)
        demo_cache = demo_cache_stamp(run)
        assert len(demo_cache) == 1
        first, first_elapsed = submit(port, article, sample)
        assert first["asr"]["engine"] == "parakeet"
        full, _ = request(port, "GET", first["audio_url"])

    with start(shell, run, "whisper-cpp", overrides=alternate) as port:
        old_url = f"/api/attempts/{first['attempt_id']}"
        assert request(port, "GET", old_url)[0] == first
        assert request(port, "GET", first["audio_url"])[0] == full
        assert request(port, "GET", demo_url)[0] == demo
        assert demo_cache_stamp(run) == demo_cache
        switched, switched_elapsed = submit(port, article, sample)
        assert switched["asr"]["engine"] == "parakeet"
        assert first["asr"]["weights_sha256"] == switched["asr"]["weights_sha256"]
        assert first["duration_seconds"] == switched["duration_seconds"]
        assert first["pause_analysis"]["basis"] == switched["pause_analysis"]["basis"] == "silero_vad_v6"
        assert gaps(first) == gaps(switched)
        assert request(port, "GET", switched["audio_url"])[0] == full
        assert switched["word_timings"]
        retry_url = f"{old_url}/retries"
        status, retry = post_audio(port, f"{retry_url}?retry_segment_id=0", {}, retry_wav.read_bytes())
        assert status == 201, retry
        assert retry["asr"]["engine"] == "parakeet" and retry["first_asr"] == first["asr"]
        assert retry["first_attempt_id"] == first["attempt_id"]
        retry_audio, _ = request(port, "GET", retry["audio_url"])

    with start(shell, run, "back-to-faster-whisper", overrides=default) as port:
        assert request(port, "GET", retry_url)[0] == [retry]
        assert request(port, "GET", retry["audio_url"])[0] == retry_audio
        reverted, reverted_elapsed = submit(port, article, sample)
        assert reverted["asr"] == first["asr"]
        assert request(port, "GET", reverted["audio_url"])[0] == full

    result = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "platform": platform.platform(), "python": platform.python_version(),
        "input": sample.name, "pcm_sha256": sha256(full).hexdigest(),
        "demo_cache_reused": True, "old_report_reopened": True, "retry_after_switch_replayed": True,
        "runs": [{"engine": report["asr"], "transcript": report["transcript"],
                  "timed_words": len(report["word_timings"]), "submit_seconds": elapsed, "pauses": gaps(report)}
                 for report, elapsed in [(first, first_elapsed), (switched, switched_elapsed), (reverted, reverted_elapsed)]],
    }
    output = run / "acceptance.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    main()
