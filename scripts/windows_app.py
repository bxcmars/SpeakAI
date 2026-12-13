"""Local-only entry point for a bundled Windows installation."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]


def verify(root, manifest):
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {name}")
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")


def self_test(directory):
    from server.demo import DemoAudio
    from server.main import app
    from server.pronunciada_provider import PronunciadaProvider
    from server.pronunciada_shadow import evaluate
    from server.pronunciation import PronunciationAnalyzer
    from server.reading import ReadingAttempts, SentenceRetry
    from server.speech import configured_providers
    from server.storage import ArticleStore

    local = ROOT / "local"
    database = directory / "test.sqlite3"
    providers = configured_providers(local, {})
    if not app.routes:
        raise RuntimeError("Missing local web application")
    store = ArticleStore(database)
    text = "We packed fresh fruit for the morning walk."
    article = store.create("Offline check", text)
    demo = DemoAudio(local / "models/tts/kokoro", directory / "demo")
    wav = demo.wav_for(text)
    print("OK  Kokoro", flush=True)
    analyzer = PronunciationAnalyzer(local)
    attempts = ReadingAttempts(directory, providers.asr, providers.pauses, analyzer.review_anchors)
    sentence = next(s for s in article["segments"] if s["kind"] == "sentence")
    with wav.open("rb") as audio:
        first = attempts.create(store, article, audio)
    with wav.open("rb") as audio:
        retry = attempts.create(store, article, audio, retry=SentenceRetry(first, sentence))
    if (not first["word_timings"] or not retry["word_timings"]
            or retry["first_attempt_id"] != first["attempt_id"] or not store.list_retries(first["attempt_id"])):
        raise RuntimeError("ASR or retry link unavailable")
    print("OK  Faster-Whisper + SQLite + retry:", first["transcript"], flush=True)
    recording = attempts.audio_path(retry["attempt_id"])
    analysis = analyzer.analyze(recording, retry, text)
    if not analysis.get("phones"):
        raise RuntimeError("Missing acoustic evidence")
    print("OK  HuBERT + dictionary:", len(analysis["phones"]), "phone candidates", flush=True)
    provider = PronunciadaProvider(local / "models/pronunciada", timeout=120)
    try:
        result = evaluate(provider, recording, text, retry)
        if result["status"] != "complete" or not any(p.get("raw") for p in result["probes"]):
            raise RuntimeError("No Pronunciada response")
    finally:
        provider.close()
    print("OK  Pronunciada 1.3.0 FP16 (inference only, synthetic test)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    os.chdir(ROOT)
    for key in list(os.environ):
        if key.startswith(("SPEAKAI_", "PRONUNCIADA_")):
            del os.environ[key]
    os.environ["HF_HUB_OFFLINE"] = "1"
    started = perf_counter()
    manifest = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))
    try:
        verify(ROOT, manifest)
    except (OSError, ValueError) as error:
        raise SystemExit(f"文件校验失败，请从原包重新解压。{error}") from error
    print("OK  SHA-256:", len(manifest), "files", flush=True)
    if options.check:
        def offline(event, args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
                raise RuntimeError("Network disabled during self-test")
        sys.addaudithook(offline)
        cache = ROOT / "local/cache"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=cache) as folder:
            self_test(Path(folder))
        print(f"PASS  Offline self-test ({perf_counter() - started:.1f}s)")
        return
    import uvicorn
    import webbrowser
    from server.main import app

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                webbrowser.open(f"http://127.0.0.1:{options.port}/")

    LocalServer(uvicorn.Config(app, host="127.0.0.1", port=options.port)).run()


if __name__ == "__main__":
    main()
