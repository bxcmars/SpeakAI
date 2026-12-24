"""Compose independent local providers for the application's speech features."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .asr import LocalAsr, Transcription
from .demo import DEFAULT_DEMO_VOICE, DemoAudio, DemoVoice
from .parakeet import ParakeetAsr
from .pauses import Anchor, analyze_pauses
from .whisper_cpp import WhisperCppAsr


class Transcriber(Protocol):
    def transcribe(self, wav: Path) -> Transcription: ...


class Demonstrator(Protocol):
    def wav_for(self, text: str, *, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> Path: ...


PauseAnalyzer = Callable[[Path, list[Anchor], str], dict]


@dataclass(frozen=True)
class SpeechProviders:
    asr: Transcriber
    demo: Demonstrator
    pauses: PauseAnalyzer


def configured_providers(local: Path, environment: Mapping[str, str]) -> SpeechProviders:
    def location(variable: str, default: str) -> Path:
        return Path(environment[variable]) if environment.get(variable) else local / default

    engine = (environment.get("SPEAKAI_ASR_ENGINE") or "parakeet").strip().lower()
    asr: Transcriber
    if engine == "parakeet":
        asr = ParakeetAsr(location("SPEAKAI_ASR_MODEL", "acoustic-research/R003/runtime9/reference-asr"))
    elif engine == "faster-whisper":
        asr = LocalAsr(location("SPEAKAI_ASR_MODEL", "models/asr/faster-whisper-base.en"))
    elif engine == "whisper.cpp":
        asr = WhisperCppAsr(location("SPEAKAI_ASR_CLI", "tools/asr/b5907/Release/whisper-cli.exe"),
                            location("SPEAKAI_ASR_MODEL", "models/asr/ggml-base.en.bin"))
    else:
        raise ValueError("SPEAKAI_ASR_ENGINE 支持 parakeet、faster-whisper 或 whisper.cpp。")
    demo = DemoAudio(location("SPEAKAI_KOKORO_DIR", "models/tts/kokoro"), local / "audio/demo")
    return SpeechProviders(asr, demo, analyze_pauses)
