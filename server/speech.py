"""Compose independent local providers for the application's speech features."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .asr import Transcription
from .demo import DEFAULT_DEMO_VOICE, DemoAudio, DemoVoice
from .parakeet import ParakeetAsr
from .pauses import Anchor, analyze_pauses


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
    # Ignore legacy model paths paired with retired engines.
    default = "acoustic-research/R003/runtime9/reference-asr"
    directory = location("SPEAKAI_ASR_MODEL", default) if engine == "parakeet" else local / default
    asr = ParakeetAsr(directory)
    demo = DemoAudio(location("SPEAKAI_KOKORO_DIR", "models/tts/kokoro"), local / "audio/demo")
    return SpeechProviders(asr, demo, analyze_pauses)
