"""Motores falsos, rápidos e determinísticos, para testar o pipeline sem IA."""

from collections.abc import Sequence
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import Separator, Transcriber, Translator
from separador.models import (
    Device,
    FractionCallback,
    Precision,
    Segment,
    SeparationResult,
    Transcript,
    Word,
)

PROGRESS_STEPS = (0.0, 0.5, 1.0)


class FakeSeparator:
    """Cria arquivos vazios de voz e fundo na pasta de saída."""

    name: str = "fake"
    last_device: Device | None = None
    last_fallback_reason: str | None = None

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> SeparationResult:
        self.last_device = Device.CPU if device is Device.AUTO else device
        for fraction in PROGRESS_STEPS:
            cancel.raise_if_cancelled()
            on_progress(fraction)
        voice = output_dir / config.OUTPUT_VOICE
        background = output_dir / config.OUTPUT_BACKGROUND
        voice.touch()
        background.touch()
        return SeparationResult(voice_path=voice, background_path=background)


class FakeTranscriber:
    """Devolve sempre a mesma transcrição curta."""

    name: str = "fake"
    last_device: Device | None = None
    last_fallback_reason: str | None = None

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        precision: Precision,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        self.last_device = Device.CPU if device is Device.AUTO else device
        for fraction in PROGRESS_STEPS:
            cancel.raise_if_cancelled()
            on_progress(fraction)
        words = (
            Word(text="olá", start=0.0, end=0.5, probability=0.99),
            Word(text="mundo", start=0.6, end=1.2, probability=0.95),
        )
        segment = Segment(text="olá mundo", start=0.0, end=1.2, words=words)
        return Transcript(language=language or "pt", segments=(segment,))


class FakeTranslator:
    """Prefixa cada texto com o idioma de destino, por exemplo "[en] olá"."""

    name: str = "fake"

    def translate(
        self,
        texts: Sequence[str],
        source_language: str,
        target_language: str,
        cancel: CancelToken,
    ) -> list[str]:
        result: list[str] = []
        for text in texts:
            cancel.raise_if_cancelled()
            result.append(f"[{target_language}] {text}")
        return result


# Verificação estática: o mypy recusa estas linhas se um fake não seguir o Protocol.
_separator: Separator = FakeSeparator()
_transcriber: Transcriber = FakeTranscriber()
_translator: Translator = FakeTranslator()
