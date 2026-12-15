"""Motores falsos, rápidos e determinísticos, para testar o pipeline sem IA."""

from collections.abc import Sequence
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import Separator, Transcriber, Translator
from separador.models import (
    Device,
    FractionCallback,
    ModelDownload,
    Precision,
    Segment,
    SeparationResult,
    Transcript,
    Word,
)

PROGRESS_STEPS = (0.0, 0.5, 1.0)
FALLBACK_REASON = "Não foi possível usar a GPU (teste); o processamento continuou na CPU."


class FakeEngine:
    """Parte comum dos motores falsos: carga do modelo, release e volta para a CPU.

    Com `fall_back=True`, simula uma falha da GPU no meio da etapa: o progresso
    vai até 0,5, volta a 0 e recomeça na CPU, como faz o faster-whisper real.
    Com `download`, o modelo ainda não está no disco: `pending_download` o informa até
    a primeira execução, que simula o download.
    """

    name: str = "fake"

    def __init__(self, fall_back: bool = False, download: ModelDownload | None = None) -> None:
        self.fall_back = fall_back
        self.download = download
        self.last_device: Device | None = None
        self.last_fallback_reason: str | None = None
        self.loaded = False
        self.calls = 0
        self.releases = 0

    def release(self) -> None:
        self.loaded = False
        self.releases += 1

    def _run(self, device: Device, on_progress: FractionCallback, cancel: CancelToken) -> None:
        self.calls += 1
        self.loaded = True
        self.download = None
        self.last_device = Device.CPU if device is Device.AUTO else device
        self.last_fallback_reason = None
        if self.fall_back and self.last_device is Device.CUDA:
            for fraction in PROGRESS_STEPS[:2]:
                cancel.raise_if_cancelled()
                on_progress(fraction)
            self.last_device = Device.CPU
            self.last_fallback_reason = FALLBACK_REASON
        for fraction in PROGRESS_STEPS:
            cancel.raise_if_cancelled()
            on_progress(fraction)


class FakeSeparator(FakeEngine):
    """Cria arquivos de voz e fundo (com conteúdo fixo) na pasta de saída."""

    def separate(
        self,
        audio_path: Path,
        output_dir: Path,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> SeparationResult:
        self._run(device, on_progress, cancel)
        voice = output_dir / config.OUTPUT_VOICE
        background = output_dir / config.OUTPUT_BACKGROUND
        voice.write_bytes(b"voz")
        background.write_bytes(b"fundo")
        return SeparationResult(voice_path=voice, background_path=background)

    def pending_download(self) -> ModelDownload | None:
        return self.download


class FakeTranscriber(FakeEngine):
    """Devolve sempre a mesma transcrição curta."""

    def __init__(self, fall_back: bool = False, download: ModelDownload | None = None) -> None:
        super().__init__(fall_back, download)
        self.download_precisions: list[Precision] = []

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        precision: Precision,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        self._run(device, on_progress, cancel)
        words = (
            Word(text="olá", start=0.0, end=0.5, probability=0.99),
            Word(text="mundo", start=0.6, end=1.2, probability=0.95),
        )
        segment = Segment(text="olá mundo", start=0.0, end=1.2, words=words)
        return Transcript(language=language or "pt", segments=(segment,))

    def pending_download(self, precision: Precision) -> ModelDownload | None:
        self.download_precisions.append(precision)
        return self.download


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
