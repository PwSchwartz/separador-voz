"""Motores falsos, rápidos e determinísticos, para testar o pipeline sem IA."""

from collections.abc import Callable, Sequence
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import ModelStore, Separator, Transcriber, Translator
from separador.errors import ModelDownloadError
from separador.formatting import BYTES_PER_MB
from separador.models import (
    AiModel,
    BytesCallback,
    Device,
    FractionCallback,
    ModelStatus,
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
    """

    name: str = "fake"

    def __init__(self, fall_back: bool = False) -> None:
        self.fall_back = fall_back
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


class FakeTranscriber(FakeEngine):
    """Devolve sempre a mesma transcrição curta."""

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


DEMUCS = AiModel("Demucs htdemucs", "demucs", 84)
SMALL = AiModel("Whisper small", "faster-whisper", 484, Precision.FAST)
MEDIUM = AiModel("Whisper medium", "faster-whisper", 1530, Precision.BALANCED)
LARGE = AiModel("Whisper large-v3", "faster-whisper", 3090, Precision.MAX)
MODELS = (DEMUCS, SMALL, MEDIUM, LARGE)
DOWNLOAD_PARTS = 4


class FakeModelStore:
    """Loja de modelos falsa: "baixa" em DOWNLOAD_PARTS partes e continua de onde parou.

    `received` guarda os bytes de cada modelo; `on_part` é chamado depois de cada parte
    (os testes cancelam ou esperam nele).
    """

    def __init__(
        self, installed: Sequence[AiModel] = (), models: Sequence[AiModel] = MODELS
    ) -> None:
        self._models = tuple(models)
        self.received = {model: model.size_mb * BYTES_PER_MB for model in installed}
        self.offline = False
        self.connection_checks = 0
        self.downloads: list[AiModel] = []
        self.deletions = 0
        self.on_part: Callable[[], None] = lambda: None

    def models(self) -> tuple[AiModel, ...]:
        return self._models

    def status(self) -> tuple[ModelStatus, ...]:
        return tuple(
            ModelStatus(model, received == model.size_mb * BYTES_PER_MB, received)
            for model in self._models
            for received in [self.received.get(model, 0)]
        )

    def disk_usage(self) -> int:
        return sum(self.received.values())

    def check_connection(self, model: AiModel, cancel: CancelToken) -> None:
        self.connection_checks += 1
        if self.offline:
            raise ModelDownloadError(f"Sem conexão para baixar o modelo {model.name}.")

    def download(self, model: AiModel, on_progress: BytesCallback, cancel: CancelToken) -> None:
        self.downloads.append(model)
        total = model.size_mb * BYTES_PER_MB
        on_progress(self.received.get(model, 0), total)
        while self.received.get(model, 0) < total:
            cancel.raise_if_cancelled()
            self.received[model] = self.received.get(model, 0) + total // DOWNLOAD_PARTS
            on_progress(self.received[model], total)
            self.on_part()

    def delete_all(self) -> None:
        self.deletions += 1
        self.received.clear()


# Verificação estática: o mypy recusa estas linhas se um fake não seguir o Protocol.
_separator: Separator = FakeSeparator()
_transcriber: Transcriber = FakeTranscriber()
_translator: Translator = FakeTranslator()
_store: ModelStore = FakeModelStore()
