"""Motor de transcrição com o faster-whisper (Whisper sobre CTranslate2).

O modelo é escolhido pela precisão (WHISPER_MODELS) e baixado para MODELS_DIR
na primeira vez. Na GPU, as DLLs do CUDA 12 que o CTranslate2 exige são
carregadas por cuda_libs. Qualquer falha da GPU (ao carregar ou ao rodar) faz a
transcrição inteira ser refeita na CPU (int8).

O faster_whisper só é importado ao carregar o modelo (lazy), para não atrasar a
abertura da CLI. Os testes injetam um modelo falso por `model_factory`.
"""

import gc
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from separador import config
from separador.cancellation import CancelToken
from separador.cuda_libs import preload_cuda12_libraries
from separador.engines.gpu_fallback import describe_exception, gpu_fallback_reason
from separador.engines.model_cache import (
    huggingface_cache_dir,
    is_connection_error,
    offline_error,
    use_models_dir,
)
from separador.errors import ModelDownloadError, ProcessingCancelled, TranscriptionError
from separador.models import (
    Device,
    FractionCallback,
    ModelDownload,
    Precision,
    Segment,
    Transcript,
    Word,
)

logger = logging.getLogger(__name__)


# --- Interface mínima do faster-whisper (o real e os falsos dos testes) --------------


class WhisperWordLike(Protocol):
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def word(self) -> str: ...
    @property
    def probability(self) -> float: ...


class WhisperSegmentLike(Protocol):
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...
    @property
    def avg_logprob(self) -> float: ...
    @property
    def compression_ratio(self) -> float: ...
    @property
    def no_speech_prob(self) -> float: ...
    @property
    def words(self) -> Sequence[WhisperWordLike] | None: ...


class WhisperInfoLike(Protocol):
    @property
    def language(self) -> str: ...
    @property
    def language_probability(self) -> float: ...
    @property
    def duration(self) -> float: ...


class WhisperModelLike(Protocol):
    def transcribe(
        self, audio: str, **options: Any
    ) -> tuple[Iterable[WhisperSegmentLike], WhisperInfoLike]:
        """Devolve os segmentos (gerados aos poucos) e as informações do áudio."""
        ...


# Fábrica: (nome do modelo, dispositivo, compute_type) → modelo carregado.
ModelFactory = Callable[[str, Device, str], WhisperModelLike]
# Consulta ao cache: nome do modelo → True se ele já foi baixado.
CacheCheck = Callable[[str], bool]


# --- Funções puras -----------------------------------------------------------------


def compute_type_for(device: Device) -> str:
    """Tipo numérico do modelo para o dispositivo (AUTO não é aceito aqui)."""
    try:
        return config.WHISPER_COMPUTE_TYPES[device]
    except KeyError as exc:
        raise TranscriptionError(
            "Dispositivo de transcrição inválido.", detail=f"device={device}"
        ) from exc


def transcribe_options(language: str | None) -> dict[str, Any]:
    """Parâmetros passados ao faster-whisper (ver config.py)."""
    return {
        "language": language,
        "beam_size": config.WHISPER_BEAM_SIZE,
        "word_timestamps": config.WHISPER_WORD_TIMESTAMPS,
        "condition_on_previous_text": config.WHISPER_CONDITION_ON_PREVIOUS_TEXT,
        "vad_filter": config.WHISPER_VAD_FILTER,
        "vad_parameters": {"min_silence_duration_ms": config.WHISPER_VAD_MIN_SILENCE_MS},
    }


def progress_fraction(segment_end: float, duration: float) -> float:
    """Fim do segmento ÷ duração total, limitado a [0, 1]."""
    if duration <= 0:
        return 0.0
    return min(max(segment_end / duration, 0.0), 1.0)


def _normalized(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def filter_hallucinations(segments: Iterable[WhisperSegmentLike]) -> list[WhisperSegmentLike]:
    """Remove segmentos que provavelmente são alucinações do Whisper.

    Regras: silêncio (no_speech_prob alta E avg_logprob baixa), texto repetitivo
    demais (compression_ratio alta) e repetição idêntica do segmento anterior.
    Cada remoção é registrada no log.
    """
    kept: list[WhisperSegmentLike] = []
    for segment in segments:
        reason = _hallucination_reason(segment, kept[-1] if kept else None)
        if reason is None:
            kept.append(segment)
        else:
            logger.info(
                "Segmento removido (%s) [%.2f-%.2f]: %r",
                reason,
                segment.start,
                segment.end,
                segment.text.strip(),
            )
    return kept


def _hallucination_reason(
    segment: WhisperSegmentLike, previous: WhisperSegmentLike | None
) -> str | None:
    if (
        segment.no_speech_prob > config.HALLUCINATION_NO_SPEECH_PROB
        and segment.avg_logprob < config.HALLUCINATION_AVG_LOGPROB
    ):
        return f"sem fala: no_speech_prob={segment.no_speech_prob:.2f}"
    if segment.compression_ratio > config.HALLUCINATION_COMPRESSION_RATIO:
        return f"repetitivo: compression_ratio={segment.compression_ratio:.2f}"
    if previous is not None and _normalized(segment.text) == _normalized(previous.text):
        return "repetição do segmento anterior"
    return None


def to_word(word: WhisperWordLike) -> Word | None:
    """Converte uma palavra; None se ficar vazia. Tempos e probabilidade são saneados."""
    text = word.word.strip()
    if not text:
        return None
    start = max(0.0, word.start)
    return Word(
        text=text,
        start=start,
        end=max(start, word.end),
        probability=min(max(word.probability, 0.0), 1.0),
    )


def to_segment(segment: WhisperSegmentLike) -> Segment | None:
    """Converte um segmento; None se o texto ficar vazio."""
    text = segment.text.strip()
    if not text:
        return None
    words = tuple(w for w in (to_word(raw) for raw in segment.words or ()) if w is not None)
    start = max(0.0, segment.start)
    return Segment(text=text, start=start, end=max(start, segment.end), words=words)


# --- Modelo real -------------------------------------------------------------------


def load_whisper_model(model_name: str, device: Device, compute_type: str) -> WhisperModelLike:
    """Carrega (e na primeira vez baixa para MODELS_DIR) um modelo do faster-whisper."""
    use_models_dir()
    if device is Device.CUDA:
        preload_cuda12_libraries()
    from faster_whisper import WhisperModel

    logger.info("Carregando o modelo de transcrição %s (%s, %s)", model_name, device, compute_type)
    model: WhisperModelLike = WhisperModel(
        model_name,
        device=str(device),
        compute_type=compute_type,
        cpu_threads=config.WHISPER_CPU_THREADS,
    )
    return model


def is_whisper_model_cached(model_name: str) -> bool:
    """True se o modelo já foi baixado para MODELS_DIR (consulta só o disco)."""
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = download_model(
            model_name, local_files_only=True, cache_dir=str(huggingface_cache_dir())
        )
    except LocalEntryNotFoundError:
        return False
    # Um download interrompido pode deixar a pasta sem os pesos.
    return (Path(folder) / config.WHISPER_WEIGHTS_FILENAME).is_file()


def whisper_display_name(model_name: str) -> str:
    """Nome do modelo mostrado ao usuário."""
    return f"Whisper {model_name}"


def _cuda_device_count() -> int:
    import ctranslate2

    count: int = ctranslate2.get_cuda_device_count()
    return count


# --- Motor -------------------------------------------------------------------------


class FasterWhisperTranscriber:
    """Transcreve com o faster-whisper; implementa o Protocol Transcriber."""

    name: str = "faster-whisper"

    def __init__(
        self,
        model_factory: ModelFactory = load_whisper_model,
        is_model_cached: CacheCheck = is_whisper_model_cached,
    ) -> None:
        self._model_factory = model_factory
        self._is_model_cached = is_model_cached
        self._models: dict[tuple[str, Device], WhisperModelLike] = {}
        self.last_device: Device | None = None
        self.last_fallback_reason: str | None = None

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        precision: Precision,
        device: Device,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        """Transcreve `audio_path`; language None detecta o idioma automaticamente."""
        cancel.raise_if_cancelled()
        model_name = config.WHISPER_MODELS[precision]
        self.last_device = _resolve_device(device)
        self.last_fallback_reason = None
        try:
            return self._transcribe_with_fallback(
                model_name, audio_path, language, on_progress, cancel
            )
        except (ProcessingCancelled, TranscriptionError, ModelDownloadError):
            raise
        except Exception as exc:
            raise TranscriptionError(
                "Não foi possível transcrever o áudio.", detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    def _transcribe_with_fallback(
        self,
        model_name: str,
        audio_path: Path,
        language: str | None,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        """Tenta a GPU; qualquer falha dela descarta o modelo e refaz tudo na CPU."""
        if self.last_device is Device.CUDA:
            try:
                return self._transcribe_on(
                    model_name, Device.CUDA, audio_path, language, on_progress, cancel
                )
            except (ProcessingCancelled, ModelDownloadError):  # a CPU não resolveria
                raise
            except Exception as exc:
                reason = gpu_fallback_reason(exc)
                detail = describe_exception(exc)
            # Fora do except: sem o traceback, a memória da GPU pode ser devolvida.
            self._release(model_name, Device.CUDA)
            logger.warning("Transcrição: %s Detalhe: %s", reason, detail)
            self.last_device = Device.CPU
            self.last_fallback_reason = reason
        return self._transcribe_on(
            model_name, Device.CPU, audio_path, language, on_progress, cancel
        )

    def _transcribe_on(
        self,
        model_name: str,
        device: Device,
        audio_path: Path,
        language: str | None,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> Transcript:
        model = self._get_model(model_name, device)
        on_progress(0.0)
        raw_segments, info = model.transcribe(str(audio_path), **transcribe_options(language))
        collected: list[WhisperSegmentLike] = []
        for segment in raw_segments:  # o faster-whisper transcreve durante a iteração
            cancel.raise_if_cancelled()
            collected.append(segment)
            on_progress(progress_fraction(segment.end, info.duration))
        cancel.raise_if_cancelled()
        if language is None:
            logger.info(
                "Idioma detectado: %s (probabilidade %.2f)",
                info.language,
                info.language_probability,
            )
        segments = (to_segment(s) for s in filter_hallucinations(collected))
        on_progress(1.0)
        return Transcript(
            language=language or info.language,
            segments=tuple(s for s in segments if s is not None),
        )

    def pending_download(self, precision: Precision) -> ModelDownload | None:
        """O modelo da precisão a baixar antes da transcrição, ou None se já estiver no disco."""
        model_name = config.WHISPER_MODELS[precision]
        if any(name == model_name for name, _ in self._models):
            return None
        try:
            cached = self._is_model_cached(model_name)
        except Exception as exc:  # a consulta só decide um aviso; nunca interrompe a etapa
            logger.warning("Não foi possível consultar o cache do modelo %s: %s", model_name, exc)
            return None
        if cached:
            return None
        return ModelDownload(
            whisper_display_name(model_name), config.WHISPER_DOWNLOAD_MB[precision]
        )

    def release(self) -> None:
        """Descarta todos os modelos carregados; o CTranslate2 devolve a memória da GPU."""
        if not self._models:
            return
        self._models.clear()
        gc.collect()
        logger.info("Modelos de transcrição liberados da memória.")

    def _get_model(self, model_name: str, device: Device) -> WhisperModelLike:
        """Carrega o modelo na primeira vez para cada (modelo, dispositivo)."""
        key = (model_name, device)
        if key not in self._models:
            try:
                self._models[key] = self._model_factory(
                    model_name, device, compute_type_for(device)
                )
            except Exception as exc:
                if is_connection_error(exc):
                    raise offline_error(whisper_display_name(model_name), exc) from exc
                raise TranscriptionError(
                    "Não foi possível carregar o modelo de transcrição. Na primeira vez ele é "
                    "baixado da internet: verifique a conexão e tente de novo.",
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc
        return self._models[key]

    def _release(self, model_name: str, device: Device) -> None:
        """Descarta o modelo para liberar a memória que ele ocupa."""
        self._models.pop((model_name, device), None)
        gc.collect()


def _resolve_device(device: Device) -> Device:
    if device is Device.AUTO:
        return Device.CUDA if _cuda_device_count() > 0 else Device.CPU
    return device
