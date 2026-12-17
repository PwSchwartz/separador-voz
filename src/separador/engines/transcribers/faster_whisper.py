"""Motor de transcrição com o faster-whisper (Whisper sobre CTranslate2).

O modelo é escolhido pela precisão (WHISPER_MODELS) e carregado da revisão fixada em
WHISPER_PINS, que a loja de modelos já baixou para MODELS_DIR. Na GPU, as DLLs do
CUDA 12 que o CTranslate2 exige são carregadas por cuda_libs. Qualquer falha da GPU (ao
carregar ou ao rodar) faz a transcrição inteira ser refeita na CPU (int8).

Com nomes de um glossário, o áudio é transcrito duas vezes (ver name_merge). Depois de uma
passada, trechos curtos podem ser ouvidos de novo para corrigir dois defeitos conhecidos do
Whisper: palavras longe da frase (stray_words) e trechos sem pontuação (punctuation).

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
from separador.engines.model_cache import require_model_dir, route_huggingface_logs
from separador.engines.model_catalog import WHISPER_SOURCES
from separador.engines.transcribers.name_merge import merge_names
from separador.engines.transcribers.punctuation import restore_punctuation
from separador.engines.transcribers.recording import (
    AudioReader,
    FloatArray,
    Recording,
    read_audio,
)
from separador.engines.transcribers.stray_words import rejoin_stray_words
from separador.errors import ModelDownloadError, ProcessingCancelled, TranscriptionError
from separador.models import (
    Device,
    FractionCallback,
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
        self, audio: str | FloatArray, **options: Any
    ) -> tuple[Iterable[WhisperSegmentLike], WhisperInfoLike]:
        """Devolve os segmentos (gerados aos poucos) e as informações do áudio."""
        ...


# Fábrica: (nome do modelo, dispositivo, compute_type) → modelo carregado.
ModelFactory = Callable[[str, Device, str], WhisperModelLike]


# --- Funções puras -----------------------------------------------------------------


def compute_type_for(device: Device) -> str:
    """Tipo numérico do modelo para o dispositivo (AUTO não é aceito aqui)."""
    try:
        return config.WHISPER_COMPUTE_TYPES[device]
    except KeyError as exc:
        raise TranscriptionError(
            "Dispositivo de transcrição inválido.", detail=f"device={device}"
        ) from exc


def transcribe_options(language: str | None, hotwords: Sequence[str] = ()) -> dict[str, Any]:
    """Parâmetros passados ao faster-whisper (ver config.py)."""
    return {
        "language": language,
        "beam_size": config.WHISPER_BEAM_SIZE,
        "word_timestamps": config.WHISPER_WORD_TIMESTAMPS,
        "condition_on_previous_text": config.WHISPER_CONDITION_ON_PREVIOUS_TEXT,
        "vad_filter": config.WHISPER_VAD_FILTER,
        "vad_parameters": {"min_silence_duration_ms": config.WHISPER_VAD_MIN_SILENCE_MS},
        "hotwords": hotwords_prompt(hotwords),
    }


def hotwords_prompt(hotwords: Sequence[str]) -> str | None:
    """Nomes e termos no formato lido pelo Whisper; os que passam do limite ficam de fora."""
    limit = config.WHISPER_MAX_HOTWORDS
    if len(hotwords) > limit:
        logger.info("O Whisper recebe só os %d primeiros de %d termos.", limit, len(hotwords))
    if not hotwords:
        return None
    return config.WHISPER_HOTWORDS_FORMAT.format(", ".join(hotwords[:limit]))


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
    """Carrega um modelo do faster-whisper da revisão fixada, já baixada em MODELS_DIR."""
    source = WHISPER_SOURCES[model_name]
    folder = require_model_dir(source.model.name, source.pin)
    route_huggingface_logs()
    if device is Device.CUDA:
        preload_cuda12_libraries()
    from faster_whisper import WhisperModel

    logger.info("Carregando o modelo de transcrição %s (%s, %s)", model_name, device, compute_type)
    model: WhisperModelLike = WhisperModel(
        str(folder),  # uma pasta, e não o nome: assim a biblioteca não consulta a internet
        device=str(device),
        compute_type=compute_type,
        cpu_threads=config.WHISPER_CPU_THREADS,
    )
    return model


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
        audio_reader: AudioReader = read_audio,
    ) -> None:
        self._model_factory = model_factory
        self._audio_reader = audio_reader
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
        hotwords: Sequence[str] = (),
    ) -> Transcript:
        """Transcreve `audio_path`; language None detecta o idioma automaticamente."""
        cancel.raise_if_cancelled()
        model_name = config.WHISPER_MODELS[precision]
        self.last_device = _resolve_device(device)
        self.last_fallback_reason = None
        try:
            return self._transcribe_with_fallback(
                model_name, audio_path, language, on_progress, cancel, hotwords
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
        hotwords: Sequence[str],
    ) -> Transcript:
        """Tenta a GPU; qualquer falha dela descarta o modelo e refaz tudo na CPU."""
        if self.last_device is Device.CUDA:
            try:
                return self._transcribe_on(
                    model_name, Device.CUDA, audio_path, language, on_progress, cancel, hotwords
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
            model_name, Device.CPU, audio_path, language, on_progress, cancel, hotwords
        )

    def _transcribe_on(
        self,
        model_name: str,
        device: Device,
        audio_path: Path,
        language: str | None,
        on_progress: FractionCallback,
        cancel: CancelToken,
        hotwords: Sequence[str],
    ) -> Transcript:
        """Transcreve; com `hotwords`, de novo com eles, para acertar só os nomes."""
        model = self._get_model(model_name, device)
        recording = Recording(audio_path, self._audio_reader)
        passes = 2 if hotwords else 1
        transcript = _run_model(
            model, audio_path, language, (), lambda part: on_progress(part / passes), cancel
        )
        transcript = _with_words_in_place(model, recording, transcript, cancel)
        transcript = _with_punctuation(model, recording, transcript, cancel)
        if not hotwords:
            return transcript
        hinted = _run_model(
            model,
            audio_path,
            transcript.language,
            hotwords,
            lambda part: on_progress((1 + part) / passes),
            cancel,
        )
        hinted = _with_words_in_place(model, recording, hinted, cancel)
        return merge_names(transcript, hinted, hotwords)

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
            except ModelDownloadError:
                raise
            except Exception as exc:
                raise TranscriptionError(
                    "Não foi possível carregar o modelo de transcrição. Se o problema continuar, "
                    "apague os modelos em Configurações → Modelos… e baixe-os de novo.",
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc
        return self._models[key]

    def _release(self, model_name: str, device: Device) -> None:
        """Descarta o modelo para liberar a memória que ele ocupa."""
        self._models.pop((model_name, device), None)
        gc.collect()


def _run_model(
    model: WhisperModelLike,
    audio_path: Path,
    language: str | None,
    hotwords: Sequence[str],
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> Transcript:
    """Uma passada do modelo pelo áudio inteiro."""
    on_progress(0.0)
    raw_segments, info = model.transcribe(str(audio_path), **transcribe_options(language, hotwords))
    collected: list[WhisperSegmentLike] = []
    for segment in raw_segments:  # o faster-whisper transcreve durante a iteração
        cancel.raise_if_cancelled()
        collected.append(segment)
        on_progress(progress_fraction(segment.end, info.duration))
    cancel.raise_if_cancelled()
    if language is None:
        logger.info(
            "Idioma detectado: %s (probabilidade %.2f)", info.language, info.language_probability
        )
    segments = (to_segment(s) for s in filter_hallucinations(collected))
    on_progress(1.0)
    return Transcript(
        language=language or info.language,
        segments=tuple(s for s in segments if s is not None),
    )


def _with_words_in_place(
    model: WhisperModelLike, recording: Recording, transcript: Transcript, cancel: CancelToken
) -> Transcript:
    """A transcrição com as palavras soltas de volta nas frases delas."""

    def listen(start: float, end: float) -> list[Word]:
        # Sem o detector de voz: é ele que separa a palavra da frase.
        options = {"vad_filter": False}
        return _listen_again(model, recording, start, end, transcript.language, options, cancel)

    return rejoin_stray_words(transcript, recording.voice_share, listen)


def _with_punctuation(
    model: WhisperModelLike, recording: Recording, transcript: Transcript, cancel: CancelToken
) -> Transcript:
    """A transcrição com a pontuação dos trechos em que o Whisper a deixou de lado."""

    def listen(start: float, end: float, context: str | None) -> list[Word]:
        # Aqui o contexto passa de uma janela para a outra, para o estilo dele durar até o fim.
        options = {"initial_prompt": context, "condition_on_previous_text": True}
        start = max(0.0, start - config.WHISPER_RELISTEN_MARGIN_SECONDS)
        return _listen_again(model, recording, start, end, transcript.language, options, cancel)

    return restore_punctuation(transcript, listen)


def _listen_again(
    model: WhisperModelLike,
    recording: Recording,
    start: float,
    end: float,
    language: str,
    options: dict[str, Any],
    cancel: CancelToken,
) -> list[Word]:
    """As palavras ouvidas só neste intervalo do áudio (os tempos delas não são usados)."""
    cancel.raise_if_cancelled()
    piece = recording.piece(start, end + config.WHISPER_RELISTEN_MARGIN_SECONDS)
    raw_segments, _ = model.transcribe(piece, **{**transcribe_options(language), **options})
    heard: list[Word] = []
    for segment in raw_segments:
        cancel.raise_if_cancelled()
        heard.extend(word for raw in segment.words or () if (word := to_word(raw)) is not None)
    return heard


def _resolve_device(device: Device) -> Device:
    if device is Device.AUTO:
        return Device.CUDA if _cuda_device_count() > 0 else Device.CPU
    return device
