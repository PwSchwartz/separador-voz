"""Motor de falas por pessoa: Nemotron-3-Diarization e CAM++, com onnxruntime, na CPU.

O primeiro modelo diz quando cada pessoa fala; o segundo compara as vozes (ver grouping).
As bibliotecas de IA só são importadas ao abrir os modelos. Os testes injetam modelos falsos.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from separador import config
from separador.cancellation import CancelToken
from separador.engines.diarizers.campplus import CampPlusModel, VoiceModel
from separador.engines.diarizers.features import FloatArray
from separador.engines.diarizers.grouping import (
    Turn,
    group_turns,
    numbered_by_order,
    split_turns,
    word_labels,
)
from separador.engines.diarizers.nemotron import NemotronModel
from separador.engines.gpu_fallback import describe_exception
from separador.engines.model_cache import require_model_dir
from separador.engines.model_catalog import CAMPPLUS_SOURCE, NEMOTRON_SOURCE, ModelSource
from separador.errors import DiarizationError, ModelDownloadError, ProcessingCancelled
from separador.models import FractionCallback, Transcript

logger = logging.getLogger(__name__)

FAILED_MESSAGE = "Não foi possível descobrir quem diz cada fala."
# Parte do progresso que é do Nemotron; o resto é da comparação das vozes.
_ACTIVITY_SHARE = 0.7
# Folga em volta de cada trecho de fala, em segundos: os tempos das palavras são aproximados.
_MARGIN_BEFORE = 0.05
_MARGIN_AFTER = 0.1


class ActivityModel(Protocol):
    """Diz a chance de cada pessoa estar falando (o Nemotron ou um falso nos testes)."""

    def probabilities(
        self, audio: FloatArray, on_progress: FractionCallback, cancel: CancelToken
    ) -> FloatArray: ...


def load_activity_model() -> ActivityModel:
    return NemotronModel.load(_folder(NEMOTRON_SOURCE))


def load_voice_model() -> VoiceModel:
    return CampPlusModel.load(_folder(CAMPPLUS_SOURCE))


def _folder(source: ModelSource) -> Path:
    return require_model_dir(source.model.name, source.pin)


def read_audio(path: Path) -> FloatArray:
    """O áudio em mono, na taxa dos modelos (o leitor é o mesmo da transcrição)."""
    from faster_whisper.audio import decode_audio

    audio: FloatArray = decode_audio(str(path), sampling_rate=config.DIARIZATION_SAMPLE_RATE)
    return audio


class NemotronDiarizer:
    """Implementa o Protocol Diarizer."""

    name = "nemotron"

    def __init__(
        self,
        activity_factory: Callable[[], ActivityModel] = load_activity_model,
        voice_factory: Callable[[], VoiceModel] = load_voice_model,
        reader: Callable[[Path], FloatArray] = read_audio,
    ) -> None:
        self._activity_factory = activity_factory
        self._voice_factory = voice_factory
        self._read = reader
        self._activity: ActivityModel | None = None
        self._voice: VoiceModel | None = None

    def identify(
        self,
        audio_path: Path,
        transcript: Transcript,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> tuple[int, ...]:
        cancel.raise_if_cancelled()
        if not transcript.words:
            return ()
        try:
            return self._identify(audio_path, transcript, on_progress, cancel)
        except (ProcessingCancelled, ModelDownloadError):
            raise
        except Exception as exc:
            raise DiarizationError(FAILED_MESSAGE, describe_exception(exc)) from exc

    def _identify(
        self,
        audio_path: Path,
        transcript: Transcript,
        on_progress: FractionCallback,
        cancel: CancelToken,
    ) -> tuple[int, ...]:
        activity = self._activity = self._activity or self._activity_factory()
        voice = self._voice = self._voice or self._voice_factory()
        audio = self._read(audio_path)
        probabilities = activity.probabilities(
            audio, lambda fraction: on_progress(_ACTIVITY_SHARE * fraction), cancel
        )
        turns = split_turns(transcript, word_labels(transcript.words, probabilities))
        voices: list[FloatArray] = []
        for index, turn in enumerate(turns):
            cancel.raise_if_cancelled()
            voices.append(voice.voiceprint(turn_audio(audio, turn)))
            on_progress(_ACTIVITY_SHARE + (1 - _ACTIVITY_SHARE) * (index + 1) / len(turns))
        return _per_word(turns, numbered_by_order(group_turns(turns, np.vstack(voices))))

    def release(self) -> None:
        self._activity = None
        self._voice = None


def turn_audio(audio: FloatArray, turn: Turn) -> FloatArray:
    """O som do trecho; nunca vazio, mesmo se os tempos passarem do fim do áudio."""
    rate = config.DIARIZATION_SAMPLE_RATE
    start = max(0, int((turn.start - _MARGIN_BEFORE) * rate))
    piece = audio[start : int((turn.end + _MARGIN_AFTER) * rate)]
    return piece if len(piece) else np.zeros(1, np.float32)


def _per_word(turns: Sequence[Turn], speakers: Sequence[int]) -> tuple[int, ...]:
    """A pessoa de cada palavra; os trechos estão em ordem e cobrem todas elas."""
    return tuple(speaker for turn, speaker in zip(turns, speakers, strict=True) for _ in turn.words)
