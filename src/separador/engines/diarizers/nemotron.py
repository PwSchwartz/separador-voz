"""Nemotron-3-Diarization (NVIDIA, em ONNX): quando cada pessoa fala."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from separador import config
from separador.cancellation import CancelToken
from separador.engines.diarizers.features import FloatArray, frame_count, nemotron_features
from separador.engines.diarizers.sessions import InferenceSession, cpu_session
from separador.engines.diarizers.speaker_cache import SpeakerCache
from separador.models import FractionCallback

_PER_STEP = config.NEMOTRON_FRAMES_PER_STEP
_OUTPUTS = ("logits", "chunk_embeds", "silence_embeds")


class NemotronModel:
    """Chance de cada pessoa estar falando, a cada 10 ms."""

    def __init__(self, session: InferenceSession) -> None:
        self._session = session

    @classmethod
    def load(cls, folder: Path) -> "NemotronModel":
        return cls(cpu_session(folder / config.NEMOTRON_MODEL_FILE))

    def probabilities(
        self, audio: FloatArray, on_progress: FractionCallback, cancel: CancelToken
    ) -> FloatArray:
        """Uma linha por quadro de 10 ms e uma coluna por pessoa (até NEMOTRON_SPEAKERS)."""
        total = frame_count(len(audio))
        found = [np.zeros((0, config.NEMOTRON_SPEAKERS), np.float32)]
        cache = SpeakerCache()
        for start, stop, lookahead in _chunks(total):
            cancel.raise_if_cancelled()
            features = nemotron_features(audio, start, lookahead)
            found.append(self._hear(features, _steps(stop - start), cache)[: stop - start])
            on_progress(stop / total)
        return np.vstack(found)

    def _hear(self, features: FloatArray, steps: int, cache: SpeakerCache) -> FloatArray:
        """Roda um trecho, atualiza a memória e devolve as chances dos `steps` passos dele."""
        known = cache.embeddings
        mask = np.ones((1, len(known) + _steps(len(features))), np.int64)
        inputs: dict[str, npt.NDArray[Any]] = {
            "input_features": features[None],
            "cached_embeds": known[None],
            "attention_mask": mask,
        }
        logits, embeddings, silence = self._session.run(_OUTPUTS, inputs)
        frames = _sigmoid(logits[0])
        per_step: FloatArray = frames.reshape(-1, _PER_STEP, config.NEMOTRON_SPEAKERS).mean(
            1, np.float32
        )
        cache.update(embeddings[0][-_steps(len(features)) :][:steps], per_step, silence)
        return frames[len(known) * _PER_STEP : (len(known) + steps) * _PER_STEP]


def _chunks(total: int) -> Iterator[tuple[int, int, int]]:
    """Quadros de cada trecho: início, fim e fim do contexto adiante."""
    size = config.NEMOTRON_CHUNK_STEPS * _PER_STEP
    ahead = config.NEMOTRON_LOOKAHEAD_STEPS * _PER_STEP
    for start in range(0, total, size):
        yield start, min(start + size, total), min(start + size + ahead, total)


def _steps(frames: int) -> int:
    """Passos do modelo que cobrem estes quadros (o último pode ficar incompleto)."""
    return -(-frames // _PER_STEP)


def _sigmoid(values: npt.NDArray[np.float32]) -> FloatArray:
    result: FloatArray = np.asarray(1 / (1 + np.exp(-values)), np.float32)
    return result
