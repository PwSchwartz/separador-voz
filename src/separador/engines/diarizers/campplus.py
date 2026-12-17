"""CAM++ (3D-Speaker, em ONNX): a "impressão" de uma voz, para comparar com outras."""

from pathlib import Path
from typing import Protocol

import numpy as np

from separador import config
from separador.engines.diarizers.features import FloatArray, campplus_features
from separador.engines.diarizers.sessions import InferenceSession, cpu_session

# Falas mais curtas são repetidas até este tamanho: o modelo precisa de algum contexto.
_MIN_SAMPLES = config.DIARIZATION_SAMPLE_RATE // 2


class VoiceModel(Protocol):
    """Resume a voz de um trecho num vetor de tamanho 1 (o CAM++ ou um falso nos testes)."""

    def voiceprint(self, audio: FloatArray) -> FloatArray: ...


class CampPlusModel:
    """Vetores de vozes parecidas apontam para a mesma direção."""

    def __init__(self, session: InferenceSession) -> None:
        self._session = session

    @classmethod
    def load(cls, folder: Path) -> "CampPlusModel":
        return cls(cpu_session(folder / config.CAMPPLUS_PIN.files[0].name))

    def voiceprint(self, audio: FloatArray) -> FloatArray:
        if len(audio) < _MIN_SAMPLES:
            audio = np.tile(audio, -(-_MIN_SAMPLES // len(audio)))
        (output,) = self._session.run(("embedding",), {"x": campplus_features(audio)[None]})
        vector: FloatArray = output[0] / max(float(np.linalg.norm(output[0])), 1e-9)
        return vector
