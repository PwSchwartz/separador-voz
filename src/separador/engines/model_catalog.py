"""Modelos de IA que o aplicativo usa: de qual motor são e qual a versão exata de cada um.

Não importa as bibliotecas de IA: saber o que falta baixar precisa ser rápido. Um motor
novo que use modelo baixado ganha uma fixação (ModelPin) em config.py e uma entrada em
CATALOG.
"""

from dataclasses import dataclass
from typing import Final

from separador import config
from separador.formatting import BYTES_PER_MB
from separador.models import AiModel, ModelPin, Precision, TranslationQuality

DEMUCS_ENGINE: Final[str] = "demucs"
WHISPER_ENGINE: Final[str] = "faster-whisper"
HY_MT_ENGINE: Final[str] = "hy-mt3"
NEMOTRON_ENGINE: Final[str] = "nemotron"


@dataclass(frozen=True, slots=True)
class ModelSource:
    """Origem de um modelo: a revisão e os arquivos fixados que o compõem."""

    model: AiModel
    pin: ModelPin


def _source(
    name: str,
    engine: str,
    pin: ModelPin,
    precision: Precision | None = None,
    translation: TranslationQuality | None = None,
) -> ModelSource:
    size_mb = max(1, round(pin.size / BYTES_PER_MB))
    return ModelSource(AiModel(name, engine, size_mb, precision, translation), pin)


DEMUCS_SOURCE: Final[ModelSource] = _source(
    f"Demucs {config.DEMUCS_MODEL}", DEMUCS_ENGINE, config.DEMUCS_PIN
)
WHISPER_SOURCES: Final[dict[str, ModelSource]] = {
    name: _source(f"Whisper {name}", WHISPER_ENGINE, config.WHISPER_PINS[precision], precision)
    for precision, name in config.WHISPER_MODELS.items()
}
"""Modelos de transcrição pelo nome que têm em WHISPER_MODELS."""

HY_MT_SOURCES: Final[dict[TranslationQuality, ModelSource]] = {
    quality: _source(
        config.HY_MT_MODELS[quality], HY_MT_ENGINE, config.HY_MT_PINS[quality], translation=quality
    )
    for quality in TranslationQuality
}
# O motor de falas por pessoa usa os dois juntos.
NEMOTRON_SOURCE: Final[ModelSource] = _source(
    "Nemotron 3 Diarization", NEMOTRON_ENGINE, config.NEMOTRON_PIN
)
CAMPPLUS_SOURCE: Final[ModelSource] = _source("CAM++", NEMOTRON_ENGINE, config.CAMPPLUS_PIN)

CATALOG: Final[tuple[ModelSource, ...]] = (
    DEMUCS_SOURCE,
    *WHISPER_SOURCES.values(),
    *HY_MT_SOURCES.values(),
    NEMOTRON_SOURCE,
    CAMPPLUS_SOURCE,
)
