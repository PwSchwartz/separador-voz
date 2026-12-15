"""Modelos de IA que o aplicativo usa: de qual motor são e onde estão no Hugging Face Hub.

Não importa as bibliotecas de IA: saber o que falta baixar precisa ser rápido. Um motor
novo que use modelo baixado ganha uma entrada em CATALOG.
"""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Final

from separador import config
from separador.models import AiModel, Precision

DEMUCS_ENGINE: Final[str] = "demucs"
WHISPER_ENGINE: Final[str] = "faster-whisper"


@dataclass(frozen=True, slots=True)
class ModelSource:
    """Origem de um modelo: repositório, arquivos a baixar e os que não podem faltar."""

    model: AiModel
    repo_id: str
    patterns: tuple[str, ...]
    required: tuple[str, ...]

    def uses(self, filename: str) -> bool:
        """True se o arquivo do repositório faz parte do modelo."""
        return any(fnmatchcase(filename, pattern) for pattern in self.patterns)


def demucs_display_name() -> str:
    """Nome do modelo de separação mostrado ao usuário."""
    return f"Demucs {config.DEMUCS_MODEL}"


def whisper_display_name(model_name: str) -> str:
    """Nome do modelo de transcrição mostrado ao usuário."""
    return f"Whisper {model_name}"


def whisper_repo(model_name: str) -> str:
    """Repositório do modelo convertido para o faster-whisper."""
    return f"{config.WHISPER_REPO_PREFIX}{model_name}"


def _demucs_source() -> ModelSource:
    model = AiModel(demucs_display_name(), DEMUCS_ENGINE, config.DEMUCS_DOWNLOAD_MB)
    return ModelSource(model, config.DEMUCS_REPO, config.DEMUCS_FILES, config.DEMUCS_FILES)


def _whisper_source(precision: Precision) -> ModelSource:
    name = config.WHISPER_MODELS[precision]
    size_mb = config.WHISPER_DOWNLOAD_MB[precision]
    return ModelSource(
        AiModel(whisper_display_name(name), WHISPER_ENGINE, size_mb, precision),
        whisper_repo(name),
        config.WHISPER_FILE_PATTERNS,
        config.WHISPER_REQUIRED_FILES,
    )


CATALOG: Final[tuple[ModelSource, ...]] = (
    _demucs_source(),
    *(_whisper_source(precision) for precision in Precision),
)
