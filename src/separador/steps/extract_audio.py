"""Etapa de extração: valida a entrada e gera o WAV de trabalho."""

import logging
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.errors import InvalidInputError
from separador.media.ffmpeg import extract_audio, probe_media
from separador.models import FractionCallback

logger = logging.getLogger(__name__)


def validate_input(input_path: Path) -> None:
    """Confere se o arquivo existe e tem extensão suportada."""
    if not input_path.exists():
        raise InvalidInputError(f"Arquivo não encontrado: {input_path}")
    if not input_path.is_file():
        raise InvalidInputError(f"O caminho não é um arquivo: {input_path}")
    extension = input_path.suffix.lower()
    if extension not in config.SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(config.SUPPORTED_VIDEO_EXTENSIONS)
        raise InvalidInputError(
            f"Formato '{extension or 'sem extensão'}' não suportado. Use um destes: {supported}."
        )


def run_extract_audio(
    input_path: Path,
    work_dir: Path,
    track: int | None,
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> Path:
    """Executa a etapa e devolve o caminho do WAV extraído em `work_dir`."""
    validate_input(input_path)
    info = probe_media(input_path)
    logger.info(
        "%s: %.1f s, %d faixa(s) de áudio", input_path.name, info.duration, len(info.audio_tracks)
    )
    output_path = work_dir / config.EXTRACTED_AUDIO_FILENAME
    return extract_audio(input_path, output_path, track, on_progress, cancel, info=info)
