"""Etapa de exportação: grava os arquivos escolhidos na pasta de saída.

Voz e fundo são movidos da pasta de trabalho (que fica dentro da pasta de saída,
no mesmo disco) com os.replace, que é atômico; a legenda é gravada pelo write_srt,
também atômico. Arquivos de uma execução anterior com o mesmo nome são substituídos.
"""

import logging
import os
from collections.abc import Sequence
from pathlib import Path

from separador import config
from separador.errors import ExportError
from separador.models import Cue, ExportedFiles, OutputSelection, SeparationResult
from separador.subtitles.srt import write_srt

logger = logging.getLogger(__name__)


def run_export(
    separation: SeparationResult,
    cues: Sequence[Cue] | None,
    output_folder: Path,
    outputs: OutputSelection,
    translated: Sequence[Cue] | None = None,
    target_language: str | None = None,
) -> ExportedFiles:
    """Grava na pasta de saída só o que foi marcado; `cues` None = sem legenda.

    `translated` é a legenda em `target_language`, gravada ao lado da original.
    """
    voice = background = subtitle = translation = None
    if outputs.voice:
        voice = move_into(separation.voice_path, output_folder / config.OUTPUT_VOICE)
    if outputs.background:
        background = move_into(separation.background_path, output_folder / config.OUTPUT_BACKGROUND)
    if outputs.subtitles and cues is not None:
        subtitle = write_srt(cues, output_folder / config.OUTPUT_SUBTITLES)
        if translated is not None and target_language is not None:
            name = config.translated_subtitles_filename(target_language)
            translation = write_srt(translated, output_folder / name)
    return ExportedFiles(
        voice_path=voice,
        background_path=background,
        subtitle_path=subtitle,
        translated_subtitle_path=translation,
    )


def move_into(source: Path, target: Path) -> Path:
    """Move `source` para `target` de forma atômica, substituindo o que existir."""
    try:
        os.replace(source, target)
    except OSError as error:
        raise ExportError(
            f"Não foi possível gravar “{target}”. Verifique se o arquivo não está aberto "
            "em outro programa e se há espaço no disco.",
            f"{type(error).__name__}: {error}",
        ) from error
    logger.info("Arquivo gravado: %s", target)
    return target
