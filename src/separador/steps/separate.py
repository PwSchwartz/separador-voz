"""Etapa de separação: isola a voz do fundo com o motor de separação."""

import logging
from pathlib import Path

from separador.cancellation import CancelToken
from separador.engines.base import Separator
from separador.models import Device, FractionCallback, SeparationResult

logger = logging.getLogger(__name__)


def run_separation(
    separator: Separator,
    audio_path: Path,
    work_dir: Path,
    device: Device,
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> SeparationResult:
    """Separa `audio_path` em voz e fundo, gravados em `work_dir`."""
    logger.info("Separação com o motor %s (%s).", separator.name, device)
    result = separator.separate(audio_path, work_dir, device, on_progress, cancel)
    logger.info("Separação concluída em %s.", separator.last_device or device)
    return result
