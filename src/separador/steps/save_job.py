"""Etapa final: guarda o trabalho para as legendas poderem ser refeitas sem o áudio."""

import logging
from pathlib import Path

from separador.models import SavedJob
from separador.saved_jobs import save_job
from separador.speaker_clips import write_speaker_clips

logger = logging.getLogger(__name__)


def run_save_job(output_folder: Path, job: SavedJob, voice_path: Path) -> Path:
    """Grava o trabalho.json e, com a separação por pessoa, os trechos da voz de cada uma.

    `voice_path` é a voz separada (na pasta de saída ou ainda na de trabalho).
    """
    path = save_job(output_folder, job)
    write_speaker_clips(voice_path, job.transcript, output_folder)
    return path
