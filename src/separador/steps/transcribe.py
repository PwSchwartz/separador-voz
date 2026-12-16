"""Etapa de transcrição: converte a voz isolada em texto com tempos por palavra."""

import logging
from collections.abc import Sequence
from pathlib import Path

from separador.cancellation import CancelToken
from separador.engines.base import Transcriber
from separador.models import Device, FractionCallback, Precision, Transcript

logger = logging.getLogger(__name__)


def run_transcription(
    transcriber: Transcriber,
    voice_path: Path,
    language: str | None,
    precision: Precision,
    device: Device,
    on_progress: FractionCallback,
    cancel: CancelToken,
    hotwords: Sequence[str] = (),
) -> Transcript:
    """Transcreve a voz; `language` None detecta o idioma automaticamente.

    `hotwords` são os nomes e termos que podem aparecer na fala.
    """
    logger.info("Transcrição com o motor %s (%s, %s).", transcriber.name, precision, device)
    transcript = transcriber.transcribe(
        voice_path, language, precision, device, on_progress, cancel, hotwords
    )
    logger.info(
        "Transcrição concluída em %s: idioma %s, %d segmento(s), %d palavra(s).",
        transcriber.last_device or device,
        transcript.language,
        len(transcript.segments),
        len(transcript.words),
    )
    return transcript
