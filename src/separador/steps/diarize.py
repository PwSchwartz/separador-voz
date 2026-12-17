"""Etapa das falas por pessoa: marca em cada palavra da transcrição quem a diz."""

import logging
from pathlib import Path

from separador.cancellation import CancelToken
from separador.engines.base import Diarizer
from separador.models import FractionCallback, Transcript
from separador.subtitles.speakers import with_speakers

logger = logging.getLogger(__name__)


def run_diarization(
    diarizer: Diarizer,
    voice_path: Path,
    transcript: Transcript,
    on_progress: FractionCallback,
    cancel: CancelToken,
) -> Transcript:
    """A transcrição com `Word.speaker` preenchido; `voice_path` é a voz já separada."""
    logger.info("Falas por pessoa com o motor %s.", diarizer.name)
    speakers = diarizer.identify(voice_path, transcript, on_progress, cancel)
    result = with_speakers(transcript, speakers)
    logger.info("%d pessoa(s) encontrada(s).", len({word.speaker for word in result.words}))
    return result
