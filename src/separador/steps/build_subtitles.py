"""Etapa de montagem: agrupa as palavras transcritas em blocos de legenda."""

import logging

from separador.models import Cue, SubtitleRules, Transcript
from separador.subtitles.builder import build_cues

logger = logging.getLogger(__name__)


def run_build_subtitles(transcript: Transcript, rules: SubtitleRules) -> list[Cue]:
    """Blocos de legenda montados conforme as regras."""
    cues = build_cues(transcript, rules)
    if not cues:
        logger.warning("Nenhuma fala reconhecida: a legenda ficará vazia.")
    logger.info("%d bloco(s) de legenda montado(s).", len(cues))
    return cues
