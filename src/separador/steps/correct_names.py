"""Etapa de correção dos nomes: aplica o glossário à transcrição e registra cada troca."""

import logging

from separador.glossaries.correction import correct_names
from separador.models import Glossary, NameCorrection, Transcript
from separador.subtitles.srt import format_timestamp

logger = logging.getLogger(__name__)


def run_correct_names(transcript: Transcript, glossary: Glossary) -> Transcript:
    """Corrige os nomes da transcrição; cada troca vai para o log.

    O total inclui os que o motor já acertou, com a lista de nomes.
    """
    result = correct_names(transcript, glossary)
    for correction in result.corrections[len(transcript.corrections) :]:
        logger.info(
            "Glossário: “%s” → “%s” em %s (%s).",
            correction.original,
            correction.corrected,
            format_timestamp(correction.time),
            _reason(correction),
        )
    logger.info(
        "Glossário “%s”: %d termo(s), %d nome(s) corrigido(s).",
        glossary.name,
        len(glossary.entries),
        len(result.corrections),
    )
    return result


def _reason(correction: NameCorrection) -> str:
    if correction.similarity is None:
        return "variação cadastrada"
    return f"semelhança de {correction.similarity:.0%}"
