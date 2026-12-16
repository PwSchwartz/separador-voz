"""Etapa de tradução: frases completas para o motor, texto traduzido de volta aos blocos."""

import logging
from collections.abc import Sequence

from separador.cancellation import CancelToken
from separador.engines.base import Translator
from separador.models import (
    Cue,
    Device,
    FractionCallback,
    GlossaryTerm,
    SubtitleRules,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.subtitles.redistribute import translated_cues
from separador.subtitles.sentences import split_sentences

logger = logging.getLogger(__name__)


def run_translation(
    translator: Translator,
    cues: Sequence[Cue],
    source_language: str | None,
    target_language: str,
    quality: TranslationQuality,
    device: Device,
    rules: SubtitleRules,
    on_progress: FractionCallback,
    cancel: CancelToken,
    glossary: Sequence[GlossaryTerm] = (),
) -> TranslatedSubtitles:
    """Traduz a legenda; os tempos dos blocos originais são mantidos.

    `rules` são os limites pedidos; os do idioma de destino são aplicados aqui.
    """
    sentences = split_sentences(cues, source_language)
    texts = [sentence.text for sentence in sentences if sentence.has_words]
    logger.info(
        "Tradução com o motor %s (%s, %s): %s → %s, %d bloco(s), %d frase(s).",
        translator.name,
        quality,
        device,
        source_language or "idioma desconhecido",
        target_language,
        len(cues),
        len(texts),
    )
    found: list[str] = []
    if texts:
        found = translator.translate(
            texts, source_language, target_language, quality, device, on_progress, cancel, glossary
        )
    answers = iter(found)
    translations = [next(answers) if sentence.has_words else "" for sentence in sentences]
    result = translated_cues(cues, sentences, translations, target_language, rules)
    untranslated = sum(not text.strip() for text in found)
    logger.info(
        "Tradução concluída em %s: %d bloco(s), %d frase(s) sem tradução.",
        translator.last_device or device,
        len(result),
        untranslated,
    )
    return TranslatedSubtitles(tuple(result), untranslated)
