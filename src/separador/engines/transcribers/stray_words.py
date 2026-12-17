"""Palavras que o Whisper põe longe da frase delas.

O detector de voz tira os silêncios antes de o Whisper ouvir o áudio, e os trechos de fala ficam
colados. Se o modelo põe o começo de uma palavra um instante antes da emenda, ao devolver os
silêncios ela cai no trecho de fala anterior, que pode estar minutos antes: "My" aos 0:45 e
"child, you are pale" aos 2:51.

Uma palavra dita mesmo sozinha, seguida de uma pausa, fica onde está. Por isso são precisas duas
provas para mudar uma de lugar: quase não há voz onde ela está (só a folga de silêncio que o
detector deixa em volta das falas) e, ouvindo de novo só o começo da frase, ela aparece ali.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace

from separador import config
from separador.models import Segment, Transcript, Word
from separador.transcript_text import comparison_keys

logger = logging.getLogger(__name__)

# Parte do intervalo (início e fim, em segundos) em que há voz, de 0 a 1.
VoiceShare = Callable[[float, float], float]
# Palavras ouvidas de novo num intervalo curto (início e fim, em segundos).
ListenPhrase = Callable[[float, float], Sequence[Word]]

# A palavra precisa ser uma das primeiras ouvidas: antes dela pode haver outra solta.
_FIRST_HEARD = 3


def rejoin_stray_words(
    transcript: Transcript, voice_share: VoiceShare, listen: ListenPhrase
) -> Transcript:
    """A transcrição com cada palavra solta encostada na seguinte do mesmo segmento."""
    segments = tuple(_rejoined(segment, voice_share, listen) for segment in transcript.segments)
    return replace(transcript, segments=segments)


def _rejoined(segment: Segment, voice_share: VoiceShare, listen: ListenPhrase) -> Segment:
    words = list(segment.words)
    # Do fim para o começo: "my child" solto inteiro volta palavra por palavra.
    for index in range(len(words) - 2, -1, -1):
        word, following = words[index], words[index + 1]
        if not _is_stray(word, following, voice_share):
            continue
        if not _is_heard_with(word, words[index + 1 :], listen):
            continue
        words[index] = _just_before(word, following)
        logger.info(
            "Palavra reposicionada: “%s” de %.1f s para %.1f s (junto de “%s”).",
            word.text,
            word.start,
            words[index].start,
            following.text,
        )
    if tuple(words) == segment.words:
        return segment
    return replace(segment, words=tuple(words), start=words[0].start, end=words[-1].end)


def _is_stray(word: Word, following: Word, voice_share: VoiceShare) -> bool:
    if following.start - word.end < config.WHISPER_STRAY_WORD_PAUSE_SECONDS:
        return False
    if word.text.endswith(config.SUBTITLE_SENTENCE_END):
        return False  # encerra uma frase: não é começo da seguinte
    return voice_share(word.start, word.end) < config.WHISPER_STRAY_WORD_MAX_VOICE


def _is_heard_with(word: Word, phrase: Sequence[Word], listen: ListenPhrase) -> bool:
    """Indica se a palavra é ouvida no começo da frase que vem depois dela."""
    start = max(word.end, phrase[0].start - config.WHISPER_STRAY_WORD_LISTEN_SECONDS)
    last = phrase[: config.WHISPER_STRAY_WORD_LISTEN_WORDS][-1]
    heard = comparison_keys(listen(start, last.end))
    return comparison_keys([word])[0] in heard[:_FIRST_HEARD]


def _just_before(word: Word, following: Word) -> Word:
    """A palavra terminando onde a seguinte começa; a duração original inclui silêncio."""
    duration = min(word.end - word.start, config.WHISPER_STRAY_WORD_MAX_SECONDS)
    return replace(word, start=max(0.0, following.start - duration), end=following.start)
