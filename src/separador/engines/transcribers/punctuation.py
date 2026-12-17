"""Trechos que o Whisper escreve sem pontuação nem maiúsculas.

O Whisper ouve o áudio em janelas de 30 s, cada uma sem saber o que veio antes. Se a janela
começa no meio de uma fala, às vezes ele adota um estilo corrido ("i see i'll do that") e não sai
mais dele até o fim dela. Dar sempre o texto anterior como contexto não resolve: o estilo ruim
passa para as janelas seguintes, e algumas palavras mudam.

Por isso só esses trechos são ouvidos de novo, com um texto já pontuado do próprio vídeo como
exemplo de estilo. Dessa segunda vez só se aproveitam a pontuação e as maiúsculas: as palavras e
os tempos são sempre os da primeira. Se não adiantar, as pausas longas viram fim de frase.
"""

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from difflib import SequenceMatcher

from separador import config
from separador.models import Transcript, Word
from separador.transcript_text import comparison_keys, joined, replace_words

logger = logging.getLogger(__name__)

# Ouve de novo um intervalo (início e fim, em segundos), com um texto de contexto ou sem ele.
Listen = Callable[[float, float, str | None], Sequence[Word]]

_MARKS = "".join(config.SUBTITLE_SENTENCE_END + config.SUBTITLE_CLAUSE_PUNCTUATION)
_ENDING = re.compile(rf"[{re.escape(_MARKS)}]+$")
_OPENING = "¿¡"
_QUOTES = re.compile(r"[\"“”«»„]")
_ENGLISH_I = re.compile(rf"^i(?=$|['’{re.escape(_MARKS)}])")


def restore_punctuation(transcript: Transcript, listen: Listen) -> Transcript:
    """A transcrição com a pontuação e as maiúsculas dos trechos em que elas sumiram."""
    words = list(transcript.words)
    for first, last in _plain_passages(transcript.words, transcript.language):
        passage = words[first:last]
        heard = listen(passage[0].start, passage[-1].end, _context(words, first, last, transcript))
        fixed = _punctuated_like(passage, heard)
        source = "ouvindo de novo"
        if fixed is None:
            fixed, source = _punctuated_by_pauses(passage, transcript.language), "pelas pausas"
        if transcript.language == "en":
            fixed = [replace(word, text=_ENGLISH_I.sub("I", word.text)) for word in fixed]
        if first == 0 or _ends_sentence(words[first - 1]):
            fixed[0] = _capitalized(fixed[0])
        else:
            fixed[0] = _initial_like(fixed[0], passage[0])
        if fixed == passage:
            continue
        words[first:last] = fixed
        logger.info(
            "Pontuação refeita de %.1f a %.1f s, %s (%d palavras).",
            passage[0].start,
            passage[-1].end,
            source,
            len(passage),
        )
    return _with_words(transcript, words)


def _plain_passages(words: Sequence[Word], language: str) -> Iterator[tuple[int, int]]:
    """Sequências longas (início, fim) em que só a última palavra pode ter pontuação."""
    minimum = config.WHISPER_PLAIN_PASSAGE_MIN_WORDS
    if language in config.LANGUAGES_WITHOUT_SPACES:
        minimum = config.WHISPER_PLAIN_PASSAGE_MIN_WORDS_UNSPACED
    first = 0
    for index, word in enumerate(words):
        if _ENDING.search(word.text) or index == len(words) - 1:
            if index + 1 - first >= minimum:
                yield first, index + 1
            first = index + 1


def _context(words: Sequence[Word], first: int, last: int, transcript: Transcript) -> str | None:
    """Texto pontuado que vem antes do trecho ou, na falta dele, depois."""
    size = config.WHISPER_PUNCTUATION_CONTEXT_WORDS
    for nearby in (words[max(0, first - size) : first], words[last : last + size]):
        if any(map(_ends_sentence, nearby)):
            return joined(nearby, transcript.language).text
    return None


def _punctuated_like(passage: Sequence[Word], heard: Sequence[Word]) -> list[Word] | None:
    """O trecho com a escrita do que foi ouvido de novo; None se não servir de modelo."""
    if not heard:
        return None
    # O áudio ouvido de novo acaba ali, e o Whisper põe um ponto mesmo que a frase continue.
    last_heard = heard[-1]
    heard = [*heard[:-1], _without_ending(last_heard)]
    keys, heard_keys = comparison_keys(passage), comparison_keys(heard)
    matcher = SequenceMatcher(None, keys, heard_keys, autojunk=False)
    same = sum(block.size for block in matcher.get_matching_blocks())
    if same < len(passage) * config.WHISPER_PUNCTUATION_MIN_SIMILARITY:
        return None
    fixed = list(passage)
    sentence_starts: set[int] = set()  # no que foi ouvido, e não necessariamente no trecho
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            fixed[i1:i2] = map(_written_like, passage[i1:i2], heard[j1:j2])
            starts = (j for j in range(j1, j2) if j == 0 or _ends_sentence(heard[j - 1]))
            sentence_starts.update(i1 + j - j1 for j in starts)
        elif i2 > 0 and j1 < j2:  # palavras diferentes: só a pontuação do fim
            fixed[i2 - 1] = _ending_like(fixed[i2 - 1], heard[j2 - 1])
    if not any(_ENDING.search(word.text) for word in fixed[:-1]):
        return None
    if _ENDING.search(passage[-1].text):
        fixed[-1] = _ending_like(_without_ending(fixed[-1]), passage[-1])
    elif keys[-1] == heard_keys[-1]:
        fixed[-1] = _ending_like(fixed[-1], last_heard)
    _fix_capitals(fixed, passage, heard, sentence_starts)
    return fixed


def _fix_capitals(
    fixed: list[Word], passage: Sequence[Word], heard: Sequence[Word], sentence_starts: set[int]
) -> None:
    """Maiúscula depois de cada fim de frase, e não no meio de uma, a não ser nos nomes."""
    common = {word.text for word in heard if word.text.islower()}
    for index in range(1, len(fixed)):
        word = fixed[index]
        bare = _ENDING.sub("", word.text).lower()
        if _ends_sentence(fixed[index - 1]):
            fixed[index] = _capitalized(word)
        elif index in sentence_starts or bare in common:
            fixed[index] = _initial_like(word, passage[index])


def _written_like(word: Word, model: Word) -> Word:
    """A mesma palavra com as maiúsculas e a pontuação da outra."""
    text = _QUOTES.sub("", model.text)
    if _ENDING.sub("", text.lstrip(_OPENING)).casefold() == _ENDING.sub("", word.text).casefold():
        return replace(word, text=text)
    return _ending_like(word, model)


def _without_ending(word: Word) -> Word:
    return replace(word, text=_ENDING.sub("", word.text))


def _ending_like(word: Word, model: Word) -> Word:
    ending = _ENDING.search(_QUOTES.sub("", model.text))
    if ending is None or _ENDING.search(word.text):
        return word
    return replace(word, text=word.text + ending.group())


def _punctuated_by_pauses(passage: Sequence[Word], language: str) -> list[Word]:
    """Fim de frase nas pausas longas."""
    fixed = list(passage)
    if language in config.LANGUAGES_WITHOUT_SPACES:
        return fixed
    for index in range(1, len(fixed)):
        pause = fixed[index].start - fixed[index - 1].end
        if pause >= config.WHISPER_SENTENCE_PAUSE_SECONDS:
            fixed[index - 1] = replace(fixed[index - 1], text=fixed[index - 1].text + ".")
            fixed[index] = _capitalized(fixed[index])
    return fixed


def _ends_sentence(word: Word) -> bool:
    return word.text.endswith(config.SUBTITLE_SENTENCE_END)


def _capitalized(word: Word) -> Word:
    return _with_initial(word, str.upper)


def _initial_like(word: Word, original: Word) -> Word:
    """A palavra com a inicial, maiúscula ou não, que ela tinha."""
    return _with_initial(word, str.upper if original.text[:1].isupper() else str.lower)


def _with_initial(word: Word, change: Callable[[str], str]) -> Word:
    letter = len(word.text) - len(word.text.lstrip(_OPENING))
    text = word.text
    return replace(
        word, text=text[:letter] + change(text[letter : letter + 1]) + text[letter + 1 :]
    )


def _with_words(transcript: Transcript, words: Sequence[Word]) -> Transcript:
    """A transcrição com estas palavras, na mesma ordem, no lugar das dela."""
    remaining = iter(words)
    segments = []
    for segment in transcript.segments:
        for index, old in enumerate(segment.words):
            new = next(remaining)
            if new != old:
                segment = replace_words(segment, index, index, [new], transcript.language)
        segments.append(segment)
    return replace(transcript, segments=tuple(segments))
