"""Junta duas transcrições do mesmo áudio: uma sem e outra com a lista de nomes no pedido.

Com os nomes, o Whisper acerta a grafia deles, mas às vezes pula várias frases ou muda outras
palavras. Por isso vale o texto da transcrição sem os nomes, e da outra só se aproveitam os
trechos em que aparece um dos nomes, quando estão no mesmo momento da fala.
"""

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from separador import config
from separador.models import NameCorrection, Transcript, Word
from separador.transcript_text import joined, replace_words
from separador.word_match import find_term

logger = logging.getLogger(__name__)

Opcode = tuple[str, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _Region:
    """Palavras `first:last` do texto que vale e as `hinted_first:hinted_last` que as trocam."""

    first: int
    last: int
    hinted_first: int
    hinted_last: int


def merge_names(base: Transcript, hinted: Transcript, names: Sequence[str]) -> Transcript:
    """`base` com os trechos de `hinted` em que há um dos nomes escrito de outro jeito."""
    words, hinted_words = base.words, hinted.words
    matcher = SequenceMatcher(None, _keys(words), _keys(hinted_words), autojunk=False)
    opcodes = matcher.get_opcodes()
    places = [(index, position) for index, segment in enumerate(base.segments)
              for position in range(len(segment.words))]  # fmt: skip
    segments = list(base.segments)
    regions = [
        region
        for begin, end in _name_ranges(hinted_words, names, base.language)
        if (region := _region(opcodes, begin, end)) is not None
    ]
    corrections: list[NameCorrection] = []
    previous = len(words) + 1
    for region in sorted(set(regions), key=lambda item: -item.first):  # do fim para o começo
        old = words[region.first : region.last]
        new = hinted_words[region.hinted_first : region.hinted_last]
        index, first = places[region.first]
        same_segment = places[region.last - 1][0] == index
        if region.last > previous or not same_segment or not _is_same_speech(old, new):
            continue
        previous = region.first
        last = first + len(old) - 1
        timed = _timed_like(old, new)
        segments[index] = replace_words(segments[index], first, last, timed, base.language)
        correction = NameCorrection(
            joined(old, base.language).text, joined(new, base.language).text, old[0].start
        )
        corrections.append(correction)
        logger.info(
            "Glossário: “%s” → “%s” em %.1f s (reconhecido com a lista de nomes).",
            correction.original,
            correction.corrected,
            correction.time,
        )
    return Transcript(base.language, tuple(segments), tuple(reversed(corrections)))


def _keys(words: Sequence[Word]) -> list[str]:
    """Palavras sem maiúsculas nem pontuação, para comparar as duas transcrições."""
    return ["".join(filter(str.isalnum, word.text.casefold())) or word.text for word in words]


def _name_ranges(
    words: Sequence[Word], names: Sequence[str], language: str
) -> Iterator[tuple[int, int]]:
    """Índices das palavras (início, fim) de cada lugar em que há um nome."""
    line = joined(words, language)
    for name in names:
        for match in find_term(line.text, name):
            first, last = line.touched(match.start(), match.end())
            yield first, last + 1


def _region(opcodes: Sequence[Opcode], begin: int, end: int) -> _Region | None:
    """Trecho que difere em volta do nome; None se as duas transcrições já concordam nele."""
    found: list[tuple[int, int, int, int]] = []
    changed = False
    for tag, i1, i2, j1, j2 in opcodes:
        if j2 <= begin or j1 >= end:
            continue
        if tag == "equal":
            first, last = max(j1, begin), min(j2, end)
            found.append((i1 + first - j1, i1 + last - j1, first, last))
        else:
            changed = True
            found.append((i1, i2, j1, j2))
    if not changed:
        return None
    region = _Region(found[0][0], found[-1][1], found[0][2], found[-1][3])
    # Um nome que só existe na segunda transcrição fica de fora: pode ser o modelo repetindo a
    # lista, e a probabilidade que ele informa não distingue esse caso de um nome falado.
    return region if region.first < region.last else None


def _is_same_speech(old: Sequence[Word], new: Sequence[Word]) -> bool:
    """As palavras são do mesmo momento, e nenhuma fala some na troca."""
    if old[-1].end - old[0].start > config.WHISPER_NAME_REGION_MAX_SECONDS:
        return False
    tolerance = config.WHISPER_NAME_TIME_TOLERANCE_SECONDS
    middle = (new[0].start + new[-1].end) / 2
    if not old[0].start - tolerance <= middle <= old[-1].end + tolerance:
        return False
    return _letters(new) >= _letters(old) * config.WHISPER_NAME_MIN_LENGTH


def _letters(words: Sequence[Word]) -> int:
    return sum(len(word.text) for word in words)


def _timed_like(old: Sequence[Word], new: Sequence[Word]) -> list[Word]:
    """As palavras novas dentro do tempo das antigas."""
    if len(old) == len(new):
        return [replace(word, text=other.text) for word, other in zip(old, new, strict=True)]
    start, end = old[0].start, old[-1].end
    total = sum(len(word.text) for word in new)
    timed: list[Word] = []
    done = 0
    for word in new:
        begin = start + (end - start) * done / total
        done += len(word.text)
        timed.append(replace(word, start=begin, end=start + (end - start) * done / total))
    return timed
