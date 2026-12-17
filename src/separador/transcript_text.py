"""Texto de um segmento da transcrição com a posição de cada palavra, para trocar trechos dele."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from separador import config
from separador.models import Segment, Word


@dataclass(frozen=True, slots=True)
class TextLine:
    """Texto do segmento; `spans` diz onde cada palavra dele começa e termina."""

    text: str
    spans: tuple[tuple[int, int], ...]
    words: tuple[Word, ...]

    def touched(self, start: int, end: int) -> tuple[int, int]:
        """Índices da primeira e da última palavra (inclusive) com letras do trecho."""
        inside = [i for i, span in enumerate(self.spans) if span[0] < end and span[1] > start]
        return inside[0], inside[-1]


def line_of(segment: Segment, language: str) -> TextLine:
    """Alinha as palavras ao texto do segmento; se não baterem, o texto vem das palavras."""
    if not segment.words:
        return TextLine(segment.text, (), ())
    spans: list[tuple[int, int]] = []
    position = 0
    for word in segment.words:
        start = segment.text.find(word.text, position)
        if start < 0 or segment.text[position:start].strip():
            break
        position = start + len(word.text)
        spans.append((start, position))
    if len(spans) == len(segment.words):
        return TextLine(segment.text, tuple(spans), segment.words)
    return joined(segment.words, language)


def joined(words: Sequence[Word], language: str) -> TextLine:
    """As palavras juntas: sem espaços em japonês e chinês, a não ser entre palavras latinas."""
    unspaced = language in config.LANGUAGES_WITHOUT_SPACES
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    position = 0
    for word in words:
        piece = word.text.strip()
        latin = bool(pieces) and _is_latin(pieces[-1][-1:]) and _is_latin(piece[:1])
        if pieces and (not unspaced or latin):
            pieces.append(" ")
            position += 1
        pieces.append(piece)
        spans.append((position, position + len(piece)))
        position += len(piece)
    return TextLine("".join(pieces), tuple(spans), tuple(words))


def comparison_keys(words: Sequence[Word]) -> list[str]:
    """As palavras sem maiúsculas nem pontuação, para comparar duas transcrições."""
    return ["".join(filter(str.isalnum, word.text.casefold())) or word.text for word in words]


def _is_latin(char: str) -> bool:
    return char.isascii() and char.isalnum()


def replace_words(
    segment: Segment, first: int, last: int, words: Sequence[Word], language: str
) -> Segment:
    """O segmento com as palavras de `first` a `last` (inclusive) trocadas por `words`."""
    line = line_of(segment, language)
    begin, end = line.spans[first][0], line.spans[last][1]
    text = line.text[:begin] + joined(words, language).text + line.text[end:]
    kept = segment.words
    return replace(segment, text=text, words=(*kept[:first], *words, *kept[last + 1 :]))
