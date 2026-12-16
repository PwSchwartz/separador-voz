"""Texto de idiomas escritos sem espaços entre as palavras (japonês e chinês).

O Whisper entrega esses idiomas em pedaços de mais ou menos um caractere. Aqui os
pedaços são juntados sem espaços e separados de novo em expressões (BudouX), que o
montador de blocos usa como "palavras"; e as linhas podem quebrar entre caracteres,
respeitando as regras tipográficas (nenhuma linha começa com pontuação de fechamento).

As larguras são contadas em caracteres de largura inteira: letras latinas, números e
espaços ocupam meia largura e contam SUBTITLE_HALF_WIDTH.
"""

import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache

import budoux

from separador import config
from separador.models import Segment, Word


@dataclass(frozen=True, slots=True)
class Phrase:
    """Expressão do texto, com os tempos tirados dos pedaços que a formam."""

    text: str
    start: float
    end: float
    space_before: bool


def is_unspaced(language: str | None) -> bool:
    """Indica se o idioma é escrito sem espaços entre as palavras."""
    return language in config.LANGUAGES_WITHOUT_SPACES


def display_width(text: str) -> float:
    """Largura do texto, em caracteres de largura inteira."""
    return sum(1 if is_full_width(char) else config.SUBTITLE_HALF_WIDTH for char in text)


def is_full_width(char: str) -> bool:
    """Caractere de largura inteira (kanji, kana, pontuação como 。 e …)."""
    return unicodedata.east_asian_width(char) in ("W", "F", "A")


def full_width_punctuation(text: str, language: str) -> str:
    """Troca a pontuação latina do Whisper (, ? !) pela do idioma, sem mudar o tamanho.

    Só depois de um caractere de largura inteira: "7,000" e "OK!" ficam como estão.
    """
    marks = config.SUBTITLE_FULL_WIDTH_PUNCTUATION[language]
    chars: list[str] = []
    for char in text:
        chars.append(marks.get(char, char) if chars and is_full_width(chars[-1]) else char)
    return "".join(chars)


def needs_space(before: str, after: str) -> bool:
    """Indica se um espaço entre os dois textos deve ser mantido: só entre letras latinas."""
    return bool(before) and not is_full_width(before[-1]) and not is_full_width(after[0])


def without_extra_spaces(text: str) -> str:
    """Tira os espaços, menos os que separam letras latinas."""
    joined = ""
    for piece in text.split():
        joined += f" {piece}" if needs_space(joined, piece) else piece
    return joined


# --- Pontos de quebra --------------------------------------------------------------


def break_offsets(text: str) -> list[int]:
    """Posições em que o texto pode ser quebrado (a quebra fica antes do caractere)."""
    return [index for index in range(1, len(text)) if _can_break(text[index - 1], text[index])]


def _can_break(before: str, after: str) -> bool:
    if before.isspace() or after in config.SUBTITLE_NO_LINE_START:
        return False
    if before in config.SUBTITLE_NO_LINE_END or unicodedata.combining(after):
        return False
    if after in config.SUBTITLE_SMALL_KANA and before != after:
        return False  # repetidos podem ser separados: senão "ああーーーー..." nunca quebraria
    # Palavras latinas e números não são cortados; entre duas palavras, quebra no espaço.
    return after.isspace() or is_full_width(before) or is_full_width(after)


@cache
def _parser(language: str) -> budoux.Parser:
    if language == "ja":
        return budoux.load_default_japanese_parser()
    return budoux.load_default_simplified_chinese_parser()


def phrase_offsets(text: str, language: str) -> list[int]:
    """Posições, entre as de break_offsets, em que começa uma nova expressão."""
    allowed = set(break_offsets(text))
    return [offset for offset in _parser(language).parse_boundaries(text) if offset in allowed]


def _cut(text: str, offsets: Sequence[int]) -> list[str]:
    edges = [0, *offsets, len(text)]
    return [text[start:end] for start, end in zip(edges, edges[1:], strict=False)]


# --- Expressões com tempos, para o montador de blocos ---------------------------------


def phrases(segment: Segment, language: str, pause: float, max_chars: int) -> list[Phrase]:
    """Expressões do segmento, em ordem.

    Uma expressão nunca atravessa uma pausa (segundos) nem passa da largura de uma
    linha, a menos que seja uma palavra latina maior que isso.
    """
    words = [word for word in segment.words if word.text.strip()]
    if not words:
        return []
    text, starts, ends = _joined(segment.text, words, language)
    breaks = break_offsets(text)
    pauses = {offset for offset in breaks if starts[offset] - ends[offset - 1] >= pause}
    cuts = sorted(pauses | set(phrase_offsets(text, language)))
    found: list[Phrase] = []
    for begin, end in _narrow_spans([0, *cuts, len(text)], breaks, text, max_chars):
        piece = text[begin:end]
        first = begin + len(piece) - len(piece.lstrip())
        found.append(Phrase(piece.strip(), starts[first], max(ends[first:end]), first > begin))
    return found


def _joined(
    segment_text: str, words: Sequence[Word], language: str
) -> tuple[str, list[float], list[float]]:
    """Texto das palavras, com a pontuação do idioma, e os tempos de cada caractere.

    Não há espaços, a não ser os que havia no texto do segmento entre duas palavras
    latinas ("Grand Theft Auto"). Os caracteres de um mesmo pedaço repartem o tempo dele por igual.
    """
    text = ""
    starts: list[float] = []
    ends: list[float] = []
    position = 0
    for word in words:
        token = word.text.strip()
        rest = segment_text[position:].lstrip()
        spaced = len(rest) < len(segment_text) - position
        if rest.startswith(token):
            position = len(segment_text) - len(rest) + len(token)
            if spaced and needs_space(text, token):
                text += " "
                starts.append(word.start)
                ends.append(word.start)
        step = (word.end - word.start) / len(token)
        text = full_width_punctuation(text + token, language)
        starts += [word.start + step * index for index in range(len(token))]
        ends += [*(word.start + step * index for index in range(1, len(token))), word.end]
    return text, starts, ends


def _narrow_spans(
    edges: Sequence[int], breaks: Sequence[int], text: str, max_chars: int
) -> Iterator[tuple[int, int]]:
    """Trechos entre `edges`, com os mais largos que uma linha divididos em `breaks`."""
    for begin, end in zip(edges, edges[1:], strict=False):
        start = begin
        previous = begin
        for offset in [*(b for b in breaks if begin < b < end), end]:
            if previous > start and display_width(text[start:offset].strip()) > max_chars:
                yield start, previous
                start = previous
            previous = offset
        yield start, end


# --- Quebra em linhas -----------------------------------------------------------------


def phrase_units(text: str, max_chars: int, language: str) -> list[str]:
    """Expressões do texto; as mais largas que uma linha vêm divididas em caracteres."""
    units: list[str] = []
    for phrase in _cut(text, phrase_offsets(text, language)):
        fits = display_width(phrase.strip()) <= max_chars
        units += [phrase] if fits else character_units(phrase)
    return units


def character_units(text: str) -> list[str]:
    """Menores pedaços que podem ficar em linhas diferentes."""
    return _cut(text, break_offsets(text))


def line_count(units: Sequence[str], max_chars: int) -> int:
    """Menor número de linhas em que as unidades cabem."""
    lines = 1
    current = ""
    for unit in units:
        if current and display_width((current + unit).strip()) > max_chars:
            lines += 1
            current = unit
        else:
            current += unit
    return lines


def wrap(units: Sequence[str], max_chars: int) -> tuple[str, ...]:
    """Divide as unidades no menor número de linhas.

    Entre as divisões equilibradas (até SUBTITLE_UNSPACED_BALANCE_TOLERANCE da melhor),
    prefere quebrar depois de pontuação e, depois, a mais equilibrada, com a linha de
    cima mais curta no empate.
    """
    options = list(_divisions(units, line_count(units, max_chars), max_chars))
    limit = min(map(_imbalance, options)) + config.SUBTITLE_UNSPACED_BALANCE_TOLERANCE
    return min(
        (lines for lines in options if _imbalance(lines) <= limit),
        key=lambda lines: (
            -sum(line.endswith(config.SUBTITLE_BREAK_PUNCTUATION) for line in lines[:-1]),
            _imbalance(lines),
            [display_width(line) for line in lines],
        ),
    )


def _divisions(units: Sequence[str], lines: int, max_chars: int) -> Iterator[tuple[str, ...]]:
    """Todas as divisões das unidades em `lines` linhas que cabem em `max_chars`."""
    if lines == 1:
        yield ("".join(units).strip(),)
        return
    for end in range(1, len(units) - lines + 2):
        head = "".join(units[:end]).strip()
        if end > 1 and display_width(head) > max_chars:
            break  # acrescentar unidades só aumenta a linha
        if line_count(units[end:], max_chars) < lines:
            for rest in _divisions(units[end:], lines - 1, max_chars):
                yield (head, *rest)


def _imbalance(lines: Sequence[str]) -> float:
    widths = [display_width(line) for line in lines]
    return max(widths) - min(widths)
