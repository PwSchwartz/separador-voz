"""Quebra do texto de um bloco de legenda em linhas.

wrap_text é pública: além do montador de blocos, será usada para requebrar as
legendas depois da tradução (passo 3.1).
"""

import re
from collections.abc import Iterator, Sequence

from separador import config
from separador.errors import SubtitleError
from separador.subtitles import unspaced

Lines = tuple[str, ...]

_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:?!…])")


def normalize_text(text: str) -> str:
    """Espaços simples, sem espaços nas pontas e nenhum espaço antes de pontuação."""
    return _SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(text.split()))


def wrap_text(text: str, max_chars: int, max_lines: int, language: str | None = None) -> Lines:
    """Divide o texto em até `max_lines` linhas de até `max_chars`, sem quebrar palavras.

    Nos idiomas sem espaços (LANGUAGES_WITHOUT_SPACES), a quebra é entre expressões ou, se
    assim não couber, entre caracteres, sem começar linha com pontuação de fechamento; ver
    o módulo unspaced. Nos demais idiomas, as regras são estas:

    Preferências, nesta ordem: uma linha só; o menor número de linhas; linhas
    equilibradas (até SUBTITLE_WRAP_BALANCE_TOLERANCE caracteres da melhor
    opção); quebra depois de pontuação; nenhuma palavra sozinha na última
    linha; nenhuma linha terminando em palavra fraca ("de", "the"...).
    Uma palavra maior que `max_chars` fica sozinha na linha, sem hifenizar.
    Lança SubtitleError se o texto não couber em `max_lines` linhas.
    """
    if max_chars < 1 or max_lines < 1:
        raise SubtitleError(
            "Regras de legenda inválidas.", detail=f"max_chars={max_chars}, max_lines={max_lines}"
        )
    text = normalize_text(text)
    if not text:
        return ()
    if language is not None and unspaced.is_unspaced(language):
        text = unspaced.without_extra_spaces(text)
        units = unspaced.phrase_units(text, max_chars, language)
        if unspaced.line_count(units, max_chars) > max_lines:
            units = unspaced.character_units(text)
        _check_line_count(unspaced.line_count(units, max_chars), max_chars, max_lines, text)
        return unspaced.wrap(units, max_chars)
    words = text.split()
    line_count = minimum_line_count(words, max_chars)
    _check_line_count(line_count, max_chars, max_lines, text)
    return _best_split(list(_splits(words, line_count, max_chars)))


def _check_line_count(line_count: int, max_chars: int, max_lines: int, text: str) -> None:
    if line_count > max_lines:
        raise SubtitleError(
            f"O texto não cabe em {max_lines} linha(s) de {max_chars} caracteres.", detail=text
        )


def lines_needed(text: str, max_chars: int, language: str | None = None) -> int:
    """Menor número de linhas do texto (já normalizado) sem cortar palavras ou expressões."""
    if language is not None and unspaced.is_unspaced(language):
        return unspaced.line_count(unspaced.phrase_units(text, max_chars, language), max_chars)
    return minimum_line_count(text.split(), max_chars)


def minimum_line_count(words: Sequence[str], max_chars: int) -> int:
    """Menor número de linhas possível (preenchimento guloso, que é ótimo para isso)."""
    lines = 0
    current = -1  # tamanho da linha atual; -1 = nenhuma linha aberta
    for word in words:
        if current >= 0 and current + 1 + len(word) <= max_chars:
            current += 1 + len(word)
        else:
            lines += 1
            current = len(word)
    return lines


def _fits(line_words: Sequence[str], max_chars: int) -> bool:
    """Linha válida: cabe no limite ou é uma única palavra (mesmo que maior)."""
    return len(line_words) == 1 or len(" ".join(line_words)) <= max_chars


def _splits(words: Sequence[str], line_count: int, max_chars: int) -> Iterator[Lines]:
    """Todas as divisões válidas de `words` em exatamente `line_count` linhas."""
    if line_count == 1:
        if _fits(words, max_chars):
            yield (" ".join(words),)
        return
    for end in range(1, len(words) - line_count + 2):
        head = words[:end]
        if not _fits(head, max_chars):
            break  # acrescentar palavras só aumenta a linha
        for rest in _splits(words[end:], line_count - 1, max_chars):
            yield (" ".join(head), *rest)


def _best_split(candidates: Sequence[Lines]) -> Lines:
    """Escolhe entre divisões com o mesmo número de linhas, conforme as preferências."""
    best_imbalance = min(imbalance(lines) for lines in candidates)
    balanced = [
        lines
        for lines in candidates
        if imbalance(lines) <= best_imbalance + config.SUBTITLE_WRAP_BALANCE_TOLERANCE
    ]
    return min(
        balanced,
        key=lambda lines: (
            -punctuation_breaks(lines),
            has_orphan(lines),
            weak_endings(lines),
            imbalance(lines),
            [len(line) for line in lines],  # empate: linha de cima mais curta
        ),
    )


def imbalance(lines: Lines) -> int:
    """Diferença de tamanho entre a maior e a menor linha."""
    lengths = [len(line) for line in lines]
    return max(lengths) - min(lengths)


def punctuation_breaks(lines: Lines) -> int:
    """Quantas quebras de linha ficam logo depois de pontuação."""
    return sum(line.endswith(config.SUBTITLE_BREAK_PUNCTUATION) for line in lines[:-1])


def has_orphan(lines: Lines) -> bool:
    """Indica se a última linha (de duas ou mais) tem uma palavra só."""
    return len(lines) > 1 and " " not in lines[-1]


def weak_endings(lines: Lines) -> int:
    """Quantas linhas (exceto a última) terminam em palavra fraca."""
    return sum(is_weak_word(line.rsplit(" ", 1)[-1]) for line in lines[:-1])


def is_weak_word(word: str) -> bool:
    """Indica se a palavra fica mal no fim de uma linha ou bloco (artigo, preposição...)."""
    return word.lower() in config.SUBTITLE_WEAK_LINE_ENDINGS
