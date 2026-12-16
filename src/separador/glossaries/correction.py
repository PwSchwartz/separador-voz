"""Troca, na transcrição, os nomes escritos errado pela forma do glossário.

São duas regras. As variações cadastradas valem para todos os idiomas. A semelhança de
escrita ("Gerald" → "Geralt") só vale para nomes com inicial maiúscula, nos idiomas com
espaços entre as palavras, e é conservadora: uma palavra comum trocada por um nome estraga
uma frase certa, e um nome que escapou pode ser cadastrado como variação.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

from separador import config
from separador.models import (
    Glossary,
    GlossaryEntry,
    NameCorrection,
    Segment,
    Transcript,
    Word,
)
from separador.transcript_text import TextLine, line_of
from separador.word_match import find_term

_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_POSSESSIVE = re.compile(r"['’]s$", re.IGNORECASE)
_ENDS_SENTENCE = re.compile(r"[.!?…:;\"“”«»()\[\]♪—–-]\s*$")


def correct_names(transcript: Transcript, glossary: Glossary) -> Transcript:
    """A transcrição com os nomes do glossário corrigidos; as trocas se somam às anteriores."""
    lines = [line_of(segment, transcript.language) for segment in transcript.segments]
    similar = _SimilarNames(glossary.entries, [line.text for line in lines])
    by_similarity = transcript.language not in config.GLOSSARY_LANGUAGES_WITHOUT_SIMILARITY
    segments: list[Segment] = []
    corrections: list[NameCorrection] = []
    for segment, line in zip(transcript.segments, lines, strict=True):
        swaps = list(_registered_swaps(line.text, glossary.entries))
        if by_similarity:
            swaps += (swap for swap in similar.swaps(line.text) if not _overlaps(swap, swaps))
        swaps.sort(key=lambda swap: swap.start)
        corrections += (swap.correction(line) for swap in swaps)
        segments.append(_corrected_segment(segment, line, swaps) if swaps else segment)
    return Transcript(transcript.language, tuple(segments), (*transcript.corrections, *corrections))


# --- Trocas ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Swap:
    """Trecho do texto de um segmento a trocar; `similarity` None é variação cadastrada."""

    start: int
    end: int
    text: str
    similarity: float | None = None

    def correction(self, line: TextLine) -> NameCorrection:
        time = line.words[line.touched(self.start, self.end)[0]].start if line.words else 0.0
        return NameCorrection(line.text[self.start : self.end], self.text, time, self.similarity)


def _overlaps(swap: _Swap, others: Iterable[_Swap]) -> bool:
    return any(swap.start < other.end and other.start < swap.end for other in others)


def _corrected_segment(segment: Segment, line: TextLine, swaps: Sequence[_Swap]) -> Segment:
    """Segmento com as trocas feitas no texto e nas palavras, que mantêm os tempos."""
    text, words = line.text, list(line.words)
    for swap in reversed(swaps):  # de trás para a frente, para as posições continuarem valendo
        text = text[: swap.start] + swap.text + text[swap.end :]
        if not line.words:
            continue
        first, last = line.touched(swap.start, swap.end)
        begin = line.spans[first][0]
        # Uma troca anterior (à direita) na mesma palavra já mudou o fim dela.
        tail = words[last].text[swap.end - line.spans[last][0] :]
        piece = line.text[begin : swap.start] + swap.text + tail
        words[first : last + 1] = _timed_pieces(piece.split(), words[first : last + 1])
    return replace(segment, text=text, words=tuple(words))


def _timed_pieces(pieces: Sequence[str], words: Sequence[Word]) -> list[Word]:
    """Os pedaços nos tempos das palavras; se a quantidade mudou, o tempo é repartido."""
    if len(pieces) == len(words):
        return [replace(word, text=piece) for word, piece in zip(words, pieces, strict=True)]
    start, end = words[0].start, words[-1].end
    probability = min(word.probability for word in words)
    total = sum(len(piece) for piece in pieces)
    timed: list[Word] = []
    done = 0
    for piece in pieces:
        begin = start + (end - start) * done / total
        done += len(piece)
        timed.append(Word(piece, begin, start + (end - start) * done / total, probability))
    return timed


# --- Variações cadastradas ---------------------------------------------------------------


def _registered_swaps(text: str, entries: Sequence[GlossaryEntry]) -> Iterator[_Swap]:
    """Trechos iguais a uma variação cadastrada; as mais longas têm preferência."""
    pairs = [(variant, entry.term) for entry in entries for variant in entry.variants]
    pairs.sort(key=lambda pair: -len(pair[0]))
    correct = [match.span() for entry in entries for match in _exact(text, entry.term)]
    found: list[_Swap] = []
    for variant, term in pairs:
        for match in find_term(text, variant):
            swap = _Swap(*match.span(), _with_case_of(match.group(), variant, term))
            inside_term = any(a <= swap.start and swap.end <= b for a, b in correct)
            if not inside_term and not _overlaps(swap, found):
                found.append(swap)
                yield swap


def _exact(text: str, term: str) -> Iterator[re.Match[str]]:
    """Lugares em que o termo já está certo, com as mesmas maiúsculas."""
    return (match for match in find_term(text, term) if match.group() == term)


def _with_case_of(found: str, variant: str, term: str) -> str:
    """O termo, em maiúsculas se o trecho estava todo nelas, ou com a inicial maiúscula dele."""
    if found.isupper() and len(found) > 1 and not variant.isupper():
        return term.upper()
    if found[0].isupper() and not variant[0].isupper():
        return term[0].upper() + term[1:]
    return term


# --- Semelhança de escrita ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Token:
    """Palavra do texto, sem o 's do possessivo inglês."""

    text: str
    start: int
    end: int
    ambiguous: bool  # a maiúscula pode ser só do começo da frase ou de um texto todo nelas


class _SimilarNames:
    """Acha nomes parecidos com os do glossário, tendo a transcrição inteira como contexto."""

    def __init__(self, entries: Sequence[GlossaryEntry], texts: Sequence[str]) -> None:
        names = [entry.term.split() for entry in entries]
        self._names = [words for words in names if any(word[0].isupper() for word in words)]
        self._known = {word.casefold() for words in names for word in words}
        tokens = [token for text in texts for token in _tokens(text)]
        self._as_name = {_folded(t.text) for t in tokens if _capital(t.text) and not t.ambiguous}
        self._as_common = {_folded(t.text) for t in tokens if t.text.islower()}

    def swaps(self, text: str) -> list[_Swap]:
        """Trocas no texto; os nomes de mais palavras têm preferência."""
        tokens = _tokens(text)
        found: list[_Swap] = []
        for size in sorted({len(words) for words in self._names}, reverse=True):
            for index in range(len(tokens) - size + 1):
                swap = self._swap(text, tokens[index : index + size])
                if swap is not None and not _overlaps(swap, found):
                    found.append(swap)
        return found

    def _swap(self, text: str, tokens: Sequence[_Token]) -> _Swap | None:
        gaps = zip(tokens, tokens[1:], strict=False)
        if any(text[left.end : right.start].strip() for left, right in gaps):
            return None
        words = [token.text for token in tokens]
        if not self._is_name(tokens):
            return None
        scored = [
            (score, name)
            for name in self._names
            if len(name) == len(words) and (score := _similarity(words, name)) is not None
        ]
        if not scored:
            return None
        best = max(score for score, _ in scored)
        winners = {" ".join(name) for score, name in scored if score == best}
        if len(winners) > 1:  # parecido com dois nomes: não dá para saber qual é
            return None
        name = winners.pop()
        corrected = name.upper() if all(word.isupper() for word in words) else name
        return _Swap(tokens[0].start, tokens[-1].end, corrected, best)

    def _is_name(self, tokens: Sequence[_Token]) -> bool:
        """O trecho é usado como nome próprio, e não é um nome certo do glossário."""
        folded = [_folded(token.text) for token in tokens]
        if len(tokens) == 1:
            if tokens[0].text.casefold() in self._known or folded[0] in self._as_common:
                return False
            return _capital(tokens[0].text) and folded[0] in self._as_name
        return any(_capital(token.text) and not token.ambiguous for token in tokens)


def _tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _WORD.finditer(text):
        word = _POSSESSIVE.sub("", match.group())
        before = text[: match.start()]
        starts = not before.strip() or _ENDS_SENTENCE.search(before) is not None
        ambiguous = starts or word.isupper()
        tokens.append(_Token(word, match.start(), match.start() + len(word), ambiguous))
    return tokens


def _capital(word: str) -> bool:
    return word[0].isupper()


def _similarity(words: Sequence[str], name: Sequence[str]) -> float | None:
    """Menor semelhança entre as palavras do trecho e as do nome; None se alguma não serve."""
    scores = [_word_similarity(word, right) for word, right in zip(words, name, strict=True)]
    if any(score is None for score in scores):
        return None
    if all(word.casefold() == right.casefold() for word, right in zip(words, name, strict=True)):
        return None  # só as maiúsculas mudam
    return min(score for score in scores if score is not None)


def _word_similarity(word: str, right: str) -> float | None:
    """De 0 a 1 (só o acento é diferente); None se a troca não seria segura."""
    if _capital(right) != _capital(word):
        return None
    found, expected = _folded(word), _folded(right)
    if found == expected:
        return 1.0
    longest = max(len(found), len(expected))
    if min(len(found), len(expected)) < config.GLOSSARY_SIMILAR_MIN_CHARS:
        return None
    if longest - min(len(found), len(expected)) > config.GLOSSARY_MAX_EDITS:
        return None
    if not _same_initial(found[0], expected[0]) or _is_inflection(found, expected):
        return None
    edits = edit_distance(found, expected)
    similarity = 1 - edits / longest
    if edits > config.GLOSSARY_MAX_EDITS or similarity < config.GLOSSARY_MIN_SIMILARITY:
        return None
    return similarity


def _same_initial(left: str, right: str) -> bool:
    return left == right or any(
        left in group and right in group for group in config.GLOSSARY_SAME_SOUND_INITIALS
    )


def _is_inflection(left: str, right: str) -> bool:
    """Uma é o começo da outra ("Geralts") ou só muda a vogal final ("Maria", "Mario")."""
    if left.startswith(right) or right.startswith(left):
        return True
    ending = config.GLOSSARY_INFLECTION_LETTERS
    return left.rstrip(ending) == right.rstrip(ending)


@lru_cache(maxsize=20_000)
def _folded(word: str) -> str:
    """Em minúsculas e sem acentos."""
    decomposed = unicodedata.normalize("NFD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def edit_distance(left: str, right: str) -> int:
    """Letras trocadas, a mais, a menos ou invertidas com a vizinha (Damerau-Levenshtein)."""
    before: list[int] = []
    previous = list(range(len(right) + 1))
    for row, char in enumerate(left, start=1):
        current = [row]
        for column, other in enumerate(right, start=1):
            cost = min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (char != other),
            )
            if row > 1 and column > 1 and char == right[column - 2] and left[row - 2] == other:
                cost = min(cost, before[column - 2] + 1)
            current.append(cost)
        before, previous = previous, current
    return previous[-1]
