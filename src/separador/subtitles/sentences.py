"""Junção dos blocos de legenda em frases completas, para traduzir uma frase por vez.

Uma frase pode ocupar vários blocos, e um bloco pode ter várias frases. Cada frase guarda
de que blocos veio e com que texto (SentencePart), para que a tradução volte aos tempos
certos (ver redistribute).
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from separador import config
from separador.models import Cue
from separador.subtitles import unspaced
from separador.subtitles.speakers import without_dash

# Marcação de estilo aceita por alguns players: <i>, <font color=...>, {\an8}.
_TAGS = re.compile(r"</?[a-zA-Z][^<>]*>|\{\\[^{}]*\}")
_CLOSERS = "\"'”’»)\\]」』）】》"
# Fim de frase dentro de um bloco: pontuação ocidental só antes de espaço ("3.5" não é fim);
# a japonesa e a chinesa, em qualquer lugar.
_SENTENCE_END = re.compile(rf"(?:[.?!…]+[{_CLOSERS}]*(?=\s|$))|(?:[。？！]+[{_CLOSERS}]*)")


@dataclass(frozen=True, slots=True)
class SentencePart:
    """Trecho de uma frase que está num bloco (posição do bloco na lista, a partir de 0)."""

    cue: int
    text: str


@dataclass(frozen=True, slots=True)
class Sentence:
    """Frase completa, com os trechos na ordem dos blocos (um por bloco)."""

    text: str
    parts: tuple[SentencePart, ...]

    @property
    def has_words(self) -> bool:
        """False para textos como "♪♪" e "...", que não há como traduzir."""
        return any(char.isalpha() for char in self.text)


def split_sentences(cues: Sequence[Cue], language: str | None) -> list[Sentence]:
    """Frases da legenda, em ordem. `language` é o idioma do texto (None se desconhecido).

    Uma frase termina em pontuação final, num silêncio maior que
    TRANSLATION_SENTENCE_GAP_SECONDS, quando muda quem fala, num bloco só com
    símbolos ("♪♪") ou, sem nada disso, no último bloco que cabe em TRANSLATION_MAX_SENTENCE_CHARS.
    """
    fragments = list(_fragments(cues))
    sentences: list[Sentence] = []
    current: list[SentencePart] = []
    for index, fragment in enumerate(fragments):
        size = sum(len(part.text) for part in current)
        if current and size + len(fragment.text) > config.TRANSLATION_MAX_SENTENCE_CHARS:
            sentences.append(_sentence(current, language))
            current = []
        current.append(SentencePart(fragment.cue, fragment.text))
        following = fragments[index + 1] if index + 1 < len(fragments) else None
        if following is None or _is_boundary(fragment, following, cues):
            sentences.append(_sentence(current, language))
            current = []
    return sentences


def plain_lines(cue: Cue) -> list[str]:
    """Linhas do bloco sem marcação de estilo e sem as que ficarem vazias."""
    lines = (" ".join(_TAGS.sub("", line).split()) for line in cue.lines)
    return [line for line in lines if line]


def is_dialogue(lines: Sequence[str]) -> bool:
    """Bloco com a fala de mais de uma pessoa, cada uma numa linha aberta por travessão."""
    return len(lines) > 1 and all(map(opens_dialogue, lines))


def opens_dialogue(text: str) -> bool:
    """Indica se o texto começa com o travessão de um diálogo."""
    return text.startswith(config.SUBTITLE_DIALOGUE_DASHES)


@dataclass(frozen=True, slots=True)
class _Fragment:
    """Pedaço de um bloco até um possível fim de frase."""

    cue: int
    text: str
    closed: bool  # termina em pontuação final
    dialogue: bool  # é a fala inteira de uma pessoa, num bloco com outras
    speakers: tuple[int, ...] = ()


def _fragments(cues: Sequence[Cue]) -> Iterator[_Fragment]:
    for position, cue in enumerate(cues):
        lines = plain_lines(cue)
        if is_dialogue(lines):
            for line in lines:
                # O travessão volta na legenda traduzida, do jeito do idioma dela.
                yield _Fragment(position, without_dash(line), closed=True, dialogue=True)
            continue
        text = " ".join(lines)
        start = 0
        for match in _SENTENCE_END.finditer(text):
            sentence = text[start : match.end()].strip()
            yield _Fragment(position, sentence, True, False, cue.speakers)
            start = match.end()
        if rest := text[start:].strip():
            yield _Fragment(position, rest, False, False, cue.speakers)


def _is_boundary(fragment: _Fragment, following: _Fragment, cues: Sequence[Cue]) -> bool:
    """Indica se a frase termina entre os dois trechos."""
    silence = cues[following.cue].start - cues[fragment.cue].end
    if silence > config.TRANSLATION_SENTENCE_GAP_SECONDS:
        return True
    if fragment.dialogue or following.dialogue or fragment.speakers != following.speakers:
        return True
    if fragment.cue != following.cue and (_only_symbols(fragment) or _only_symbols(following)):
        return True
    return fragment.closed and not _continues(fragment.text, following.text)


def _only_symbols(fragment: _Fragment) -> bool:
    """Trecho como "♪♪", que não faz parte da frase do bloco vizinho."""
    return not any(char.isalnum() for char in fragment.text)


def _continues(text: str, following: str) -> bool:
    """Ponto que não encerra a frase: abreviação, ou reticências seguidas de minúscula."""
    if text.rsplit(" ", 1)[-1].lower() in config.TRANSLATION_ABBREVIATIONS:
        return True
    return text.endswith((".", "…")) and following[0].islower()


def _sentence(parts: Sequence[SentencePart], language: str | None) -> Sentence:
    """Junta os trechos, unindo os que são do mesmo bloco."""
    merged: list[SentencePart] = []
    for part in parts:
        if merged and merged[-1].cue == part.cue:
            joined = join_texts([merged[-1].text, part.text], language)
            merged[-1] = SentencePart(part.cue, joined)
        else:
            merged.append(part)
    return Sentence(join_texts([part.text for part in merged], language), tuple(merged))


def join_texts(texts: Sequence[str], language: str | None) -> str:
    """Une textos com espaços ou, em japonês e chinês, só onde há letras latinas."""
    text = " ".join(text for text in texts if text)
    return unspaced.without_extra_spaces(text) if unspaced.is_unspaced(language) else text
