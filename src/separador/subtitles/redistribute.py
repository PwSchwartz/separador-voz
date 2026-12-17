"""Volta do texto traduzido para os tempos da legenda original.

Cada frase traduzida é repartida entre os blocos de onde veio, na proporção do texto
original, preferindo cortar depois de pontuação. Os tempos dos blocos não mudam; um bloco
em que a tradução não cabe vira blocos consecutivos dentro do mesmo tempo. Num bloco de
diálogo, cada pessoa continua na sua linha, com o travessão do idioma da tradução.
"""

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate

from separador import config
from separador.models import Cue, SubtitleRules
from separador.subtitles import unspaced
from separador.subtitles.builder import (
    capacity,
    ends_sentence,
    fits,
    punctuation_bonus,
    rules_for_language,
    text_width,
)
from separador.subtitles.sentences import (
    Sentence,
    is_dialogue,
    join_texts,
    plain_lines,
)
from separador.subtitles.speakers import dialogue_dash, without_dash
from separador.subtitles.wrap import is_weak_word, normalize_text, wrap_text


def translated_cues(
    cues: Sequence[Cue],
    sentences: Sequence[Sentence],
    translations: Sequence[str],
    language: str,
    rules: SubtitleRules,
) -> list[Cue]:
    """Blocos com o texto traduzido para `language`, numerados de 1 a n.

    `translations[i]` é a tradução de `sentences[i]`; vazia, o texto original é mantido.
    """
    rules = rules_for_language(rules, language)
    pieces: list[list[str]] = [[] for _ in cues]
    for sentence, translation in zip(sentences, translations, strict=True):
        for part, piece in zip(
            sentence.parts, sentence_pieces(sentence, translation, rules), strict=True
        ):
            if piece:
                pieces[part.cue].append(piece)
    result: list[Cue] = []
    for cue, texts in zip(cues, pieces, strict=True):
        if texts:
            result += fit_cue(cue, texts, rules)
        elif result and plain_lines(cue):
            # A tradução ficou curta demais para todos os blocos da frase: o anterior
            # continua na tela até o fim deste.
            result[-1] = replace(result[-1], end=cue.end)
    return [replace(cue, index=index) for index, cue in enumerate(result, start=1)]


def sentence_pieces(sentence: Sentence, translation: str, rules: SubtitleRules) -> list[str]:
    """Um pedaço da tradução para cada trecho da frase (ou o original, sem tradução)."""
    text = clean_translation(translation, rules.language)
    if not text:
        return [part.text for part in sentence.parts]
    return divide(text, [len(part.text) for part in sentence.parts], rules)


def clean_translation(text: str, language: str | None) -> str:
    """Texto do modelo numa linha só, com a pontuação e os espaços do idioma."""
    text = normalize_text(text)
    if language is None or not unspaced.is_unspaced(language):
        return text
    return unspaced.full_width_punctuation(unspaced.without_extra_spaces(text), language)


# --- Frase → pedaços --------------------------------------------------------------------


def divide(text: str, weights: Sequence[int], rules: SubtitleRules) -> list[str]:
    """Divide o texto em um pedaço por peso, perto da proporção entre eles.

    Programação dinâmica sobre os pontos de corte, com os custos de TRANSLATION_CUT_*.
    Só há pedaço vazio se faltarem palavras, e nunca o primeiro.
    """
    if len(weights) == 1:
        return [text]
    units = text_units(text, rules)
    positions = [0.0, *accumulate(text_width(unit, rules) for unit in units)]
    mean = positions[-1] / len(weights)
    goals = [positions[-1] * done / sum(weights) for done in accumulate(weights)]
    best: list[tuple[float, tuple[int, ...]]] = [(0.0, (0,))]  # custo e cortes até cada unidade
    best += [(float("inf"), ())] * len(units)
    for number, goal in enumerate(goals):
        last = number == len(goals) - 1
        following: list[tuple[float, tuple[int, ...]]] = []
        for end in range(len(units) + 1):
            distance = (positions[end] - goal) / mean
            fixed = 0.0 if last else config.TRANSLATION_CUT_DISTANCE_WEIGHT * distance**2
            options = [
                (cost + fixed + _piece_cost(units[cuts[-1] : end], last, rules), (*cuts, end))
                for cost, cuts in best[: end + 1]
                if cuts and not (number == 0 and end == 0)
            ]
            following.append(min(options, default=(float("inf"), ())))
        best = following
    cuts = best[-1][1]
    return [_joined(units[start:end], rules) for start, end in zip(cuts, cuts[1:], strict=False)]


def _piece_cost(units: Sequence[str], last: bool, rules: SubtitleRules) -> float:
    if not units:
        return config.TRANSLATION_CUT_EMPTY_PENALTY
    cost = 0.0
    if text_width(_joined(units, rules), rules) > capacity(rules):
        cost += config.TRANSLATION_CUT_OVERFLOW_PENALTY
    return cost if last else cost + _ending_cost(units[-1])


def _ending_cost(word: str) -> float:
    """Custo de terminar um pedaço nesta palavra; negativo depois de pontuação."""
    word = word.strip()
    if is_weak_word(word):
        return config.TRANSLATION_CUT_WEAK_PENALTY
    if ends_sentence(word):
        return -config.TRANSLATION_CUT_SENTENCE_BONUS
    return -config.TRANSLATION_CUT_CLAUSE_BONUS if punctuation_bonus(word) else 0.0


def text_units(text: str, rules: SubtitleRules) -> list[str]:
    """Pedaços que não se dividem: palavras ou, em japonês e chinês, expressões."""
    if rules.language is not None and unspaced.is_unspaced(rules.language):
        return unspaced.phrase_units(text, rules.max_chars_per_line, rules.language)
    return text.split()


def _joined(units: Sequence[str], rules: SubtitleRules) -> str:
    separator = "" if unspaced.is_unspaced(rules.language) else " "
    return separator.join(units).strip()


# --- Pedaços → blocos -------------------------------------------------------------------


def fit_cue(cue: Cue, texts: Sequence[str], rules: SubtitleRules) -> list[Cue]:
    """Bloco com estes textos, ou vários blocos consecutivos se eles não couberem em um."""
    if len(texts) > 1 and is_dialogue(plain_lines(cue)):
        return _fit_dialogue(cue, texts, rules)
    return _split_cue(cue, join_texts(texts, rules.language), rules)


def _fit_dialogue(cue: Cue, texts: Sequence[str], rules: SubtitleRules) -> list[Cue]:
    """Uma pessoa por linha ou, se não couber ou o idioma não usar diálogos, uma por bloco."""
    texts = [without_dash(text) for text in texts]
    dash = dialogue_dash(rules.language)
    if dash is not None:
        lines = tuple(dash + text for text in texts)
        if _lines_fit(lines, rules):
            return [replace(cue, lines=lines)]
    blocks: list[Cue] = []
    widths = [text_width(text, rules) for text in texts]
    moments = [0.0, *accumulate(width / sum(widths) for width in widths)]
    duration = cue.end - cue.start
    for position, text in enumerate(texts):
        part = Cue(
            index=cue.index,
            start=cue.start + duration * moments[position],
            end=cue.start + duration * moments[position + 1],
            lines=(text,),
            speakers=cue.speakers[position : position + 1],
        )
        blocks += _split_cue(part, text, rules)
    return blocks


def _lines_fit(lines: Sequence[str], rules: SubtitleRules) -> bool:
    return len(lines) <= rules.max_lines and all(
        text_width(line, rules) <= rules.max_chars_per_line for line in lines
    )


def _split_cue(cue: Cue, text: str, rules: SubtitleRules) -> list[Cue]:
    """Divide o bloco ao meio, e de novo cada metade, até tudo caber em max_lines."""
    units = text_units(text, rules)
    if fits(text, rules) or len(units) < 2:
        lines = wrap_text(text, rules.max_chars_per_line, rules.max_lines, rules.language)
        return [replace(cue, lines=lines)]
    first, second = _best_halves(units, rules)
    share = text_width(first, rules) / (text_width(first, rules) + text_width(second, rules))
    middle = cue.start + (cue.end - cue.start) * share
    return [
        *_split_cue(replace(cue, end=middle), first, rules),
        *_split_cue(replace(cue, start=middle), second, rules),
    ]


def _best_halves(units: Sequence[str], rules: SubtitleRules) -> tuple[str, str]:
    """As duas metades mais parecidas, de preferência cortando depois de pontuação."""

    def cost(halves: tuple[str, str]) -> float:
        first, second = (text_width(half, rules) for half in halves)
        distance = (first - second) / (first + second)
        overflow = sum(not fits(half, rules) for half in halves)
        return (
            config.TRANSLATION_CUT_DISTANCE_WEIGHT * distance**2
            + config.TRANSLATION_CUT_OVERFLOW_PENALTY * overflow
            + _ending_cost(halves[0].rsplit(" ", 1)[-1])
        )

    return min(
        (
            (_joined(units[:cut], rules), _joined(units[cut:], rules))
            for cut in range(1, len(units))
        ),
        key=cost,
    )
