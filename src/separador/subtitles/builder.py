"""Montagem dos blocos de legenda (Cue) a partir das palavras transcritas.

As palavras são percorridas em ordem e agrupadas em blocos; cada bloco começa
no início da sua primeira palavra. Depois o fim de cada bloco é estendido para
respeitar a duração mínima e a velocidade de leitura, sem invadir o próximo.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from separador import config
from separador.models import Cue, Segment, SubtitleRules, Transcript
from separador.subtitles import unspaced
from separador.subtitles.wrap import is_weak_word, lines_needed, normalize_text, wrap_text


@dataclass(frozen=True, slots=True)
class TimedWord:
    """Palavra com tempos saneados e o índice do segmento do Whisper de onde veio.

    Nos idiomas sem espaços, é uma expressão de vários caracteres (unspaced.Phrase).
    """

    text: str
    start: float
    end: float
    segment: int
    space_before: bool = True


def build_cues(transcript: Transcript, rules: SubtitleRules) -> list[Cue]:
    """Blocos de legenda numerados de 1 a n, em ordem e sem sobreposição."""
    rules = rules_for_language(rules, transcript.language)
    words = timed_words(transcript, rules)
    if not words:
        return []
    groups = group_words(words, rules)
    cues: list[Cue] = []
    for index, group in enumerate(groups):
        next_start = groups[index + 1][0].start if index + 1 < len(groups) else None
        cues.append(make_cue(index + 1, group, next_start, rules))
    return cues


def rules_for_language(rules: SubtitleRules, language: str) -> SubtitleRules:
    """Regras ajustadas ao idioma do texto.

    Nos idiomas com limites próprios (japonês, chinês e coreano), o tamanho da linha e a
    velocidade de leitura são os do idioma, a menos que os pedidos sejam ainda menores.
    """
    if language not in config.SUBTITLE_LANGUAGE_MAX_CHARS:
        return replace(rules, language=language)
    speed = config.SUBTITLE_LANGUAGE_MAX_CHARS_PER_SECOND[language]
    return replace(
        rules,
        language=language,
        max_chars_per_line=min(
            rules.max_chars_per_line, config.SUBTITLE_LANGUAGE_MAX_CHARS[language]
        ),
        max_chars_per_second=min(rules.max_chars_per_second, speed),
    )


def timed_words(transcript: Transcript, rules: SubtitleRules) -> list[TimedWord]:
    """Palavras em ordem, sem as vazias, com inícios estritamente crescentes.

    Tempos reais já crescentes ficam intactos; só empates ou recuos (raros no
    Whisper) são empurrados em SUBTITLE_TIME_EPSILON, o que garante blocos em ordem.
    """
    words: list[TimedWord] = []
    for segment_index, segment in enumerate(transcript.segments):
        for word in segment_words(segment, segment_index, rules, words[-1].text if words else ""):
            start = word.start
            if words and start < words[-1].start + config.SUBTITLE_TIME_EPSILON:
                start = words[-1].start + config.SUBTITLE_TIME_EPSILON
            words.append(replace(word, start=start, end=max(word.end, start)))
    return words


def segment_words(
    segment: Segment, index: int, rules: SubtitleRules, previous: str
) -> Iterator[TimedWord]:
    """Palavras não vazias do segmento ou, nos idiomas sem espaços, as suas expressões.

    `previous` é a última palavra do segmento anterior ("" se não houver).
    """
    language = rules.language
    if language is None or not unspaced.is_unspaced(language):
        for word in segment.words:
            if text := word.text.strip():
                yield TimedWord(text, word.start, word.end, index)
        return
    found = unspaced.phrases(segment, language, rules.pause_split, rules.max_chars_per_line)
    for position, phrase in enumerate(found):
        space = phrase.space_before or (
            position == 0 and unspaced.needs_space(previous, phrase.text)
        )
        yield TimedWord(phrase.text, phrase.start, phrase.end, index, space)


class CloseReason(StrEnum):
    """Motivo para fechar o bloco atual antes da próxima palavra."""

    PAUSE = "pausa"
    DURATION = "duração"
    CAPACITY = "capacidade"
    SEGMENT = "segmento"
    SENTENCE = "fim de frase"


def group_words(words: Sequence[TimedWord], rules: SubtitleRules) -> list[list[TimedWord]]:
    """Agrupa as palavras em blocos, fechando o atual quando close_reason indicar.

    No fechamento por capacidade, o bloco termina no melhor ponto de quebra (best_cut),
    não necessariamente na última palavra que coube; o resto vai para o próximo bloco.
    """
    groups: list[list[TimedWord]] = []
    start = 0
    index = 1
    while index < len(words):
        reason = close_reason(words[start:index], words[index], rules)
        if reason is None:
            index += 1
            continue
        cut = best_cut(words, start, index, rules) if reason is CloseReason.CAPACITY else index
        groups.append(list(words[start:cut]))
        start, index = cut, cut + 1
    groups.append(list(words[start:]))
    return groups


def close_reason(
    current: Sequence[TimedWord], following: TimedWord, rules: SubtitleRules
) -> CloseReason | None:
    """Motivo para o bloco `current` terminar antes de `following`, ou None se não deve."""
    last = current[-1]
    if following.start - last.end >= rules.pause_split:
        return CloseReason.PAUSE
    if following.end - current[0].start > rules.max_duration:
        return CloseReason.DURATION
    if not fits(text_of([*current, following]), rules):
        return CloseReason.CAPACITY
    fill = text_width(text_of(current), rules) / capacity(rules)
    if following.segment != last.segment and fill >= config.SUBTITLE_SEGMENT_BREAK_MIN_FILL:
        return CloseReason.SEGMENT
    if ends_sentence(last.text) and fill >= config.SUBTITLE_SENTENCE_BREAK_MIN_FILL:
        return CloseReason.SENTENCE
    return None


def best_cut(words: Sequence[TimedWord], start: int, end: int, rules: SubtitleRules) -> int:
    """Melhor ponto de quebra para o bloco words[start:end], que encheu.

    Devolve o índice da primeira palavra do próximo bloco. Candidatos: os pontos em
    que o bloco fica com pelo menos SUBTITLE_CUT_MIN_FILL da capacidade, mais o
    próprio `end` (quebra na última palavra que coube). Vence o de menor cut_cost;
    no empate, o mais à frente.
    """
    min_chars = config.SUBTITLE_CUT_MIN_FILL * capacity(rules)
    candidates = [
        cut
        for cut in range(start + 1, end + 1)
        if cut == end or text_width(text_of(words[start:cut]), rules) >= min_chars
    ]
    return min(
        candidates,
        key=lambda cut: (
            cut_cost(words[start:cut], words[cut : natural_end(words, cut, rules)], rules),
            -cut,
        ),
    )


def natural_end(words: Sequence[TimedWord], cut: int, rules: SubtitleRules) -> int:
    """Índice onde a sobra que começa em `cut` terminaria de forma natural.

    Fechamentos naturais: pausa longa, fim de frase, troca de segmento ou fim do texto.
    A busca para assim que a sobra passa da capacidade, pois aí já não cabe num bloco.
    """
    limit = capacity(rules)
    chars = text_width(words[cut].text, rules)
    index = cut + 1
    while index < len(words) and chars <= limit:
        previous, word = words[index - 1], words[index]
        if ends_sentence(previous.text) or word.segment != previous.segment:
            break
        if word.start - previous.end >= rules.pause_split:
            break
        chars += text_width(" " * word.space_before + word.text, rules)
        index += 1
    return index


def cut_cost(block: Sequence[TimedWord], tail: Sequence[TimedWord], rules: SubtitleRules) -> float:
    """Nota de um ponto de quebra (menor é melhor), com os pesos de SUBTITLE_CUT_*."""
    block_chars = text_width(text_of(block), rules)
    tail_text = text_of(tail)
    tail_chars = text_width(tail_text, rules)
    total = capacity(rules)
    cost = -punctuation_bonus(block[-1].text)
    if is_weak_word(block[-1].text):
        cost += config.SUBTITLE_CUT_WEAK_PENALTY
    if tail_chars < config.SUBTITLE_CUT_SHORT_TAIL_FRACTION * total:
        cost += config.SUBTITLE_CUT_SHORT_TAIL_PENALTY
    if fits(tail_text, rules):
        cost += config.SUBTITLE_CUT_BALANCE_WEIGHT * abs(block_chars - tail_chars) / total
    else:
        cost += config.SUBTITLE_CUT_FILL_WEIGHT * (total - block_chars) / total
    return cost


def punctuation_bonus(word: str) -> float:
    """Bônus por quebrar logo depois desta palavra, conforme a pontuação no fim dela."""
    if ends_sentence(word):
        return config.SUBTITLE_CUT_SENTENCE_BONUS
    if word.endswith(config.SUBTITLE_CLAUSE_PUNCTUATION):
        return config.SUBTITLE_CUT_CLAUSE_BONUS
    return 0.0


def text_of(words: Sequence[TimedWord]) -> str:
    """Texto normalizado de um grupo de palavras."""
    return normalize_text("".join(" " * word.space_before + word.text for word in words))


def text_width(text: str, rules: SubtitleRules) -> float:
    """Tamanho do texto, na unidade dos limites do idioma."""
    return unspaced.display_width(text) if unspaced.is_unspaced(rules.language) else len(text)


def capacity(rules: SubtitleRules) -> int:
    """Total de caracteres que um bloco comporta."""
    return rules.max_lines * rules.max_chars_per_line


def fits(text: str, rules: SubtitleRules) -> bool:
    """Indica se o texto cabe nas linhas de um bloco."""
    return lines_needed(text, rules.max_chars_per_line, rules.language) <= rules.max_lines


def ends_sentence(text: str) -> bool:
    """Indica se a palavra termina com pontuação final (SUBTITLE_SENTENCE_END)."""
    return text.endswith(config.SUBTITLE_SENTENCE_END)


def make_cue(
    index: int, group: Sequence[TimedWord], next_start: float | None, rules: SubtitleRules
) -> Cue:
    """Cria o bloco do grupo, com o fim estendido conforme as regras."""
    text = text_of(group)
    start = group[0].start
    natural_end = max(max(word.end for word in group), start + config.SUBTITLE_TIME_EPSILON)
    end = extended_end(start, natural_end, text_width(text, rules), next_start, rules)
    lines = wrap_text(text, rules.max_chars_per_line, rules.max_lines, rules.language)
    return Cue(index=index, start=start, end=end, lines=lines)


def extended_end(
    start: float,
    natural_end: float,
    chars: float,
    next_start: float | None,
    rules: SubtitleRules,
) -> float:
    """Fim do bloco depois de aplicar duração mínima e velocidade de leitura.

    A extensão não passa de max_duration nem chega a menos de min_gap do próximo
    bloco; se não houver espaço, fica o que der. O bloco nunca invade o próximo.
    """
    wanted = max(start + rules.min_duration, start + chars / rules.max_chars_per_second)
    wanted = min(wanted, start + rules.max_duration)
    if next_start is None:
        return max(natural_end, wanted)
    end = natural_end
    if wanted > natural_end:
        end = max(natural_end, min(wanted, next_start - rules.min_gap))
    return max(min(end, next_start), start + config.SUBTITLE_TIME_EPSILON)
