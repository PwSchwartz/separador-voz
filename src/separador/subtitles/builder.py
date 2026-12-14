"""Montagem dos blocos de legenda (Cue) a partir das palavras transcritas.

As palavras são percorridas em ordem e agrupadas em blocos; cada bloco começa
no início da sua primeira palavra. Depois o fim de cada bloco é estendido para
respeitar a duração mínima e a velocidade de leitura, sem invadir o próximo.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from separador import config
from separador.errors import SubtitleError
from separador.models import Cue, SubtitleRules, Transcript
from separador.subtitles.wrap import is_weak_word, normalize_text, wrap_text


@dataclass(frozen=True, slots=True)
class TimedWord:
    """Palavra com tempos saneados e o índice do segmento do Whisper de onde veio."""

    text: str
    start: float
    end: float
    segment: int


def build_cues(transcript: Transcript, rules: SubtitleRules) -> list[Cue]:
    """Blocos de legenda numerados de 1 a n, em ordem e sem sobreposição."""
    words = timed_words(transcript)
    if not words:
        return []
    groups = group_words(words, rules)
    cues: list[Cue] = []
    for index, group in enumerate(groups):
        next_start = groups[index + 1][0].start if index + 1 < len(groups) else None
        cues.append(make_cue(index + 1, group, next_start, rules))
    return cues


def timed_words(transcript: Transcript) -> list[TimedWord]:
    """Palavras em ordem, sem as vazias, com inícios estritamente crescentes.

    Tempos reais já crescentes ficam intactos; só empates ou recuos (raros no
    Whisper) são empurrados em SUBTITLE_TIME_EPSILON, o que garante blocos em ordem.
    """
    words: list[TimedWord] = []
    for segment_index, segment in enumerate(transcript.segments):
        for word in segment.words:
            text = word.text.strip()
            if not text:
                continue
            start = word.start
            if words and start < words[-1].start + config.SUBTITLE_TIME_EPSILON:
                start = words[-1].start + config.SUBTITLE_TIME_EPSILON
            words.append(TimedWord(text, start, max(word.end, start), segment_index))
    return words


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
    fill = len(text_of(current)) / capacity(rules)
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
        if cut == end or len(text_of(words[start:cut])) >= min_chars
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
    chars = len(words[cut].text)
    index = cut + 1
    while index < len(words) and chars <= limit:
        previous, word = words[index - 1], words[index]
        if ends_sentence(previous.text) or word.segment != previous.segment:
            break
        if word.start - previous.end >= rules.pause_split:
            break
        chars += 1 + len(word.text)
        index += 1
    return index


def cut_cost(block: Sequence[TimedWord], tail: Sequence[TimedWord], rules: SubtitleRules) -> float:
    """Nota de um ponto de quebra (menor é melhor), com os pesos de SUBTITLE_CUT_*."""
    block_chars = len(text_of(block))
    tail_text = text_of(tail)
    total = capacity(rules)
    cost = -punctuation_bonus(block[-1].text)
    if is_weak_word(block[-1].text):
        cost += config.SUBTITLE_CUT_WEAK_PENALTY
    if len(tail_text) < config.SUBTITLE_CUT_SHORT_TAIL_FRACTION * total:
        cost += config.SUBTITLE_CUT_SHORT_TAIL_PENALTY
    if fits(tail_text, rules):
        cost += config.SUBTITLE_CUT_BALANCE_WEIGHT * abs(block_chars - len(tail_text)) / total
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
    return normalize_text(" ".join(word.text for word in words))


def capacity(rules: SubtitleRules) -> int:
    """Total de caracteres que um bloco comporta."""
    return rules.max_lines * rules.max_chars_per_line


def fits(text: str, rules: SubtitleRules) -> bool:
    """Indica se o texto cabe nas linhas de um bloco."""
    try:
        wrap_text(text, rules.max_chars_per_line, rules.max_lines)
    except SubtitleError:
        return False
    return True


def ends_sentence(text: str) -> bool:
    """Indica se a palavra termina com pontuação final (. ? ! …)."""
    return text.endswith(config.SUBTITLE_SENTENCE_END)


def make_cue(
    index: int, group: Sequence[TimedWord], next_start: float | None, rules: SubtitleRules
) -> Cue:
    """Cria o bloco do grupo, com o fim estendido conforme as regras."""
    text = text_of(group)
    start = group[0].start
    natural_end = max(max(word.end for word in group), start + config.SUBTITLE_TIME_EPSILON)
    end = extended_end(start, natural_end, len(text), next_start, rules)
    lines = wrap_text(text, rules.max_chars_per_line, rules.max_lines)
    return Cue(index=index, start=start, end=end, lines=lines)


def extended_end(
    start: float,
    natural_end: float,
    chars: int,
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
