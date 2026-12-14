"""Montagem dos blocos de legenda (Cue) a partir das palavras transcritas.

As palavras são percorridas em ordem e agrupadas em blocos; cada bloco começa
no início da sua primeira palavra. Depois o fim de cada bloco é estendido para
respeitar a duração mínima e a velocidade de leitura, sem invadir o próximo.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from separador import config
from separador.errors import SubtitleError
from separador.models import Cue, SubtitleRules, Transcript
from separador.subtitles.wrap import normalize_text, wrap_text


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


def group_words(words: Sequence[TimedWord], rules: SubtitleRules) -> list[list[TimedWord]]:
    """Agrupa as palavras em blocos, fechando o atual quando should_close indicar."""
    groups: list[list[TimedWord]] = []
    current = [words[0]]
    for word in words[1:]:
        if should_close(current, word, rules):
            groups.append(current)
            current = [word]
        else:
            current.append(word)
    groups.append(current)
    return groups


def should_close(current: Sequence[TimedWord], following: TimedWord, rules: SubtitleRules) -> bool:
    """Indica se o bloco `current` deve terminar antes da palavra `following`."""
    last = current[-1]
    if following.start - last.end >= rules.pause_split:
        return True
    if following.end - current[0].start > rules.max_duration:
        return True
    if not fits(text_of([*current, following]), rules):
        return True
    fill = len(text_of(current)) / capacity(rules)
    if following.segment != last.segment and fill >= config.SUBTITLE_SEGMENT_BREAK_MIN_FILL:
        return True
    return ends_sentence(last.text) and fill >= config.SUBTITLE_SENTENCE_BREAK_MIN_FILL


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
