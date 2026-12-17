"""Regras da legenda com falas separadas por pessoa.

Quando muda quem fala, começa outro bloco. Duas falas seguidas só dividem um bloco, com
travessão e uma pessoa por linha, se sozinha uma delas ficaria curta ou rápida demais.
"""

from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby

from separador import config
from separador.models import Segment, Transcript, Word


def with_speakers(transcript: Transcript, speakers: Sequence[int]) -> Transcript:
    """A transcrição com quem diz cada palavra (um número por item de `transcript.words`)."""
    numbers = iter(steady_speakers(transcript.words, speakers))
    segments: list[Segment] = []
    for segment in transcript.segments:
        words = tuple(replace(word, speaker=next(numbers)) for word in segment.words)
        segments.append(replace(segment, words=words))
    return replace(transcript, segments=tuple(segments))


def steady_speakers(words: Sequence[Word], speakers: Sequence[int]) -> list[int]:
    """Desfaz as trocas de pessoa curtas demais no meio de uma frase ("Oh," / "whatever.").

    Só vale em frases contínuas e com pontuação final: sem ela, não dá para saber se as
    palavras são mesmo da mesma frase.
    """
    result = list(speakers)
    start = 0
    for index, word in enumerate(words):
        ends = word.text.rstrip().endswith(config.SUBTITLE_SENTENCE_END)
        last = index + 1 == len(words)
        pause = 0.0 if last else words[index + 1].start - word.end
        if ends:
            result[start : index + 1] = _without_flickers(result[start : index + 1])
        if ends or pause >= config.SUBTITLE_SPEAKER_FLICKER_PAUSE_SECONDS:
            start = index + 1
    return result


def _without_flickers(speakers: list[int]) -> list[int]:
    """Entrega cada trecho curto ao vizinho mais longo, começando pelo mais curto."""
    runs = [[speaker, len(list(group))] for speaker, group in groupby(speakers)]
    while len(runs) > 1:
        shortest = min(range(len(runs)), key=lambda position: runs[position][1])
        if runs[shortest][1] > config.SUBTITLE_SPEAKER_FLICKER_WORDS:
            break
        neighbors = runs[max(shortest - 1, 0) : shortest] + runs[shortest + 1 : shortest + 2]
        runs[shortest][0] = max(neighbors, key=lambda run: run[1])[0]
        merged = [[speaker, sum(run[1] for run in group)] for speaker, group in _by_speaker(runs)]
        runs = merged
    return [speaker for speaker, size in runs for _ in range(size)]


def _by_speaker(runs: Sequence[list[int]]) -> list[tuple[int, list[list[int]]]]:
    return [(speaker, list(group)) for speaker, group in groupby(runs, key=lambda run: run[0])]


def dialogue_dash(language: str | None) -> str | None:
    """O que abre cada fala de um bloco de diálogo, ou None se o idioma não usa esse bloco."""
    if language is None:
        return config.SUBTITLE_DIALOGUE_DASH
    return config.SUBTITLE_LANGUAGE_DIALOGUE_DASH.get(language, config.SUBTITLE_DIALOGUE_DASH)


def without_dash(line: str) -> str:
    """A fala sem o travessão que a abre."""
    for dash in config.SUBTITLE_DIALOGUE_DASHES:
        if line.startswith(dash):
            return line[len(dash) :].lstrip()
    return line
