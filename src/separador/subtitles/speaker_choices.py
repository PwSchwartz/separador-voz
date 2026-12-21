"""Escolhas do painel de falantes aplicadas à transcrição e à legenda.

Juntar e excluir pessoas muda a transcrição antes da montagem dos blocos: as palavras de quem
foi excluído somem, inclusive das falas de um bloco de diálogo, e quem foi juntado passa a ter
o número da pessoa que fica. O nome de quem fala é posto nos blocos já montados (e nos
traduzidos), só quando muda quem fala.
"""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import groupby

from separador import config
from separador.models import Cue, Segment, SpeakerChoices, SpeakerSummary, SubtitleRules, Transcript
from separador.subtitles.redistribute import fit_cue
from separador.subtitles.sentences import is_dialogue, join_texts, plain_lines
from separador.subtitles.speakers import without_dash

_PAUSE = config.SPEAKER_UTTERANCE_PAUSE_SECONDS


def apply_choices(transcript: Transcript, choices: SpeakerChoices) -> Transcript:
    """A transcrição sem as pessoas excluídas e com as juntadas sob um número só."""
    segments: list[Segment] = []
    for segment in transcript.segments:
        words = tuple(
            word if word.speaker is None else replace(word, speaker=choices.group_of(word.speaker))
            for word in segment.words
            if word.speaker is None or choices.is_included(word.speaker)
        )
        if len(words) == len(segment.words):
            segments.append(replace(segment, words=words))
        elif words:  # o texto do segmento passa a ser o das palavras que ficaram
            text = join_texts([word.text for word in words], transcript.language)
            segments.append(Segment(text, words[0].start, words[-1].end, words))
    return replace(transcript, segments=tuple(segments))


def speaker_summaries(transcript: Transcript, choices: SpeakerChoices) -> list[SpeakerSummary]:
    """Tempo de fala e número de falas de cada pessoa, com as juntadas já somadas."""
    spoken: dict[int, list[float]] = {}
    for speaker, start, end in utterances(transcript):
        spoken.setdefault(choices.group_of(speaker), []).append(end - start)
    members: dict[int, list[int]] = {}
    for speaker in sorted({word.speaker for word in transcript.words if word.speaker is not None}):
        members.setdefault(choices.group_of(speaker), []).append(speaker)
    return [
        SpeakerSummary(group, sum(spoken.get(group, [])), len(spoken.get(group, [])), tuple(found))
        for group, found in sorted(members.items())
    ]


def utterances(transcript: Transcript) -> Iterator[tuple[int, float, float]]:
    """Cada fala (pessoa, início, fim): palavras seguidas da mesma pessoa, sem pausa longa."""
    for speaker, group in groupby(transcript.words, key=lambda word: word.speaker):
        if speaker is None:
            continue
        words = list(group)
        first = 0
        for index in range(1, len(words) + 1):
            last = index == len(words)
            if last or words[index].start - words[index - 1].end >= _PAUSE:
                yield speaker, words[first].start, words[index - 1].end
                first = index


# --- Nome de quem fala ---------------------------------------------------------------------


def speaker_label(speaker: int, choices: SpeakerChoices, language: str | None) -> str:
    """O que vem antes da fala, como "[Thom] " ou, sem nome, "[person 2] " em inglês."""
    name = choices.name_of(speaker)
    if name is None:
        generic = config.SPEAKER_LANGUAGE_GENERIC_NAME.get(
            language or "", config.SPEAKER_GENERIC_NAME
        )
        name = generic.format(choices.group_of(speaker))
    pattern = config.SPEAKER_LANGUAGE_LABEL_FORMAT.get(language or "", config.SPEAKER_LABEL_FORMAT)
    return pattern.format(name)


def with_speaker_names(
    cues: Sequence[Cue], choices: SpeakerChoices, rules: SubtitleRules
) -> list[Cue]:
    """Os blocos com o nome de quem fala sempre que muda a pessoa (e em cada fala de diálogo).

    `rules` são as do idioma do texto. Um bloco que deixa de caber é dividido no próprio tempo.
    """
    result: list[Cue] = []
    previous: int | None = None
    for cue in cues:
        result += _named(cue, previous, choices, rules)
        previous = cue.speakers[-1] if cue.speakers else previous
    return [replace(cue, index=index) for index, cue in enumerate(result, start=1)]


def _named(
    cue: Cue, previous: int | None, choices: SpeakerChoices, rules: SubtitleRules
) -> list[Cue]:
    lines = plain_lines(cue)
    if len(cue.speakers) > 1 and is_dialogue(lines):
        texts = [
            speaker_label(speaker, choices, rules.language) + without_dash(line)
            for speaker, line in zip(cue.speakers, lines, strict=False)
        ]
        return fit_cue(cue, texts, rules)
    if len(cue.speakers) != 1 or cue.speakers[0] == previous:
        return [cue]
    label = speaker_label(cue.speakers[0], choices, rules.language)
    return fit_cue(cue, [label + join_texts(lines, rules.language)], rules)
