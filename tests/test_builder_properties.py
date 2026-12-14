"""Testes de propriedade (hypothesis) do montador de legendas.

Geram transcrições e regras aleatórias válidas e conferem as garantias que os
blocos devem cumprir sempre.
"""

from dataclasses import dataclass

from hypothesis import given, settings
from hypothesis import strategies as st

from separador.models import Cue, Segment, SubtitleRules, Transcript, Word
from separador.subtitles.builder import build_cues

LETTERS = "abcdefghijklmnopqrstuvwxyzáéíóúãõçABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class RawWord:
    text: str
    gap: float  # silêncio antes da palavra
    duration: float


word_text = st.builds(
    lambda body, mark: body + mark,
    st.one_of(
        st.text(LETTERS, min_size=1, max_size=12),
        st.text(LETTERS, min_size=30, max_size=70),  # palavras gigantes, de vez em quando
    ),
    st.sampled_from(["", "", "", "", ".", ",", "?", "!", "…"]),
)
raw_word = st.builds(
    RawWord,
    word_text,
    st.floats(0.0, 2.0, allow_nan=False),
    st.floats(0.01, 1.5, allow_nan=False),
)
raw_segments = st.lists(st.lists(raw_word, min_size=1, max_size=15), max_size=8)


@st.composite
def subtitle_rules(draw: st.DrawFn) -> SubtitleRules:
    min_duration = draw(st.floats(0.3, 2.0))
    return SubtitleRules(
        max_chars_per_line=draw(st.integers(8, 50)),
        max_lines=draw(st.integers(1, 3)),
        min_duration=min_duration,
        max_duration=min_duration + draw(st.floats(0.5, 6.0)),
        pause_split=draw(st.floats(0.1, 2.0)),
        max_chars_per_second=draw(st.floats(5.0, 30.0)),
        min_gap=draw(st.floats(0.0, 0.3)),
    )


def make_transcript(segments: list[list[RawWord]]) -> Transcript:
    """Transcrição com tempos crescentes a partir das palavras sorteadas."""
    built: list[Segment] = []
    time = 0.0
    for raw_words in segments:
        words: list[Word] = []
        for raw in raw_words:
            start = round(time + raw.gap, 3)
            end = round(start + raw.duration, 3)
            words.append(Word(raw.text, start, end, 0.9))
            time = end
        text = " ".join(w.text for w in words)
        built.append(Segment(text, words[0].start, words[-1].end, tuple(words)))
    return Transcript(language="pt", segments=tuple(built))


def words_per_cue(cues: list[Cue], words: tuple[Word, ...]) -> list[list[Word]]:
    """Reparte as palavras entre os blocos, pela quantidade de caracteres de cada um."""
    groups: list[list[Word]] = []
    position = 0
    for cue in cues:
        size = len("".join(cue.lines).replace(" ", ""))
        group: list[Word] = []
        while size > 0:
            group.append(words[position])
            size -= len(words[position].text)
            position += 1
        assert size == 0, "um bloco terminou no meio de uma palavra"
        groups.append(group)
    assert position == len(words)
    return groups


@settings(max_examples=300, deadline=None)
@given(raw_segments, subtitle_rules())
def test_cue_invariants(segments: list[list[RawWord]], rules: SubtitleRules) -> None:
    transcript = make_transcript(segments)
    cues = build_cues(transcript, rules)
    words = transcript.words

    # Todas as palavras aparecem, na mesma ordem, sem duplicar nem perder nenhuma.
    assert "".join(w.text for w in words) == "".join(
        "".join(cue.lines).replace(" ", "") for cue in cues
    )
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))

    for cue in cues:
        assert 1 <= len(cue.lines) <= rules.max_lines
        for line in cue.lines:
            assert len(line) <= rules.max_chars_per_line or " " not in line

    groups = words_per_cue(cues, words)
    for index, (cue, group) in enumerate(zip(cues, groups, strict=True)):
        # Cada bloco começa no início da sua primeira palavra.
        assert cue.start == group[0].start
        assert cue.end > cue.start
        if index + 1 < len(cues):
            following = cues[index + 1]
            assert cue.start < following.start
            assert cue.end <= following.start  # nunca sobrepõe
            natural_end = max(w.end for w in group)
            if cue.end > natural_end + 1e-9:  # houve extensão
                assert following.start - cue.end >= rules.min_gap - 1e-9
