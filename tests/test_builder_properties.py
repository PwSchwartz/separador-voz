"""Testes de propriedade (hypothesis) do montador de legendas.

Geram transcrições e regras aleatórias válidas e conferem as garantias que os
blocos devem cumprir sempre.
"""

import re
from dataclasses import dataclass, replace
from itertools import groupby

from hypothesis import given, settings
from hypothesis import strategies as st

from separador import config
from separador.models import Cue, Segment, SubtitleRules, Transcript, Word
from separador.subtitles.builder import build_cues, rules_for_language
from separador.subtitles.speakers import dialogue_dash, without_dash
from separador.subtitles.unspaced import display_width
from separador.subtitles.wrap import wrap_text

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


def make_transcript(segments: list[list[RawWord]], language: str = "pt") -> Transcript:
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
    return Transcript(language=language, segments=tuple(built))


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


# --- Falas por pessoa -------------------------------------------------------------------

# Frases curtas e quase sem pausas, para haver muitos blocos de diálogo.
quick_word = st.builds(
    RawWord,
    st.builds(
        lambda body, mark: body + mark,
        st.text(LETTERS, min_size=1, max_size=8),
        st.sampled_from(["", ".", ".", "?", "!"]),
    ),
    st.floats(0.0, 0.2, allow_nan=False),
    st.floats(0.01, 0.4, allow_nan=False),
)
talk_segments = st.lists(
    st.lists(st.one_of(raw_word, quick_word, quick_word), min_size=1, max_size=15), max_size=6
)
speaker_numbers = st.lists(st.integers(1, 4), min_size=1, max_size=40)


def with_random_speakers(transcript: Transcript, numbers: list[int]) -> Transcript:
    """Quem fala muda de acordo com `numbers`, repetidos até o fim da transcrição."""
    spoken = iter(range(len(transcript.words)))
    segments = [
        replace(
            segment,
            words=tuple(
                replace(word, speaker=numbers[next(spoken) % len(numbers)])
                for word in segment.words
            ),
        )
        for segment in transcript.segments
    ]
    return replace(transcript, segments=tuple(segments))


def check_speaker_blocks(cues: list[Cue], language: str) -> None:
    """Uma pessoa por bloco ou, com travessão, duas pessoas, uma em cada linha."""
    for cue in cues:
        assert 1 <= len(cue.speakers) <= 2
        if len(cue.speakers) == 2:
            dash = dialogue_dash(language)
            assert dash is not None
            assert len(cue.lines) == 2
            assert cue.speakers[0] != cue.speakers[1]
            assert all(line.startswith(dash) for line in cue.lines)


def speech_by_person(cues: list[Cue]) -> list[tuple[int, str]]:
    """O que cada pessoa diz, em ordem, sem travessões nem espaços."""
    parts = [
        (speaker, without_dash(line))
        for cue in cues
        for speaker, line in (
            zip(cue.speakers, cue.lines, strict=True)
            if len(cue.speakers) > 1
            else ((cue.speakers[0], line) for line in cue.lines)
        )
    ]
    return [
        (speaker, same_marks("".join(text for _, text in group)))
        for speaker, group in groupby(parts, key=lambda part: part[0])
    ]


def spoken_by_person(transcript: Transcript) -> list[tuple[int | None, str]]:
    return [
        (speaker, same_marks("".join(word.text for word in group)))
        for speaker, group in groupby(transcript.words, key=lambda word: word.speaker)
    ]


@settings(max_examples=300, deadline=None)
@given(talk_segments, subtitle_rules(), speaker_numbers, st.sampled_from(["pt", "en", "ko"]))
def test_speaker_cue_invariants(
    segments: list[list[RawWord]], rules: SubtitleRules, numbers: list[int], language: str
) -> None:
    transcript = with_random_speakers(make_transcript(segments, language), numbers)
    cues = build_cues(transcript, rules)
    applied = rules_for_language(rules, language)
    check_speaker_blocks(cues, language)
    # Todas as palavras aparecem, na mesma ordem e com a pessoa que as disse.
    assert speech_by_person(cues) == spoken_by_person(transcript)
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))
    starts = {word.start for word in transcript.words}
    for cue in cues:
        assert 1 <= len(cue.lines) <= rules.max_lines
        assert cue.start in starts
        for line in cue.lines:
            assert len(line) <= applied.max_chars_per_line or " " not in line
        if len(cue.speakers) == 2:
            assert cue.end - cue.start <= rules.max_duration + 1e-9
    for cue, following in zip(cues, cues[1:], strict=False):
        assert cue.start < cue.end <= following.start


# --- Idiomas sem espaços entre as palavras ----------------------------------------------

KANJI_AND_KANA = (
    "敵気後武器回復今日動画見待宝箱开始游戏我们现在あいうえおかきくけことのにはをがセブポイント"
)
CLOSING = "。、！？，…」"
# Trechos que não podem ser cortados: letras latinas e números.
LATIN_RUN = re.compile(r"[A-Za-z0-9]+")

full_width_body = st.text(KANJI_AND_KANA, min_size=1, max_size=4)
unspaced_word = st.builds(
    RawWord,
    st.builds(
        lambda body, mark: body + mark,
        st.one_of(
            full_width_body,
            full_width_body,
            st.sampled_from(["OK", "7", "000", "Boss", "Anticonstitutional", "敵" * 40]),
        ),
        st.sampled_from(["", "", "", "", "。", "、", "！", "？", ",", "?", "っ", "ー", "…", "「"]),
    ),
    st.floats(0.0, 2.0, allow_nan=False),
    st.floats(0.01, 1.5, allow_nan=False),
)
# De vez em quando a pontuação (ou um kana pequeno) vem num pedaço só dela.
loose_mark = st.builds(
    RawWord,
    st.sampled_from(["。", "、", "！", "ー", "っ", "」"]),
    st.floats(0.0, 1.0, allow_nan=False),
    st.floats(0.01, 0.5, allow_nan=False),
)
unspaced_segment = st.builds(
    lambda first, rest: [first, *rest],
    unspaced_word,
    st.lists(st.one_of(unspaced_word, unspaced_word, loose_mark), max_size=20),
)
unspaced_language = st.sampled_from(sorted(config.LANGUAGES_WITHOUT_SPACES))


def same_marks(text: str) -> str:
    """Texto sem espaços e com a pontuação latina e a do idioma igualadas."""
    return re.sub(r"\s", "", text).translate(str.maketrans("、，？！", ",,?!"))


def breakable(line: str) -> bool:
    """Indica se a linha poderia ser dividida em algum ponto."""
    return any(
        not (
            LATIN_RUN.fullmatch(before + after)
            or after in config.SUBTITLE_NO_LINE_START | config.SUBTITLE_SMALL_KANA
            or before in config.SUBTITLE_NO_LINE_END
        )
        for before, after in zip(line, line[1:], strict=False)
    )


def check_unspaced_lines(lines: tuple[str, ...], max_chars: int) -> None:
    for line in lines:
        assert line == line.strip() != ""
        assert line[0] not in config.SUBTITLE_NO_LINE_START
        assert display_width(line) <= max_chars or not breakable(line)
        # Só há espaço entre letras latinas, nunca entre caracteres japoneses ou chineses.
        for index in (i for i, char in enumerate(line) if char == " "):
            assert display_width(line[index - 1] + line[index + 1]) == 1


@settings(max_examples=300, deadline=None)
@given(st.lists(unspaced_segment, max_size=6), subtitle_rules(), unspaced_language)
def test_unspaced_cue_invariants(
    segments: list[list[RawWord]], rules: SubtitleRules, language: str
) -> None:
    transcript = make_transcript(segments, language)
    cues = build_cues(transcript, rules)
    applied = rules_for_language(rules, language)
    assert applied.max_chars_per_line <= config.SUBTITLE_LANGUAGE_MAX_CHARS[language]

    # Todo o texto aparece, na mesma ordem, sem duplicar nem perder nada.
    spoken = "".join(word.text for word in transcript.words)
    assert same_marks("".join("".join(cue.lines) for cue in cues)) == same_marks(spoken)
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))

    for cue in cues:
        assert 1 <= len(cue.lines) <= rules.max_lines
        check_unspaced_lines(cue.lines, applied.max_chars_per_line)
    if cues:
        assert cues[0].start == transcript.words[0].start
    for cue, following in zip(cues, cues[1:], strict=False):
        assert cue.start < cue.end <= following.start


@settings(max_examples=300, deadline=None)
@given(st.lists(unspaced_segment, max_size=6), subtitle_rules(), speaker_numbers, unspaced_language)
def test_unspaced_speaker_cue_invariants(
    segments: list[list[RawWord]], rules: SubtitleRules, numbers: list[int], language: str
) -> None:
    transcript = with_random_speakers(make_transcript(segments, language), numbers)
    cues = build_cues(transcript, rules)
    applied = rules_for_language(rules, language)
    check_speaker_blocks(cues, language)
    assert speech_by_person(cues) == spoken_by_person(transcript)
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))
    for cue in cues:
        assert 1 <= len(cue.lines) <= rules.max_lines
        if len(cue.speakers) == 2:
            assert all(display_width(line) <= applied.max_chars_per_line for line in cue.lines)
    for cue, following in zip(cues, cues[1:], strict=False):
        assert cue.start < cue.end <= following.start


@settings(max_examples=300, deadline=None)
@given(
    st.text(KANJI_AND_KANA + CLOSING + "「ーっOK7 ", max_size=60),
    st.integers(2, 16),
    unspaced_language,
)
def test_unspaced_wrap_invariants(body: str, max_chars: int, language: str) -> None:
    text = "敵" + body
    lines = wrap_text(text, max_chars, 99, language)
    assert same_marks("".join(lines)) == same_marks(text)
    for line in lines:
        assert line[0] not in config.SUBTITLE_NO_LINE_START
        assert display_width(line) <= max_chars or not breakable(line)
