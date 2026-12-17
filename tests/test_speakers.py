"""Regras da legenda com falas separadas por pessoa."""

import pytest

from separador import config
from separador.models import Cue, Segment, SubtitleRules, Transcript, Word
from separador.subtitles.builder import build_cues
from separador.subtitles.speakers import (
    dialogue_dash,
    steady_speakers,
    with_speakers,
    without_dash,
)

RULES = SubtitleRules()
Line = tuple[int, str]  # quem fala e o que diz


def words_of(*lines: Line, seconds: float = 0.3, gap: float = 0.1) -> tuple[Word, ...]:
    """Palavras seguidas de `seconds`, com `gap` de silêncio quando muda a fala."""
    words: list[Word] = []
    time = 0.0
    for speaker, text in lines:
        for token in text.split():
            words.append(Word(token, round(time, 3), round(time + seconds, 3), 0.9, speaker))
            time += seconds
        time += gap
    return tuple(words)


def transcript_of(*words: Word, language: str = "en") -> Transcript:
    space = "" if language in config.LANGUAGES_WITHOUT_SPACES else " "
    text = space.join(word.text for word in words)
    return Transcript(language, (Segment(text, words[0].start, words[-1].end, words),))


def blocks(*words: Word, language: str = "en", rules: SubtitleRules = RULES) -> list[Cue]:
    return build_cues(transcript_of(*words, language=language), rules)


def said(cues: list[Cue]) -> list[tuple[tuple[str, ...], tuple[int, ...]]]:
    return [(cue.lines, cue.speakers) for cue in cues]


# --- Quem diz cada palavra ------------------------------------------------------------------


def test_each_word_gets_its_speaker() -> None:
    first = Segment("Oi. Olá,", 0.0, 1.0, (Word("Oi.", 0.0, 0.4, 0.9), Word("Olá,", 0.5, 1.0, 0.8)))
    empty = Segment("", 1.0, 1.1, ())
    last = Segment("tudo bem?", 1.1, 2.0, (Word("tudo", 1.1, 1.5, 0.9), Word("bem?", 1.5, 2.0, 1)))
    result = with_speakers(Transcript("pt", (first, empty, last)), (1, 2, 2, 2))
    assert [word.speaker for word in result.words] == [1, 2, 2, 2]
    assert [segment.text for segment in result.segments] == ["Oi. Olá,", "", "tudo bem?"]
    assert result.words[1].probability == 0.8


@pytest.mark.parametrize(
    ("text", "speakers", "expected"),
    [
        # Uma ou duas palavras trocadas no meio da frase são engano do modelo.
        ("Oh, whatever you say.", [1, 2, 2, 2], [2, 2, 2, 2]),
        ("I was young and a dick.", [1, 1, 1, 2, 1, 1], [1] * 6),
        # Trechos maiores são mesmo de outra pessoa.
        ("you go home now and I stay here.", [1] * 4 + [2] * 4, [1] * 4 + [2] * 4),
        # Frases diferentes podem ser curtas.
        ("Ready? No. Come on!", [1, 2, 1, 1], [1, 2, 1, 1]),
        # Sem pontuação final, não dá para saber se é a mesma frase.
        ("go left enemy behind you", [1, 1, 2, 2, 2], [1, 1, 2, 2, 2]),
    ],
)
def test_flickers_inside_a_sentence_are_undone(
    text: str, speakers: list[int], expected: list[int]
) -> None:
    assert steady_speakers(words_of((1, text)), speakers) == expected


def test_long_pause_separates_the_flicker_check() -> None:
    words = (
        Word("Wait", 0.0, 0.4, 0.9),
        Word("what", 0.4 + config.SUBTITLE_SPEAKER_FLICKER_PAUSE_SECONDS, 1.4, 0.9),
        Word("was", 1.4, 1.6, 0.9),
        Word("that?", 1.6, 2.0, 0.9),
    )
    assert steady_speakers(words, [1, 2, 2, 2]) == [1, 2, 2, 2]


# --- Blocos ---------------------------------------------------------------------------------


def test_new_speaker_starts_a_new_block() -> None:
    cues = blocks(*words_of((1, "I told you to stay in the car."), (2, "And I told you to run.")))
    assert said(cues) == [
        (("I told you to stay in the car.",), (1,)),
        (("And I told you to run.",), (2,)),
    ]


def test_without_speakers_the_block_is_shared_as_before() -> None:
    words = [
        Word(word.text, word.start, word.end, word.probability)
        for word in words_of((1, "Ready?"), (2, "No."))
    ]
    assert said(blocks(*words)) == [(("Ready? No.",), ())]


def test_short_exchange_shares_a_block_with_dashes() -> None:
    [cue] = blocks(*words_of((7, "Ready?"), (3, "Not yet.")))
    assert cue.lines == ("-Ready?", "-Not yet.")
    assert cue.speakers == (7, 3)
    assert cue.start == 0.0
    assert cue.end >= RULES.min_duration


def test_third_speaker_never_enters_the_same_block() -> None:
    cues = blocks(*words_of((1, "Ready?"), (2, "No."), (3, "Yes."), (1, "Go!")))
    assert said(cues) == [(("-Ready?", "-No."), (1, 2)), (("-Yes.", "-Go!"), (3, 1))]


@pytest.mark.parametrize(
    "lines",
    [
        # A frase da primeira pessoa continua depois.
        ((1, "I was"), (2, "Stop!")),
        # A da segunda não terminou.
        ((1, "Ready?"), (2, "I was")),
        # Não cabe numa linha só.
        ((1, "Ready?"), (2, "I really do not think that any of us is ready for this.")),
    ],
)
def test_no_dialogue_block_when_it_would_confuse(lines: tuple[Line, ...]) -> None:
    cues = blocks(*words_of(*lines, seconds=0.2))
    assert all(len(cue.speakers) == 1 for cue in cues)
    assert not any(line.startswith("-") for cue in cues for line in cue.lines)


def test_no_dialogue_block_after_a_pause_or_with_a_single_line() -> None:
    far_apart = words_of((1, "Ready?"), (2, "No."), gap=RULES.pause_split)
    assert len(blocks(*far_apart)) == 2
    together = words_of((1, "Ready?"), (2, "No."))
    assert len(blocks(*together, rules=SubtitleRules(max_lines=1))) == 2


def test_the_end_of_a_long_sentence_does_not_open_a_dialogue() -> None:
    """Só o fim da frase, numa linha, pareceria outra fala."""
    long = "We have to cross the whole forest before the sun goes down and nobody sees us, right?"
    cues = blocks(*words_of((1, long), (2, "No."), seconds=0.12))
    assert [cue.speakers for cue in cues][-2:] == [(1,), (2,)]


@pytest.mark.parametrize(
    ("language", "lines", "expected"),
    [
        ("pt", ("Pronto?", "Não."), ("- Pronto?", "- Não.")),
        ("es", ("¿Listo?", "No."), ("- ¿Listo?", "- No.")),
        ("en", ("Ready?", "No."), ("-Ready?", "-No.")),
        ("ko", ("준비됐어?", "아니."), ("- 준비됐어?", "- 아니.")),
    ],
)
def test_dash_in_spoken_languages(
    language: str, lines: tuple[str, str], expected: tuple[str, str]
) -> None:
    [cue] = blocks(*words_of((1, lines[0]), (2, lines[1])), language=language)
    assert cue.lines == expected


def test_chinese_dialogue_and_japanese_separate_blocks() -> None:
    chinese = blocks(*words_of((1, "准备好了吗？"), (2, "还没。")), language="zh")
    assert said(chinese) == [(("-准备好了吗？", "-还没。"), (1, 2))]
    japanese = blocks(*words_of((1, "準備はいい？"), (2, "まだ。")), language="ja")
    assert said(japanese) == [(("準備はいい？",), (1,)), (("まだ。",), (2,))]


def test_japanese_phrases_never_join_two_people() -> None:
    words = (
        Word("後ろに", 0.0, 0.4, 0.9, 1),
        Word("敵が", 0.4, 0.8, 0.9, 1),
        Word("いる", 0.8, 1.1, 0.9, 2),
        Word("ぞ", 1.1, 1.3, 0.9, 2),
    )
    cues = blocks(*words, language="ja")
    assert said(cues) == [(("後ろに敵が",), (1,)), (("いるぞ",), (2,))]


# --- Travessão ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "dash"),
    [("pt", "- "), ("es", "- "), ("fr", "- "), ("en", "-"), ("de", "-"), ("zh", "-"),
     ("ja", None), (None, "- ")],
)  # fmt: skip
def test_dash_of_each_language(language: str | None, dash: str | None) -> None:
    assert dialogue_dash(language) == dash


@pytest.mark.parametrize("line", ["- Oi.", "-Oi.", "– Oi.", "— Oi.", "Oi."])
def test_without_dash(line: str) -> None:
    assert without_dash(line) == "Oi."
