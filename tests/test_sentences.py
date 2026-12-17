"""Junção dos blocos de legenda em frases."""

from dataclasses import replace

import pytest

from separador import config
from separador.models import Cue
from separador.subtitles.sentences import is_dialogue, plain_lines, split_sentences


def cue(index: int, text: str, start: float | None = None, duration: float = 1.0) -> Cue:
    """Bloco de 1 s logo depois do anterior, com "/" separando as linhas."""
    start = float(index) if start is None else start
    return Cue(index, start, start + duration, tuple(text.split(" / ")))


def cues(*texts: str) -> list[Cue]:
    return [cue(index, text) for index, text in enumerate(texts, start=1)]


def texts_of(blocks: list[Cue], language: str | None = "en") -> list[str]:
    return [sentence.text for sentence in split_sentences(blocks, language)]


def test_sentence_across_blocks_and_lines() -> None:
    blocks = cues("I was young / and careless,", "but there is no reason", "to do it.")
    [sentence] = split_sentences(blocks, "en")
    assert sentence.text == "I was young and careless, but there is no reason to do it."
    assert [(part.cue, part.text) for part in sentence.parts] == [
        (0, "I was young and careless,"),
        (1, "but there is no reason"),
        (2, "to do it."),
    ]


def test_several_sentences_in_one_block() -> None:
    blocks = cues("You're a jerk, Tom. Look, Celia,", "we have to go. Now!")
    assert texts_of(blocks) == ["You're a jerk, Tom.", "Look, Celia, we have to go.", "Now!"]
    assert [part.cue for part in split_sentences(blocks, "en")[1].parts] == [0, 1]


@pytest.mark.parametrize(
    "text",
    [
        "Version 3.5 is out today.",
        "Mr. Smith is here.",
        "I was... thinking about it.",
        "Wait… what is that?",
    ],
)
def test_periods_that_do_not_end_the_sentence(text: str) -> None:
    assert texts_of(cues(text)) == [text]


def test_abbreviation_at_the_end_of_a_block() -> None:
    assert texts_of(cues("Call Dr.", "Jones now.")) == ["Call Dr. Jones now."]


def test_ellipsis_continues_in_the_next_block() -> None:
    assert texts_of(cues("I was...", "thinking.")) == ["I was... thinking."]
    assert texts_of(cues("I was...", "Never mind.")) == ["I was...", "Never mind."]


def test_closing_quotes_stay_with_the_sentence() -> None:
    assert texts_of(cues('He said "run!" Then he left.')) == ['He said "run!"', "Then he left."]


def test_long_silence_separates_sentences_without_punctuation() -> None:
    gap = config.TRANSLATION_SENTENCE_GAP_SECONDS
    near = [cue(1, "the door"), cue(2, "is open", start=2.0 + gap)]
    far = [cue(1, "the door"), cue(2, "is open", start=2.1 + gap)]
    assert texts_of(near) == ["the door is open"]
    assert texts_of(far) == ["the door", "is open"]


def test_text_without_punctuation_is_cut_between_blocks() -> None:
    sentences = split_sentences(cues(*["palavra " * 12] * 20), "pt")
    assert len(sentences) > 1
    assert all(len(s.text) <= config.TRANSLATION_MAX_SENTENCE_CHARS for s in sentences)
    assert [part.cue for s in sentences for part in s.parts] == list(range(20))


def test_each_line_of_a_dialogue_is_a_sentence() -> None:
    blocks = cues("- Are you ready / - Not yet", "We should go.")
    assert is_dialogue(plain_lines(blocks[0]))
    assert texts_of(blocks) == ["Are you ready", "Not yet", "We should go."]


def test_change_of_speaker_separates_sentences() -> None:
    """Cada pessoa é traduzida separadamente, mesmo sem pontuação entre as falas."""
    first, second, third = cues("I was going to", "to the car", "you never listen")
    blocks = [replace(first, speakers=(1,)), replace(second, speakers=(1,)), third]
    blocks[2] = replace(third, speakers=(2,))
    assert texts_of(blocks) == ["I was going to to the car", "you never listen"]


def test_lines_of_a_speaker_dialogue_lose_the_dash() -> None:
    block = replace(cue(1, "-Ready? / -Not yet"), speakers=(1, 2))
    assert texts_of([block]) == ["Ready?", "Not yet"]


@pytest.mark.parametrize(
    ("language", "blocks", "expected"),
    [
        ("ja", ("後ろに敵が", "いるぞ。気をつけろ。"), ["後ろに敵がいるぞ。", "気をつけろ。"]),
        ("zh", ("亚马逊河也是", "最宽的河流。真的？"), ["亚马逊河也是最宽的河流。", "真的？"]),
        ("ko", ("큰 숲이", "없었다. 정말?"), ["큰 숲이 없었다.", "정말?"]),
    ],
)
def test_asian_languages(language: str, blocks: tuple[str, ...], expected: list[str]) -> None:
    assert texts_of(cues(*blocks), language) == expected


def test_style_tags_are_removed() -> None:
    blocks = cues(r"{\an8}<i>Hello,</i> / <font color='red'>you</font>.", "1 < 2 is true.")
    assert texts_of(blocks) == ["Hello, you.", "1 < 2 is true."]


@pytest.mark.parametrize(("text", "expected"), [("♪♪", False), ("...", False), ("Oi", True)])
def test_text_without_words(text: str, expected: bool) -> None:
    [sentence] = split_sentences(cues(text), "pt")
    assert sentence.has_words is expected
