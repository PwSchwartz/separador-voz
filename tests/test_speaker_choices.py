"""Juntar, excluir e dar nome às pessoas da legenda, com transcrições montadas."""

from dataclasses import replace

import pytest

from separador.errors import InvalidDataError
from separador.models import Cue, Segment, SpeakerChoices, SubtitleRules, Transcript
from separador.subtitles.builder import build_cues, rules_for_language
from separador.subtitles.speaker_choices import (
    apply_choices,
    speaker_label,
    speaker_summaries,
    with_speaker_names,
)
from tests.speaker_samples import PAUSE_SECONDS, WORD_SECONDS, quick_exchange, spoken

FILM = spoken(
    (1, "Look, Celia, we have to follow our passions."),
    (2, "You're a jerk, Tom."),
    (3, "Captain, the robots are coming."),
    (1, "Then we fight."),
)


def texts(choices: SpeakerChoices, transcript: Transcript = FILM) -> list[str]:
    cues = build_cues(apply_choices(transcript, choices), SubtitleRules())
    if choices.show_names:
        cues = with_speaker_names(cues, choices, rules_for_language(SubtitleRules(), "en"))
    return [cue.text for cue in cues]


# --- As escolhas -----------------------------------------------------------------------------


def test_choices_point_to_the_person_that_stays() -> None:
    choices = SpeakerChoices(merged={3: 1}, excluded=frozenset({3}), names={3: "  Thom  Smith "})
    assert choices.group_of(3) == 1
    assert choices.excluded == frozenset({1})
    assert choices.names == {1: "Thom Smith"}
    assert choices.name_of(3) == "Thom Smith"
    assert not choices.is_included(3)
    assert choices.is_included(2)


@pytest.mark.parametrize(
    "merged", [{1: 1}, {1: 3}, {3: 2, 2: 1}, {0: 1}], ids=["si", "maior", "cadeia", "zero"]
)
def test_invalid_merges_are_refused(merged: dict[int, int]) -> None:
    with pytest.raises(InvalidDataError):
        SpeakerChoices(merged=merged)


def test_empty_names_are_dropped() -> None:
    assert SpeakerChoices(names={2: "   "}).names == {}


# --- Transcrição e legenda -----------------------------------------------------------------


def test_nothing_chosen_changes_nothing() -> None:
    assert apply_choices(FILM, SpeakerChoices()) == FILM


def test_excluded_person_disappears() -> None:
    assert texts(SpeakerChoices(excluded=frozenset({2}))) == [
        "Look, Celia, we have\nto follow our passions.",
        "Captain, the robots are coming.",
        "Then we fight.",
    ]


def test_merged_person_takes_the_number_of_the_one_that_stays() -> None:
    result = apply_choices(FILM, SpeakerChoices(merged={3: 1}))
    assert [word.speaker for word in result.words].count(1) == 16
    assert {word.speaker for word in result.words} == {1, 2}


def test_excluded_person_leaves_the_dialogue_block() -> None:
    exchange = quick_exchange((1, "Run!"), (2, "Why?"))
    assert [cue.text for cue in build_cues(exchange, SubtitleRules())] == ["-Run!\n-Why?"]
    assert texts(SpeakerChoices(excluded=frozenset({2})), exchange) == ["Run!"]


def test_segment_with_both_people_keeps_only_the_words_left() -> None:
    original = spoken((1, "Wait here please")).segments[0]
    words = tuple(
        replace(word, speaker=1 if index < 2 else 2) for index, word in enumerate(original.words)
    )
    segment = Segment(original.text, original.start, original.end, words)
    choices = SpeakerChoices(excluded=frozenset({2}))
    result = apply_choices(Transcript("en", (segment,)), choices)
    assert [segment.text for segment in result.segments] == ["Wait here"]
    assert result.segments[0].end == words[1].end


def test_summaries_add_up_the_merged_people() -> None:
    summaries = speaker_summaries(FILM, SpeakerChoices(merged={3: 1}))
    assert [(item.number, item.utterances, item.members) for item in summaries] == [
        (1, 3, (1, 3)),
        (2, 1, (2,)),
    ]
    words = len(["Look,", "Celia,", "we", "have", "to", "follow", "our", "passions."])
    first = (words - 1) * WORD_SECONDS + WORD_SECONDS
    assert summaries[1].seconds == pytest.approx(4 * WORD_SECONDS)
    assert summaries[0].seconds == pytest.approx(first + 5 * WORD_SECONDS + 3 * WORD_SECONDS)
    assert SubtitleRules().pause_split < PAUSE_SECONDS  # cada fala é um bloco


# --- Nome de quem fala ---------------------------------------------------------------------


def test_names_only_when_the_person_changes() -> None:
    choices = SpeakerChoices(names={1: "Thom", 2: "Celia"}, show_names=True)
    transcript = spoken((1, "Hi."), (1, "Again."), (2, "Hello."), (1, "Bye."))
    assert texts(choices, transcript) == ["[Thom] Hi.", "Again.", "[Celia] Hello.", "[Thom] Bye."]


def test_unnamed_people_get_a_generic_name_in_the_language() -> None:
    choices = SpeakerChoices(names={1: "Thom"}, merged={4: 2})
    assert speaker_label(4, choices, "en") == "[person 2] "
    assert speaker_label(2, choices, "pt") == "[pessoa 2] "
    assert speaker_label(2, choices, "de") == "[Person 2] "
    assert speaker_label(1, choices, "ja") == "（Thom）"
    assert speaker_label(2, choices, "ja") == "（人物2）"
    assert speaker_label(2, choices, None) == "[pessoa 2] "


def test_each_line_of_a_dialogue_gets_its_name() -> None:
    exchange = quick_exchange((1, "Run!"), (2, "Why?"))
    choices = SpeakerChoices(names={1: "Thom"}, show_names=True)
    assert texts(choices, exchange) == ["-[Thom] Run!\n-[person 2] Why?"]


def test_portuguese_dialogue_keeps_its_dash() -> None:
    cue = Cue(1, 1.0, 3.0, ("- Corre!", "- Por quê?"), (1, 2))
    rules = rules_for_language(SubtitleRules(), "pt")
    named = with_speaker_names([cue], SpeakerChoices(names={1: "Tom", 2: "Elis"}), rules)
    assert named[0].lines == ("- [Tom] Corre!", "- [Elis] Por quê?")


def test_block_that_no_longer_fits_is_split_in_its_own_time() -> None:
    text = "We have to follow our passions, Celia, and that means leaving now."
    cue = Cue(
        1,
        10.0,
        14.0,
        ("We have to follow our passions,", "Celia, and that means leaving now."),
        (1,),
    )
    rules = rules_for_language(SubtitleRules(), "en")
    named = with_speaker_names([cue], SpeakerChoices(names={1: "Captain Thom Smith"}), rules)
    assert len(named) == 2
    assert (named[0].start, named[-1].end) == (10.0, 14.0)
    assert [cue.index for cue in named] == [1, 2]
    joined = " ".join(" ".join(cue.lines) for cue in named)
    assert joined == "[Captain Thom Smith] " + text
    assert all(cue.speakers == (1,) for cue in named)


def test_blocks_without_people_are_kept() -> None:
    cue = Cue(1, 0.0, 1.0, ("Hello.",))
    assert with_speaker_names([cue], SpeakerChoices(show_names=True), SubtitleRules()) == [cue]
