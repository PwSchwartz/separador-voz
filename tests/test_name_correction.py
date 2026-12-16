"""Testes da correção dos nomes pelo glossário: o que deve e o que não deve ser trocado."""

import logging
from dataclasses import replace

import pytest

from separador import config
from separador.glossaries.correction import correct_names, edit_distance
from separador.glossaries.translation import translator_terms
from separador.models import (
    Glossary,
    GlossaryEntry,
    GlossaryTerm,
    NameCorrection,
    Segment,
    SubtitleRules,
    Transcript,
    Word,
)
from separador.steps.correct_names import run_correct_names
from separador.subtitles.builder import build_cues

WITCHER = Glossary(
    "The Witcher 3",
    (
        GlossaryEntry("Geralt"),
        GlossaryEntry("Yennefer"),
        GlossaryEntry("Ciri", variants=("Siri", "Cirie")),
        GlossaryEntry("Kaer Morhen", variants=("care more hen",)),
        GlossaryEntry("save point", variants=("safe point",)),
    ),
)


def segment(text: str, start: float = 0.0, separator: str | None = None) -> Segment:
    """Segmento com uma palavra por segundo; `separator` "" separa letra por letra."""
    pieces = text.split() if separator is None else [char for char in text if char.strip()]
    words = tuple(Word(p, start + i, start + i + 1, 0.9) for i, p in enumerate(pieces))
    return Segment(text, start, start + len(words), words)


def transcript(*texts: str, language: str = "en") -> Transcript:
    separator = "" if language in config.LANGUAGES_WITHOUT_SPACES else None
    segments = tuple(segment(text, index * 100.0, separator) for index, text in enumerate(texts))
    return Transcript(language, segments)


def corrected(text: str, glossary: Glossary = WITCHER, language: str = "en") -> str:
    """O texto corrigido, conferindo que as palavras e o texto do segmento concordam."""
    result = correct_names(transcript(text, language=language), glossary).segments[0]
    joined = "".join(word.text for word in result.words)
    assert joined == "".join(result.text.split())
    return result.text


def names(*terms: str) -> Glossary:
    return Glossary("teste", tuple(GlossaryEntry(term) for term in terms))


# --- Semelhança ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Look at Gerald, the witcher.", "Look at Geralt, the witcher."),
        ("I saw Gerald's horse.", "I saw Geralt's horse."),
        ("Is that Yennifer?", "Is that Yennefer?"),
        ("Is that Jennefer?", "Is that Jennefer?"),  # J não soa como Y
        ("We ride to Kaer Morhan now.", "We ride to Kaer Morhen now."),
        ("I saw GERALD and Gerald too.", "I saw GERALT and Geralt too."),
        ("Gerald! I was looking for Gerald.", "Geralt! I was looking for Geralt."),
        ("I saw Géralt.", "I saw Geralt."),
    ],
)
def test_similar_names_are_corrected(text: str, expected: str) -> None:
    assert corrected(text) == expected


@pytest.mark.parametrize(
    ("text", "glossary"),
    [
        ("Barely made it. I barely saw him.", names("Barley")),
        ("Really? Really, you think so?", names("Reilly")),  # maiúscula só do começo da frase
        ("I was there. Really.", names("Reilly")),
        ("BARELY ALIVE", names("Barley")),
        ("It was Barely Legal, but barely.", names("Barley")),  # a palavra comum foi usada
        ("They are Geralts.", WITCHER),
        ("This is Harald.", WITCHER),  # outra letra inicial
        ("Call Mario now.", names("Maria")),
        ("I know Them.", names("Thom")),  # curta demais
        ("I know Gerhart.", names("Gerald")),
        ("I met Karen.", names("Saren", "Garen")),
        ("I met Marlon.", names("Marlin", "Marlen")),  # empate: não dá para saber
        ("a gerald and a save pint", WITCHER),
        ("I have Geralt and geralt here.", WITCHER),
    ],
)
def test_other_words_are_kept(text: str, glossary: Glossary) -> None:
    assert corrected(text, glossary) == text


def test_context_comes_from_the_whole_transcript() -> None:
    result = correct_names(transcript("Gerald is here.", "I know, Gerald is here."), WITCHER)
    assert [part.text for part in result.segments] == [
        "Geralt is here.",
        "I know, Geralt is here.",
    ]
    assert [item.time for item in result.corrections] == [0.0, 102.0]


def test_german_nouns_are_never_corrected_by_similarity() -> None:
    assert corrected("Das ist Gewalt.", language="de") == "Das ist Gewalt."
    assert corrected("Das ist Siri.", language="de") == "Das ist Ciri."  # cadastrada


def test_russian_names() -> None:
    glossary = names("Геральт")
    assert corrected("Это Геральд.", glossary, "ru") == "Это Геральт."
    assert corrected("Я вижу Геральта.", glossary, "ru") == "Я вижу Геральта."


@pytest.mark.parametrize(
    ("left", "right", "edits"),
    [("gerald", "geralt", 1), ("barely", "barley", 1), ("a", "a", 0), ("kitten", "sitting", 3)],
)
def test_edit_distance(left: str, right: str, edits: int) -> None:
    assert edit_distance(left, right) == edit_distance(right, left) == edits


# --- Variações cadastradas -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Siri, wait!", "Ciri, wait!"),
        ("Hey SIRI!", "Hey CIRI!"),
        ("siri", "siri"),  # cadastrada com maiúscula: só troca o nome
        ("Sirius is a star.", "Sirius is a star."),
        ("Back to Care more hen, quickly", "Back to Kaer Morhen, quickly"),
        ("Safe point ahead, a safe point.", "Save point ahead, a save point."),
    ],
)
def test_registered_variants(text: str, expected: str) -> None:
    assert corrected(text) == expected


def test_longest_variant_wins_and_correct_terms_are_protected() -> None:
    glossary = Glossary(
        "x",
        (
            GlossaryEntry("Thom", variants=("Tom",)),
            GlossaryEntry("Tom Bombadil", variants=("Tom Bomb",)),
        ),
    )
    text = "Tom saw Tom Bombadil and Tom Bomb"
    assert corrected(text, glossary) == "Thom saw Tom Bombadil and Tom Bombadil"


def test_unspaced_languages_use_only_the_registered_variants() -> None:
    glossary = Glossary("x", (GlossaryEntry("ゲラルト", variants=("ゲラルド",)),))
    assert corrected("私はゲラルドです。", glossary, "ja") == "私はゲラルトです。"
    result = correct_names(transcript("私はゲラルドです。", language="ja"), glossary)
    assert result.corrections[0].original == "ゲラルド"
    assert result.corrections[0].time == 2.0


# --- Tempos ------------------------------------------------------------------------------


def test_times_are_kept_when_the_number_of_words_is_the_same() -> None:
    original = transcript("Look at Gerald now").segments[0]
    result = correct_names(transcript("Look at Gerald now"), WITCHER).segments[0]
    assert [(w.start, w.end) for w in result.words] == [(w.start, w.end) for w in original.words]


def test_times_are_shared_when_the_number_of_words_changes() -> None:
    result = correct_names(transcript("Go to care more hen now"), WITCHER).segments[0]
    assert [word.text for word in result.words] == ["Go", "to", "Kaer", "Morhen", "now"]
    kaer, morhen = result.words[2:4]
    assert (kaer.start, morhen.end) == (2.0, 5.0)
    assert kaer.end == morhen.start == pytest.approx(2.0 + 3 * 4 / 10)


def test_words_that_do_not_match_the_segment_text() -> None:
    words = (Word("Hi", 0.0, 1.0, 0.9), Word("Siri!", 1.0, 2.0, 0.9))
    source = Transcript("en", (Segment("outro texto", 0.0, 2.0, words),))
    result = correct_names(source, WITCHER).segments[0]
    assert [word.text for word in result.words] == ["Hi", "Ciri!"]


def test_segment_without_words() -> None:
    source = Transcript("en", (Segment("Hi Siri!", 5.0, 6.0, ()),))
    result = correct_names(source, WITCHER)
    assert result.segments[0].text == "Hi Ciri!"


def test_unchanged_transcript_and_empty_glossary() -> None:
    source = transcript("Hello there.", "Nothing to see.")
    assert correct_names(source, WITCHER) == source
    assert correct_names(source, Glossary("vazio")).corrections == ()


def test_corrected_transcript_becomes_subtitles() -> None:
    result = correct_names(transcript("Go to care more hen now"), WITCHER)
    cues = build_cues(result, SubtitleRules())
    assert " ".join(line for cue in cues for line in cue.lines) == "Go to Kaer Morhen now"


def test_corrections_of_the_engine_are_counted_too(caplog: pytest.LogCaptureFixture) -> None:
    earlier = NameCorrection("Tom", "Thom", 1.0)
    source = replace(transcript("I see Gerald"), corrections=(earlier,))
    with caplog.at_level(logging.INFO):
        result = run_correct_names(source, WITCHER)
    assert [item.corrected for item in result.corrections] == ["Thom", "Geralt"]
    assert "“Tom”" not in caplog.text  # o motor já registrou
    assert "2 nome(s) corrigido(s)" in caplog.text


# --- Log e tradução -----------------------------------------------------------------------


def test_every_correction_goes_to_the_log(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        result = run_correct_names(transcript("I see Gerald and Siri"), WITCHER)
    assert len(result.corrections) == 2
    assert "“Gerald” → “Geralt” em 00:00:02,000 (semelhança de 83%)" in caplog.text
    assert "“Siri” → “Ciri” em 00:00:04,000 (variação cadastrada)" in caplog.text
    assert "2 nome(s) corrigido(s)" in caplog.text


def test_translator_terms() -> None:
    glossary = Glossary(
        "x",
        (GlossaryEntry("Barley", variants=("Barely",)), GlossaryEntry("boss", (), "chefão")),
    )
    assert translator_terms(None) == ()
    assert translator_terms(glossary) == (
        GlossaryTerm("Barley", "Barley"),
        GlossaryTerm("boss", "chefão"),
    )
    assert GlossaryTerm("Barely", "Barley") in translator_terms(glossary, variants=True)
