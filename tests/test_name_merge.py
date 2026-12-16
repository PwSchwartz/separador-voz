"""Testes da junção das transcrições com e sem a lista de nomes."""

import pytest

from separador.engines.transcribers.name_merge import merge_names
from separador.models import NameCorrection, Segment, Transcript, Word


def transcript(*texts: str, language: str = "en", start: float = 0.0) -> Transcript:
    """Um segmento por texto, com meio segundo por palavra ("|" separa pedaços sem espaço)."""
    segments = []
    for text in texts:
        pieces = text.split("|") if "|" in text else text.split()
        words = tuple(
            Word(piece, start + index / 2, start + (index + 1) / 2, 0.9)
            for index, piece in enumerate(pieces)
        )
        end = words[-1].end
        segments.append(Segment(text.replace("|", ""), start, end, words))
        start = end
    return Transcript(language, tuple(segments))


def merged(base: str, hinted: str, *names: str) -> str:
    result = merge_names(transcript(base), transcript(hinted), names or ("Thom", "Celia"))
    [segment] = result.segments
    assert " ".join(word.text for word in segment.words) == segment.text
    return segment.text


@pytest.mark.parametrize(
    ("base", "hinted", "expected"),
    [
        ("You're a jerk, Tom. Look!", "You're a jerk, Thom. Look!", "You're a jerk, Thom. Look!"),
        ("Leave it to Silio! Why?", "Leave it to Celia! Why?", "Leave it to Celia! Why?"),
        # As outras diferenças não entram
        ("It takes 10 minutes, Tom.", "It takes ten minutes, Thom.", "It takes 10 minutes, Thom."),
        ("Giant robotic claws.", "Giant robotic class.", "Giant robotic claws."),
        # O mesmo nome, com outra pontuação, fica como está
        ("Listen, Celia, wait.", "Listen Celia. Wait!", "Listen, Celia, wait."),
        # Nome que não substitui nada: pode ser o modelo repetindo a lista
        ("Thank you", "Thank you, Thom.", "Thank you"),
        # Trechos com contagens diferentes de palavras
        ("Spirit of god leave it", "Speed up, Thom! leave it", "Speed up, Thom! leave it"),
    ],
)
def test_only_the_names_change(base: str, hinted: str, expected: str) -> None:
    assert merged(base, hinted) == expected


def test_names_with_more_than_one_word() -> None:
    text = merged("Go to care more hen now", "Go to Kaer Morhen now", "Kaer Morhen")
    assert text == "Go to Kaer Morhen now"
    words = merge_names(
        transcript("Go to care more hen now"), transcript("Go to Kaer Morhen now"), ["Kaer Morhen"]
    ).words
    assert (words[2].start, words[3].end) == (1.0, 2.5)
    assert words[2].end == words[3].start


def test_sentences_skipped_by_the_second_pass_are_kept() -> None:
    base = transcript("Hello Tom, wait.", "This was lost.", "So was this one.", "Bye Silio.")
    hinted = transcript("Hello Thom, wait.", "Bye Celia.")
    texts = [s.text for s in merge_names(base, hinted, ["Thom", "Celia"]).segments]
    # O segundo nome veio com o tempo errado (a fala foi pulada): não é aproveitado.
    assert texts == ["Hello Thom, wait.", "This was lost.", "So was this one.", "Bye Silio."]


def test_a_long_stretch_is_never_replaced() -> None:
    base = transcript("one two three four five six seven eight nine ten")
    hinted = transcript("a b c d Thom f g h i j")
    assert merge_names(base, hinted, ["Thom"]) == base


def test_a_stretch_in_two_segments_is_not_replaced() -> None:
    base = transcript("Leave it to", "Si lio now")
    assert merge_names(base, transcript("Leave it Celia now"), ["Celia"]) == base


def test_unspaced_languages() -> None:
    base = transcript("私|は|ゲラ|ルド|です", language="ja")
    hinted = transcript("私|は|ゲ|ラルト|です", language="ja")
    result = merge_names(base, hinted, ["ゲラルト"])
    assert result.segments[0].text == "私はゲラルトです"
    assert "".join(word.text for word in result.words) == "私はゲラルトです"


def test_empty_transcripts() -> None:
    empty = Transcript("en", ())
    assert merge_names(empty, transcript("Hi Thom"), ["Thom"]) == empty
    base = transcript("Hi Tom")
    assert merge_names(base, empty, ["Thom"]) == base


def test_corrections_are_listed_in_order() -> None:
    result = merge_names(
        transcript("Hey Tom, call Silio now"), transcript("Hey Thom, call Celia now"),
        ["Thom", "Celia"],
    )  # fmt: skip
    assert result.corrections == (
        NameCorrection("Tom,", "Thom,", 0.5),
        NameCorrection("Silio", "Celia", 1.5),
    )
