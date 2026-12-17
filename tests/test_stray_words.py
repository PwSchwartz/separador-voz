"""Palavras que o Whisper põe longe da frase delas, com transcrições montadas."""

import logging

import pytest

from separador import config
from separador.engines.transcribers.stray_words import ListenPhrase, rejoin_stray_words
from separador.models import Segment, SubtitleRules, Transcript, Word
from separador.subtitles.builder import build_cues

WordSpec = tuple[str, float, float]
VOICE, SILENCE = 1.0, 0.0


def segment(*words: WordSpec) -> Segment:
    built = tuple(Word(text, start, end, 0.9) for text, start, end in words)
    return Segment(" ".join(w.text for w in built), built[0].start, built[-1].end, built)


def listen_to(*texts: str) -> ListenPhrase:
    """Escuta falsa: a frase é sempre ouvida com estas palavras."""
    return lambda start, end: [Word(text, 0.0, 0.1, 0.9) for text in texts]


def rejoin(*segments: Segment, voice: float = SILENCE, heard: str = "") -> Transcript:
    """Por padrão, todas as palavras dos segmentos são ouvidas junto da frase."""
    listen = listen_to(*(heard or " ".join(item.text for item in segments)).split())
    return rejoin_stray_words(Transcript("en", segments), lambda start, end: voice, listen)


def starts(transcript: Transcript) -> list[float]:
    return [round(word.start, 2) for word in transcript.words]


# Os tempos reais do vídeo de gameplay em que o problema apareceu.
MY_CHILD = segment(
    ("My", 45.46, 46.12), ("child,", 171.27, 171.77), ("you", 171.89, 171.97),
    ("are", 171.97, 172.1), ("pale.", 172.1, 172.6),
)  # fmt: skip


def test_stray_word_goes_back_to_its_sentence(caplog: pytest.LogCaptureFixture) -> None:
    before = segment(("going", 38.0, 38.3), ("on.", 38.3, 38.76))
    with caplog.at_level(logging.INFO):
        result = rejoin(before, MY_CHILD, heard="My child, you are pale.")
    assert starts(result) == [38.0, 38.3, 170.87, 171.27, 171.89, 171.97, 172.1]
    fixed = result.segments[1]
    assert fixed.words[0].end == 171.27
    assert (fixed.start, fixed.end) == (fixed.words[0].start, 172.6)
    assert fixed.text == MY_CHILD.text
    assert "“My” de 45.5 s para 170.9 s" in caplog.text
    cues = build_cues(result, SubtitleRules())
    assert [cue.text for cue in cues] == ["going on.", "My child, you are pale."]


def test_word_really_spoken_alone_is_not_touched() -> None:
    assert rejoin(MY_CHILD, voice=VOICE).segments == (MY_CHILD,)


def test_word_not_heard_with_the_phrase_is_not_touched() -> None:
    """O Whisper às vezes marca uma palavra dita sozinha um pouco depois da voz dela."""
    spoken = segment(("Well,", 1.0, 1.4), ("you", 9.0, 9.2), ("don't", 9.2, 9.5))
    assert rejoin(spoken, heard="you don't have to").segments == (spoken,)
    assert starts(rejoin(spoken, heard="Well, you don't")) == [8.6, 9.0, 9.2]


def test_only_the_beginning_of_the_phrase_is_heard_again() -> None:
    asked: list[tuple[float, float]] = []

    def listen(start: float, end: float) -> list[Word]:
        asked.append((start, end))
        return []

    rejoin_stray_words(Transcript("en", (MY_CHILD,)), lambda start, end: SILENCE, listen)
    assert asked == [(171.27 - config.WHISPER_STRAY_WORD_LISTEN_SECONDS, 172.6)]


@pytest.mark.parametrize("text", ["Ah!", "Wait.", "What?", "Well…", "So..."])
def test_word_that_ends_a_sentence_is_not_touched(text: str) -> None:
    """O detector nem sempre reconhece um grito como voz, mas a pontuação diz que acabou ali."""
    spoken = segment((text, 0.4, 1.08), ("It's", 10.8, 11.02), ("been", 11.02, 11.28))
    assert rejoin(spoken).segments == (spoken,)


def test_several_stray_words_return_together() -> None:
    spoken = segment(("my", 41.72, 42.64), ("child", 44.56, 46.26), ("you", 171.41, 171.83))
    assert starts(rejoin(spoken)) == [170.61, 171.01, 171.41]


def test_only_the_first_words_of_the_next_sentence_move() -> None:
    """Sem pontuação, o segmento junta o fim de uma frase e o começo da outra."""
    spoken = segment(
        ("chasing", 178.0, 178.53), ("me", 178.53, 178.93),
        ("oh", 178.93, 179.93), ("it's", 184.47, 185.13),
    )  # fmt: skip

    def voice_share(start: float, end: float) -> float:
        return VOICE if start < 178.9 else 0.2

    result = rejoin_stray_words(Transcript("en", (spoken,)), voice_share, listen_to("Oh,", "it's"))
    assert starts(result) == [178.0, 178.53, 184.07, 184.47]


def test_short_pauses_are_not_even_checked() -> None:
    pause = config.WHISPER_STRAY_WORD_PAUSE_SECONDS
    spoken = segment(("and", 1.0, 1.5), ("I", 1.5 + pause - 0.1, 4.0), ("just", 4.0, 4.3))

    def must_not_check(start: float, end: float) -> float:
        raise AssertionError("o áudio não deveria ser consultado")

    result = rejoin_stray_words(Transcript("en", (spoken,)), must_not_check, listen_to("and"))
    assert result.segments == (spoken,)


def test_words_of_other_segments_do_not_mix() -> None:
    alone, sentence = segment(("Hey", 1.0, 1.4)), segment(("Come", 60.0, 60.3), ("on", 60.3, 60.6))
    assert rejoin(alone, sentence).segments == (alone, sentence)


def test_segment_without_words_is_kept() -> None:
    empty = Segment("texto", 1.0, 2.0, ())
    assert rejoin(empty).segments == (empty,)
