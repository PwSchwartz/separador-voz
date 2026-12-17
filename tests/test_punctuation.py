"""Trechos sem pontuação nem maiúsculas, com transcrições montadas."""

import logging

import pytest

from separador import config
from separador.engines.transcribers.punctuation import restore_punctuation
from separador.models import Segment, Transcript, Word

Asked = list[tuple[float, float, str | None]]


def timed(text: str, start: float = 0.0, pauses: dict[str, float] | None = None) -> Segment:
    """Uma palavra a cada 0,3 s; `pauses` diz quanto silêncio há depois de cada palavra."""
    first, words = start, []
    for piece in text.split():
        words.append(Word(piece, start, start + 0.3, 0.9))
        start += 0.3 + (pauses or {}).get(piece, 0.0)
    return Segment(" ".join(text.split()), first, words[-1].end, tuple(words))


def restored(heard: str, *segments: Segment, language: str = "en") -> tuple[list[str], Asked]:
    """Textos corrigidos quando o trecho ouvido de novo é `heard`, e os pedidos feitos."""
    asked: Asked = []

    def listen(start: float, end: float, context: str | None) -> list[Word]:
        asked.append((start, end, context))
        return list(timed(heard).words) if heard else []

    before = Transcript(language, segments)
    after = restore_punctuation(before, listen)
    assert [(w.start, w.end) for w in after.words] == [(w.start, w.end) for w in before.words]
    assert [(s.start, s.end) for s in after.segments] == [(s.start, s.end) for s in segments]
    assert all(" ".join(w.text for w in s.words) == s.text for s in after.segments)
    return [segment.text for segment in after.segments], asked


# O trecho real do vídeo de gameplay em que o problema apareceu.
BEFORE = timed("My child, you are pale. What have you seen?", 171.0)
GENERATOR = timed("you can restore the power from there", 250.0)
I_SEE = timed("i see i'll do that wait take this with you i hope you won't need it", 254.0)
HEARD = (
    "You can restore the power from there. I see. I'll do that. "
    "Wait, take this with you. I hope you won't need it."
)


def test_gameplay_passage_gets_its_punctuation_back(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        texts, asked = restored(HEARD, BEFORE, GENERATOR, I_SEE)
    assert texts == [
        "My child, you are pale. What have you seen?",
        "You can restore the power from there.",
        "I see. I'll do that. Wait, take this with you. I hope you won't need it.",
    ]
    assert asked == [(GENERATOR.start, I_SEE.end, BEFORE.text)]
    assert "Pontuação refeita de 250.0 a 258.8 s, ouvindo de novo (23 palavras)." in caplog.text


def test_words_are_never_changed() -> None:
    """O que foi ouvido diferente na segunda vez não entra; só a pontuação em volta dele."""
    heard = HEARD.replace("restore the power", "restart the tower").replace("Wait, take", "Take")
    texts, _ = restored(heard, BEFORE, GENERATOR, I_SEE)
    assert texts[1] == "You can restore the power from there."
    assert texts[2] == "I see. I'll do that. Wait take this with you. I hope you won't need it."


@pytest.mark.parametrize(
    "text",
    [
        "I see. I'll do that. Wait, take this with you. I hope you won't need it, my old friend.",
        "well i see nothing here but dust and old bones my friend",  # curto
        "So the general findings from that were that people want it, " * 3,
    ],
    ids=["pontuado", "curto", "virgulas"],
)
def test_correct_or_short_passages_are_not_heard_again(text: str) -> None:
    segment = timed(text, 10.0)
    texts, asked = restored("anything.", segment)
    assert (texts, asked) == ([segment.text], [])


LONG_SENTENCE = (
    "Take the key from the old chest near the stairs and meet me at the northern gate "
    "before the guards come back from the village."
)


def test_long_correct_sentence_stays_as_it_is() -> None:
    texts, asked = restored(LONG_SENTENCE, BEFORE, timed(LONG_SENTENCE, 200.0))
    assert texts[1] == LONG_SENTENCE
    assert len(asked) == 1


def test_final_mark_of_the_second_listening_is_ignored() -> None:
    """O Whisper põe um ponto onde o áudio acaba, mesmo que a frase continue ali."""
    sentence = timed(LONG_SENTENCE.replace("village.", "village,"), 200.0)
    cut = LONG_SENTENCE.replace("gate before", "gate, before").replace(" from the village.", ".")
    texts, _ = restored(cut, BEFORE, sentence)
    assert texts[1] == LONG_SENTENCE.replace("gate", "gate,").replace("village.", "village,")


def test_capitals_follow_the_sentences_of_the_passage() -> None:
    plain = timed(
        "and we met geralt in the old market by the door to the river it was closed but we found "
        "a key",
        10.0,
    )
    heard = (
        "And we met Geralt in the old market. By the door to the river, okay. It was closed, "
        "But we found a key, but"
    )
    texts, _ = restored(heard, timed("So it was,", 5.0), plain)
    # "and" continua uma frase, "okay." não foi ouvido da primeira vez e "but" é palavra comum:
    # ficam minúsculas. O nome fica com a maiúscula.
    assert texts[1] == (
        "and we met Geralt in the old market. By the door to the river, it was closed, but we "
        "found a key,"
    )


def test_context_comes_from_the_text_after_when_there_is_none_before() -> None:
    _, asked = restored(HEARD, GENERATOR, I_SEE, timed("Right. Let's go! Now.", 300.0))
    assert asked[0][2] == "Let's go! Now."
    _, asked = restored(HEARD, GENERATOR, I_SEE)
    assert asked[0][2] is None


def test_context_is_limited() -> None:
    long = timed("This is a sentence. " * 50)
    _, asked = restored(HEARD, long, GENERATOR, I_SEE)
    assert asked[0][2] is not None
    assert len(asked[0][2].split()) == config.WHISPER_PUNCTUATION_CONTEXT_WORDS


@pytest.mark.parametrize(
    "heard", ["", "something else entirely. Not this.", GENERATOR.text + " " + I_SEE.text],
    ids=["nada", "outra-fala", "sem-pontuacao"],
)  # fmt: skip
def test_long_pauses_end_sentences_when_hearing_again_does_not_help(heard: str) -> None:
    pause = config.WHISPER_SENTENCE_PAUSE_SECONDS
    plain = timed(I_SEE.text, 254.0, {"that": pause, "you": pause - 0.1})
    texts, _ = restored(heard, BEFORE, GENERATOR, plain)
    assert texts[1] == "You can restore the power from there."
    assert texts[2] == "I see I'll do that. Wait take this with you I hope you won't need it"


def test_pauses_in_other_languages() -> None:
    plain = timed(
        "eu já vi i tudo isso antes vamos embora daqui antes que eles voltem com mais gente "
        "para a vila velha",
        5.0,
        {"antes": 2.0},
    )
    texts, _ = restored("", plain, language="pt")
    assert texts[0].startswith("Eu já vi i tudo isso antes. Vamos embora daqui antes. Que eles")


def test_japanese_keeps_its_own_marks_and_gets_no_pause_marks() -> None:
    filler = " 橋 を 渡 っ て" * 5
    pieces = "後 ろ に 敵 が いる ぞ 気 を つ け ろ 早 く 逃 げ ろ ここ は 危 ない" + filler
    segment = timed(pieces, 5.0, {"ぞ": 2.0})
    japanese = Segment(segment.text.replace(" ", ""), segment.start, segment.end, segment.words)

    def heard(text: str) -> str:
        transcript = Transcript("ja", (japanese,))
        words = timed(text).words if text else ()
        return restore_punctuation(transcript, lambda *_: words).segments[0].text

    marked = pieces.replace("ぞ", "ぞ。").replace(" ろ 早", " ろ、 早") + "。"
    expected = "後ろに敵がいるぞ。気をつけろ、早く逃げろここは危ない"
    assert heard(marked) == expected + filler.replace(" ", "") + "。"
    assert heard("") == japanese.text


def test_common_japanese_sentence_is_not_heard_again() -> None:
    """Uma frase comum tem mais de 20 "palavras", que são quase caracteres."""
    segment = timed(
        "後 ろ に 敵 が いる ぞ 気 を つ け ろ 早 く 逃 げ ろ ここ は 危 ない から", 5.0
    )
    assert restored("", segment, language="ja")[1] == []


def test_spanish_opening_marks() -> None:
    plain = timed(
        "dónde está la llave del viejo cofre no la veo por ninguna parte de esta casa vamos a "
        "buscarla juntos ahora",
        5.0,
    )
    heard = (
        "¿Dónde está la llave del viejo cofre? No la veo por ninguna parte de esta casa. "
        "¡Vamos a buscarla juntos ahora!"
    )
    texts, _ = restored(heard, plain, language="es")
    assert texts == [heard]


def test_segment_without_words_is_kept() -> None:
    empty = Segment("texto", 1.0, 2.0, ())
    transcript = Transcript("en", (empty,))
    assert restore_punctuation(transcript, lambda *_: ()) == transcript
