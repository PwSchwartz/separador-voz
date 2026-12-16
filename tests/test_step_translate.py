"""Etapa de tradução com tradutor falso."""

import pytest

from separador.cancellation import CancelToken
from separador.errors import ProcessingCancelled
from separador.models import (
    Cue,
    Device,
    GlossaryTerm,
    SubtitleRules,
    TranslatedSubtitles,
    TranslationQuality,
)
from separador.steps.translate import run_translation
from separador.subtitles.builder import rules_for_language, text_width
from tests.fakes import FakeTranslator
from tests.test_sentences import cues

RULES = SubtitleRules()


def run(
    translator: FakeTranslator,
    blocks: list[Cue],
    target: str = "pt",
    source: str | None = "en",
    cancel: CancelToken | None = None,
    glossary: tuple[GlossaryTerm, ...] = (),
) -> TranslatedSubtitles:
    return run_translation(
        translator,
        blocks,
        source,
        target,
        TranslationQuality.STANDARD,
        Device.CPU,
        RULES,
        lambda fraction: None,
        cancel or CancelToken(),
        glossary,
    )


def test_engine_receives_whole_sentences_and_the_glossary() -> None:
    translator = FakeTranslator()
    term = GlossaryTerm("boss", "chefão")
    run(translator, cues("The boss", "is here. Run!"), glossary=(term,))
    assert translator.texts == ["The boss is here.", "Run!"]
    assert translator.glossaries == [(term,)]
    assert translator.requests == [("en", "pt", TranslationQuality.STANDARD, Device.CPU)]


def test_text_without_words_is_not_sent_nor_counted() -> None:
    translator = FakeTranslator(answers={"Hi.": "Oi.", "Bye.": "Tchau."})
    result = run(translator, cues("♪♪", "Hi.", "...", "Bye."))
    assert translator.texts == ["Hi.", "Bye."]
    assert [cue.text for cue in result.cues] == ["♪♪", "Oi.", "...", "Tchau."]
    assert result.untranslated == 0


def test_untranslated_sentences_are_counted_and_kept() -> None:
    result = run(FakeTranslator(answers={"Hi.": "Oi.", "Bye.": ""}), cues("Hi.", "Bye."))
    assert [cue.text for cue in result.cues] == ["Oi.", "Bye."]
    assert result.untranslated == 1


def test_empty_subtitle_does_not_load_the_model() -> None:
    translator = FakeTranslator()
    assert run(translator, []) == TranslatedSubtitles(())
    assert translator.calls == 0


@pytest.mark.parametrize(
    ("target", "answer", "limit"),
    [
        ("ja", "後ろに敵がいるから気をつけて早く逃げなければならないぞ。", 13),
        ("zh", "亚马逊河也是地球上最宽的河流有些河段的宽度可达六英里。", 16),
        ("ko", "단아 안에는 큰 숲이 없었기 때문에 나무가 무척 비쌌다.", 16),
    ],
)
def test_asian_targets(target: str, answer: str, limit: int) -> None:
    blocks = cues("There is an enemy behind you,", "so run.")
    sentence = "There is an enemy behind you, so run."
    result = run(FakeTranslator(answers={sentence: answer}), blocks, target)
    rules = rules_for_language(RULES, target)
    lines = [line for cue in result.cues for line in cue.lines]
    assert (" " if target == "ko" else "").join(lines) == answer
    assert all(text_width(line, rules) <= limit for line in lines)
    assert all(len(cue.lines) <= RULES.max_lines for cue in result.cues)


def test_source_without_spaces_is_joined_without_them() -> None:
    translator = FakeTranslator()
    run(translator, cues("後ろに敵が", "いるぞ。"), source="ja")
    assert translator.texts == ["後ろに敵がいるぞ。"]


def test_cancel() -> None:
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(ProcessingCancelled):
        run(FakeTranslator(), cues("Hi."), cancel=cancel)
