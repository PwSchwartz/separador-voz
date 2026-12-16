"""Testes das legendas em idiomas sem espaços entre as palavras (japonês e chinês)."""

import pytest

from separador import config
from separador.errors import SubtitleError
from separador.models import Cue, Segment, SubtitleRules, Transcript, Word
from separador.subtitles import unspaced
from separador.subtitles.builder import build_cues, rules_for_language
from separador.subtitles.wrap import lines_needed, wrap_text
from tests.cjk_samples import JA_BOSS, JA_ENEMY, JA_SAVE_POINT, ZH_POLICE, ZH_RIVER

RULES = SubtitleRules()


def cues_of(language: str, *segments: Segment, rules: SubtitleRules = RULES) -> list[Cue]:
    return build_cues(Transcript(language, segments), rules)


def lines_of(language: str, *segments: Segment) -> list[tuple[str, ...]]:
    return [cue.lines for cue in cues_of(language, *segments)]


def tokens(text: str, *words: str, start: float = 0.0) -> Segment:
    """Segmento com palavras de 0,2 s, uma logo depois da outra."""
    built = tuple(
        Word(word, round(start + 0.2 * index, 3), round(start + 0.2 * (index + 1), 3), 0.9)
        for index, word in enumerate(words)
    )
    return Segment(text, built[0].start, built[-1].end, built)


# --- Casos reais do Whisper --------------------------------------------------------


def test_japanese_has_no_spaces_and_breaks_after_punctuation() -> None:
    cues = cues_of("ja", JA_ENEMY)
    assert [cue.lines for cue in cues] == [("おい、後ろに敵がいるぞ。", "気をつけろ。")]
    assert cues[0].start == JA_ENEMY.words[0].start


def test_japanese_does_not_cut_a_word_to_fill_the_line() -> None:
    # Cortando "セーブポイント" ao meio, tudo caberia num bloco só.
    assert lines_of("ja", JA_SAVE_POINT) == [
        ("じゃあ、", "一旦セーブポイントまで"),
        ("戻ろうか？",),
    ]


def test_japanese_with_number() -> None:
    assert lines_of("ja", JA_BOSS) == [("このボス、強すぎない。もう", "3回も負けてるんだけど。")]


def test_chinese_has_no_spaces_and_uses_its_own_limits() -> None:
    assert lines_of("zh", ZH_RIVER) == [
        ("亚马逊河也是地球上最宽的河流，", "有些河段的宽度可达6英里。")
    ]


def test_chinese_pause_still_closes_the_block() -> None:
    cues = cues_of("zh", ZH_POLICE)
    assert "".join("".join(cue.lines) for cue in cues) == "".join(
        word.text for word in ZH_POLICE.words
    ).replace(",", "，")
    pause_end = next(
        word.start
        for before, word in zip(ZH_POLICE.words, ZH_POLICE.words[1:], strict=False)
        if word.start - before.end >= RULES.pause_split
    )
    assert pause_end in [cue.start for cue in cues]


def test_korean_keeps_its_spaces_with_lines_of_at_most_16() -> None:
    text = "단아 안에는 큰 숲이 없었기 때문에 나무가 무척 비쌌다."
    blocks = lines_of("ko", tokens(text, *text.split()))
    lines = [line for block in blocks for line in block]
    assert " ".join(lines) == text
    assert all(len(line) <= 16 for line in lines)
    assert all(len(block) <= RULES.max_lines for block in blocks)


# --- Junção das palavras --------------------------------------------------------------


def test_spaces_between_latin_words_are_kept() -> None:
    segment = tokens("次は Grand Theft Auto だ。", "次", "は", "Grand", "Theft", "Auto", "だ。")
    assert "".join(lines_of("ja", segment)[0]) == "次はGrand Theft Autoだ。"


def test_no_space_after_converted_punctuation() -> None:
    assert lines_of("ja", tokens("敵, OK", "敵,", "OK")) == [("敵、OK",)]


def test_pieces_of_a_latin_word_or_number_are_joined() -> None:
    segment = tokens("YouTubeで7,000人", "You", "Tube", "で", "7,", "000", "人")
    assert lines_of("ja", segment) == [("YouTubeで7,000人",)]


def test_latin_words_of_different_segments_are_separated() -> None:
    first, second = tokens("OK", "OK"), tokens("GO", "GO", start=0.2)
    assert lines_of("ja", first, second) == [("OK GO",)]


def test_spaces_between_japanese_phrases_are_removed() -> None:
    assert lines_of("ja", tokens("はい 行こう", "はい", "行こう")) == [("はい行こう",)]


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("え,マジで?", "ja", "え、マジで？"),
        ("河流,很宽!", "zh", "河流，很宽！"),
        ("本当!?", "ja", "本当！？"),
        ("約7,000人", "ja", "約7,000人"),
        ("OK!", "ja", "OK!"),
    ],
)
def test_full_width_punctuation(text: str, language: str, expected: str) -> None:
    assert unspaced.full_width_punctuation(text, language) == expected


def test_segment_text_that_does_not_match_the_words_is_harmless() -> None:
    assert lines_of("ja", tokens("outro texto", "敵", "だ。")) == [("敵だ。",)]


# --- Larguras e limites -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "width"), [("敵だ。", 3), ("ー…", 2), ("OK", 1), ("7 人", 2), ("", 0)]
)
def test_display_width(text: str, width: float) -> None:
    assert unspaced.display_width(text) == width


def test_every_unspaced_language_has_limits_and_punctuation() -> None:
    languages = config.LANGUAGES_WITHOUT_SPACES
    assert languages == {"ja", "zh"}
    assert set(config.SUBTITLE_LANGUAGE_MAX_CHARS) == languages | {"ko"}
    assert set(config.SUBTITLE_LANGUAGE_MAX_CHARS_PER_SECOND) == languages | {"ko"}
    assert set(config.SUBTITLE_FULL_WIDTH_PUNCTUATION) == languages
    assert config.SUBTITLE_LANGUAGE_LIMITS_HINT == (
        "No máximo 13 em japonês, 16 em chinês e 16 em coreano."
    )


def test_rules_use_the_language_limits() -> None:
    japanese = rules_for_language(RULES, "ja")
    assert (japanese.max_chars_per_line, japanese.max_chars_per_second) == (13, 4.0)
    chinese = rules_for_language(RULES, "zh")
    assert (chinese.max_chars_per_line, chinese.max_chars_per_second) == (16, 9.0)
    korean = rules_for_language(RULES, "ko")
    assert (korean.max_chars_per_line, korean.max_chars_per_second) == (16, 12.0)
    assert chinese.max_lines == RULES.max_lines


def test_a_smaller_limit_chosen_by_the_user_wins() -> None:
    assert rules_for_language(SubtitleRules(max_chars_per_line=10), "ja").max_chars_per_line == 10


def test_reading_speed_of_the_language_extends_the_block() -> None:
    # 6 caracteres a 4 por segundo = 1,5 s (pelas regras gerais seria 1 s).
    cue = cues_of("ja", tokens("気をつけろ。", "気", "を", "つけろ。"))[0]
    assert cue.end - cue.start == pytest.approx(1.5)


# --- Quebra em linhas -------------------------------------------------------------------


def test_wrap_prefers_break_after_punctuation() -> None:
    assert wrap_text("ごめん、もう全部使っちゃった。", 13, 2, "ja") == (
        "ごめん、",
        "もう全部使っちゃった。",
    )
    assert wrap_text("因为远离大陆，哺乳动物无法长途跋涉而来。", 16, 2, "zh") == (
        "因为远离大陆，",
        "哺乳动物无法长途跋涉而来。",
    )


def test_wrap_breaks_between_phrases() -> None:
    assert wrap_text("飛び越えて車椅子を押している人たちがいました", 13, 2, "ja") == (
        "飛び越えて車椅子を",
        "押している人たちがいました",
    )


def test_wrap_breaks_between_characters_when_phrases_do_not_fit() -> None:
    text = "じゃあ、一旦セーブポイントまで戻ろうか？"
    assert lines_needed(text, 13, "ja") == 3
    lines = wrap_text(text, 13, 2, "ja")
    assert len(lines) == 2
    assert "".join(lines) == text
    assert all(unspaced.display_width(line) <= 13 for line in lines)


def test_wrap_never_starts_a_line_with_closing_punctuation() -> None:
    # Com 5 caracteres na primeira linha, a segunda começaria com "。".
    assert wrap_text("あいうえお。かきく", 5, 3, "ja")[0] != "あいうえお"
    for text in ("ああああ。ああああ", "「ああああ」ああああ", "ああああ……ああああ"):
        for line in wrap_text(text, 5, 3, "ja"):
            assert line[0] not in config.SUBTITLE_NO_LINE_START
            assert line[-1] not in config.SUBTITLE_NO_LINE_END


def test_long_vowel_marks_stay_with_the_previous_character_but_can_break() -> None:
    assert 1 not in unspaced.break_offsets("セーブ")
    assert 2 not in unspaced.break_offsets("ちょっと")
    assert wrap_text("わ" + "ー" * 15, 8, 2, "ja") == ("わ" + "ー" * 7, "ー" * 8)


def test_wrap_does_not_cut_latin_words() -> None:
    assert wrap_text("次はAnticonstitutionalだ", 5, 3, "ja") == (
        "次は",
        "Anticonstitutional",
        "だ",
    )


def test_wrap_breaks_latin_words_at_the_space() -> None:
    assert wrap_text("Grand Theft Auto", 6, 2, "ja") in [
        ("Grand", "Theft Auto"),
        ("Grand Theft", "Auto"),
    ]


def test_wrap_text_that_does_not_fit_raises() -> None:
    with pytest.raises(SubtitleError, match="não cabe em 2 linha"):
        wrap_text("あ" * 27, 13, 2, "ja")
    assert wrap_text("あ" * 26, 13, 2, "ja") == ("あ" * 13, "あ" * 13)


def test_wrap_removes_loose_spaces() -> None:
    assert wrap_text("敵 、 次は Grand Theft だ", 13, 1, "ja") == ("敵、次はGrand Theftだ",)


def test_wrap_empty_text() -> None:
    assert wrap_text("  ", 13, 2, "ja") == ()


def test_phrase_wider_than_a_line_is_split_with_times_in_order() -> None:
    segment = Segment("あ" * 30, 0.0, 3.0, (Word("あ" * 30, 0.0, 3.0, 0.9),))
    found = unspaced.phrases(segment, "ja", 0.6, 13)
    assert "".join(phrase.text for phrase in found) == "あ" * 30
    assert all(len(phrase.text) <= 13 for phrase in found)
    assert [phrase.start for phrase in found] == sorted(phrase.start for phrase in found)
    assert found[-1].end == 3.0


def test_segment_without_words() -> None:
    assert unspaced.phrases(Segment("", 0.0, 1.0, ()), "ja", 0.6, 13) == []
    assert cues_of("ja", Segment("", 0.0, 1.0, (Word(" ", 0.0, 1.0, 0.9),))) == []
