"""Volta do texto traduzido para os blocos da legenda original."""

from dataclasses import replace
from itertools import groupby

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from separador import config
from separador.models import Cue, SubtitleRules
from separador.subtitles.builder import rules_for_language, text_width
from separador.subtitles.redistribute import divide, translated_cues
from separador.subtitles.sentences import split_sentences
from separador.subtitles.speakers import dialogue_dash
from separador.subtitles.unspaced import break_offsets, is_unspaced
from tests.test_sentences import cue, cues

RULES = SubtitleRules()


def translate(
    blocks: list[Cue], translations: list[str], language: str = "pt", rules: SubtitleRules = RULES
) -> list[Cue]:
    sentences = split_sentences(blocks, "en")
    return translated_cues(blocks, sentences, translations, language, rules)


def times(blocks: list[Cue]) -> list[tuple[float, float]]:
    return [(block.start, block.end) for block in blocks]


def test_sentence_goes_back_to_its_blocks_cutting_at_punctuation() -> None:
    blocks = cues("Listen, Silio, I was young and a dick,", "but there's no reason to do it.")
    result = translate(blocks, ["Olha, Silio, eu era jovem e um idiota, mas não há motivo."])
    assert [block.text for block in result] == [
        "Olha, Silio, eu era jovem e um idiota,",
        "mas não há motivo.",
    ]
    assert times(result) == times(blocks)


def test_each_sentence_stays_in_its_own_blocks() -> None:
    blocks = cues("Hi. We have to", "go right now.", "Come on!")
    result = translate(blocks, ["Oi.", "Temos que ir embora agora mesmo.", "Vamos!"])
    assert result[0].text.startswith("Oi. Temos")
    assert result[2].text == "Vamos!"
    assert " ".join(block.text for block in result) == (
        "Oi. Temos que ir embora agora mesmo. Vamos!"
    )


def test_pieces_do_not_end_in_a_weak_word() -> None:
    pieces = divide("ele foi para a casa de campo da tia", [10, 10], RULES)
    assert pieces[0].split()[-1] not in config.SUBTITLE_WEAK_LINE_ENDINGS


def test_block_that_does_not_fit_becomes_consecutive_blocks() -> None:
    rules = SubtitleRules(max_chars_per_line=20)
    text = "Esta frase traduzida é bem mais comprida, e não cabe em duas linhas."
    result = translate([cue(1, "A short sentence.", duration=4.0)], [text], rules=rules)
    assert len(result) == 2
    assert " ".join(" ".join(block.lines) for block in result) == text
    assert result[0].text.endswith(",")  # corta depois da pontuação
    assert (result[0].start, result[-1].end) == (1.0, 5.0)
    assert result[0].end == result[1].start
    share = (result[0].end - result[0].start) / 4.0
    assert share == pytest.approx(len("Esta frase traduzida é bem mais comprida,") / 66, abs=0.02)
    assert [block.index for block in result] == [1, 2]


def test_one_line_limit_splits_as_many_times_as_needed() -> None:
    rules = SubtitleRules(max_chars_per_line=12, max_lines=1)
    result = translate([cue(1, "One.")], ["uma frase que precisa de muitos blocos"], rules=rules)
    assert len(result) > 2
    assert all(len(block.lines) == 1 and len(block.lines[0]) <= 12 for block in result)


def test_translation_shorter_than_the_blocks_extends_the_previous_one() -> None:
    blocks = cues("one", "two", "three.", "Next.")
    result = translate(blocks, ["Três.", "Próximo."])
    assert [block.text for block in result] == ["Três.", "Próximo."]
    assert times(result) == [(1.0, 4.0), (4.0, 5.0)]


def test_missing_translation_keeps_the_original_text() -> None:
    result = translate(cues("First part,", "second part.", "Bye."), ["", "Tchau."])
    assert [block.text for block in result] == ["First part,", "second part.", "Tchau."]


def test_dialogue_keeps_one_line_per_person() -> None:
    result = translate(cues("- Ready? / - No."), ["Pronto?", "Não."])
    assert result[0].lines == ("- Pronto?", "- Não.")


def people(*speakers: tuple[int, ...]) -> list[Cue]:
    """Blocos em inglês de uma pessoa ou, com duas, de diálogo."""
    return [
        replace(cue(index, "-Ready? / -No." if len(who) > 1 else "Come here."), speakers=who)
        for index, who in enumerate(speakers, start=1)
    ]


@pytest.mark.parametrize(
    ("language", "answers", "expected"),
    [
        ("pt", ["Pronto?", "Não."], ("- Pronto?", "- Não.")),
        ("de", ["Bereit?", "Nein."], ("-Bereit?", "-Nein.")),
        ("zh", ["准备好了吗？", "没有。"], ("-准备好了吗？", "-没有。")),
        # Se o modelo repetir um travessão, ele não fica dobrado.
        ("pt", ["– Pronto?", "- Não."], ("- Pronto?", "- Não.")),
    ],
)
def test_dash_follows_the_target_language(
    language: str, answers: list[str], expected: tuple[str, ...]
) -> None:
    [block] = translate(people((4, 2)), answers, language)
    assert block.lines == expected
    assert block.speakers == (4, 2)


def test_japanese_dialogue_becomes_one_block_per_person() -> None:
    result = translate(people((4, 2)), ["準備はいい？", "まだ。"], "ja")
    assert [(b.lines, b.speakers) for b in result] == [
        (("準備はいい？",), (4,)),
        (("まだ。",), (2,)),
    ]
    assert (result[0].start, result[-1].end) == (1.0, 2.0)
    assert result[0].end == result[1].start


def test_dialogue_too_long_for_its_lines_keeps_the_people_apart() -> None:
    rules = SubtitleRules(max_chars_per_line=18)
    answers = ["Você está pronto para ir?", "Ainda não, espere um pouco."]
    result = translate(people((4, 2)), answers, rules=rules)
    assert [(" ".join(b.lines), b.speakers) for b in result] == [
        ("Você está pronto para ir?", (4,)),
        ("Ainda não, espere um pouco.", (2,)),
    ]


def test_split_block_keeps_its_speaker() -> None:
    rules = SubtitleRules(max_chars_per_line=12)
    result = translate(people((3,), (1,)), ["Venha já para cá, por favor.", "Venha."], rules=rules)
    assert [b.speakers for b in result] == [(3,)] * (len(result) - 1) + [(1,)]
    assert len(result) > 2


def test_dialogue_that_does_not_fit_is_split() -> None:
    rules = SubtitleRules(max_chars_per_line=15)
    answers = ["- Você está pronto para ir?", "- Ainda não, espere um pouco."]
    result = translate(cues("- Ready? / - No."), answers, rules=rules)
    assert len(result) > 1
    assert all(len(block.lines) <= 2 for block in result)


def test_block_with_only_style_tags_is_dropped() -> None:
    assert [b.text for b in translate(cues("<i></i>", "Hi."), ["Oi."])] == ["Oi."]


@pytest.mark.parametrize(
    ("language", "text", "limit"),
    [
        ("ja", "後ろに敵がいるぞ, 気をつけて早くここから逃げなければならない。", 13),
        ("zh", "亚马逊河也是地球上最宽的河流,有些河段的宽度可达6英里,真的非常宽。", 16),
        ("ko", "단아 안에는 큰 숲이 없었기 때문에 나무가 무척 비쌌다고 한다.", 16),
    ],
)
def test_asian_targets_use_their_own_limits(language: str, text: str, limit: int) -> None:
    blocks = [cue(1, "There is an enemy behind you,", duration=2.0), cue(3, "so be careful.")]
    result = translate(blocks, [text], language)
    rules = rules_for_language(RULES, language)
    for block in result:
        assert len(block.lines) <= RULES.max_lines
        assert all(text_width(line, rules) <= limit for line in block.lines)
    separator = " " if language == "ko" else ""
    joined = separator.join(line for block in result for line in block.lines)
    assert joined == (text if language == "ko" else joined)
    if language != "ko":
        assert " " not in joined
        assert "," not in joined  # vira a vírgula do idioma


word = st.text("abcdeçãé", min_size=1, max_size=9)
ending = st.sampled_from(["", "", "", ",", ".", "?", "…"])
words = st.builds(lambda text, mark: text + mark, word, ending)
phrase = st.lists(words, min_size=1, max_size=14).map(" ".join)
asian = st.text("敵後気逃早的河是。、？ーっか", min_size=1, max_size=40).map(
    lambda text: "敵" + text
)


@settings(max_examples=300, deadline=None)
@given(
    blocks=st.lists(phrase, min_size=1, max_size=6),
    data=st.data(),
    max_chars=st.integers(9, 42),
    max_lines=st.integers(1, 3),
    language=st.sampled_from(["pt", "ko", "ja", "zh"]),
)
def test_invariants(
    blocks: list[str], data: st.DataObject, max_chars: int, max_lines: int, language: str
) -> None:
    original = [cue(index, text) for index, text in enumerate(blocks, start=1)]
    sentences = split_sentences(original, "pt")
    target = asian if language in config.LANGUAGES_WITHOUT_SPACES else phrase
    answers = [data.draw(target) for _ in sentences]
    asked = SubtitleRules(max_chars_per_line=max_chars, max_lines=max_lines)
    result = translated_cues(original, sentences, answers, language, asked)

    # Nada do texto se perde nem troca de ordem.
    def marks(text: str) -> str:
        return "".join(text.split()).translate(str.maketrans(",?!", "，？！")).replace("、", "，")

    assert marks("".join(line for b in result for line in b.lines)) == marks("".join(answers))
    # Todo bloco cabe nos limites do idioma (uma palavra maior que a linha fica sozinha).
    rules = rules_for_language(asked, language)
    assert all(len(b.lines) <= max_lines for b in result)
    for line in (line for b in result for line in b.lines):
        breakable = bool(break_offsets(line)) if is_unspaced(language) else " " in line
        assert text_width(line, rules) <= rules.max_chars_per_line or not breakable
    # Em ordem, sem sobreposição e dentro do tempo original.
    assert [b.index for b in result] == list(range(1, len(result) + 1))
    assert all(b.start < b.end for b in result)
    assert all(a.end <= b.start for a, b in zip(result, result[1:], strict=False))
    assert (result[0].start, result[-1].end) == (original[0].start, original[-1].end)
    assert {b.start for b in original} & {b.start for b in result}


@settings(max_examples=300, deadline=None)
@given(
    people_of=st.lists(
        st.lists(st.integers(1, 4), min_size=1, max_size=2, unique=True).map(tuple),
        min_size=1,
        max_size=6,
    ),
    data=st.data(),
    max_chars=st.integers(9, 42),
    max_lines=st.integers(1, 3),
    language=st.sampled_from(["pt", "en", "ko", "ja", "zh"]),
)
def test_speaker_invariants(
    people_of: list[tuple[int, ...]],
    data: st.DataObject,
    max_chars: int,
    max_lines: int,
    language: str,
) -> None:
    original = people(*people_of)
    sentences = split_sentences(original, "en")
    target = asian if language in config.LANGUAGES_WITHOUT_SPACES else phrase
    answers = [data.draw(target) for _ in sentences]
    asked = SubtitleRules(max_chars_per_line=max_chars, max_lines=max_lines)
    result = translated_cues(original, sentences, answers, language, asked)

    dash = dialogue_dash(language)
    rules = rules_for_language(asked, language)
    for block in result:
        assert len(block.lines) <= max_lines
        # No máximo duas pessoas, uma por linha, com o travessão do idioma de destino.
        assert len(block.speakers) in (1, 2)
        if len(block.speakers) == 2:
            assert dash is not None
            assert len(block.lines) == 2
            assert all(line.startswith(dash) for line in block.lines)
            assert all(text_width(line, rules) <= rules.max_chars_per_line for line in block.lines)
    # Quem fala aparece na mesma ordem.
    order = [who for block in result for who in block.speakers]
    wanted = [who for block in original for who in block.speakers]
    assert [who for who, _ in groupby(order)] == [who for who, _ in groupby(wanted)]
    assert all(a.end <= b.start for a, b in zip(result, result[1:], strict=False))
    assert all(b.start < b.end for b in result)
    assert (result[0].start, result[-1].end) == (original[0].start, original[-1].end)
