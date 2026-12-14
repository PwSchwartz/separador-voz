"""Testes da quebra de texto das legendas em linhas."""

import pytest

from separador.errors import SubtitleError
from separador.subtitles.wrap import minimum_line_count, normalize_text, wrap_text

GIANT = "anticonstitucionalissimamente"  # 29 letras


# --- Normalização ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Olá   mundo  ", "Olá mundo"),
        ("Olá , mundo !", "Olá, mundo!"),
        ("Wait ... what ?", "Wait... what?"),
        ("um\tdois\ntrês", "um dois três"),
        ("", ""),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


# --- Casos básicos -------------------------------------------------------------------


def test_text_that_fits_stays_in_one_line() -> None:
    assert wrap_text("Vamos lá, pessoal!", 42, 2) == ("Vamos lá, pessoal!",)


def test_one_line_even_when_more_lines_are_allowed() -> None:
    text = "the quick brown fox jumps over the lazy dog"  # 43 caracteres
    assert wrap_text(text, 43, 3) == (text,)


def test_empty_text_has_no_lines() -> None:
    assert wrap_text("   ", 42, 2) == ()


def test_uses_the_minimum_number_of_lines() -> None:
    lines = wrap_text("um dois três quatro cinco seis sete oito", 20, 3)
    assert len(lines) == 2


def test_never_breaks_words_and_respects_limit() -> None:
    text = "Precisamos falar com o velho da vila e depois voltar"
    lines = wrap_text(text, 30, 2)
    assert " ".join(lines) == text
    assert all(len(line) <= 30 for line in lines)


def test_text_that_does_not_fit_raises() -> None:
    with pytest.raises(SubtitleError) as info:
        wrap_text("um dois três quatro cinco seis sete oito nove dez", 10, 2)
    assert "não cabe em 2 linha(s) de 10 caracteres" in info.value.user_message


@pytest.mark.parametrize(("max_chars", "max_lines"), [(0, 2), (42, 0)])
def test_invalid_limits_raise(max_chars: int, max_lines: int) -> None:
    with pytest.raises(SubtitleError):
        wrap_text("texto", max_chars, max_lines)


# --- Palavra maior que o limite ----------------------------------------------------------


def test_giant_word_alone_in_one_line() -> None:
    assert wrap_text(GIANT, 10, 1) == (GIANT,)


def test_giant_word_gets_its_own_line() -> None:
    assert wrap_text(f"é {GIANT} sim", 10, 3) == ("é", GIANT, "sim")


def test_giant_word_that_needs_too_many_lines_raises() -> None:
    with pytest.raises(SubtitleError):
        wrap_text(f"é {GIANT} sim", 10, 2)


def test_minimum_line_count_greedy() -> None:
    assert minimum_line_count(["a", "bb", "ccc"], 6) == 2
    assert minimum_line_count([GIANT, "a"], 10) == 2


# --- Preferências, na ordem ---------------------------------------------------------------


def test_prefers_balanced_lines_over_filling_the_first() -> None:
    # Preenchendo a primeira linha ao máximo sairia "...the lazy" / "dog".
    lines = wrap_text("the quick brown fox jumps over the lazy dog", 40, 2)
    assert lines == ("the quick brown fox", "jumps over the lazy dog")


def test_prefers_break_after_punctuation() -> None:
    # A divisão mais equilibrada seria "...chefe da" / "fase, ele é muito forte".
    lines = wrap_text("Cuidado com o chefe da fase, ele é muito forte", 30, 2)
    assert lines == ("Cuidado com o chefe da fase,", "ele é muito forte")


def test_prefers_break_after_punctuation_in_english() -> None:
    # A divisão mais equilibrada seria "...the dragon, run" / "to the castle right away".
    lines = wrap_text("If you see the dragon, run to the castle right away", 30, 2)
    assert lines == ("If you see the dragon,", "run to the castle right away")


def test_punctuation_does_not_beat_a_very_unbalanced_split() -> None:
    lines = wrap_text("Sim, eu acho que nós podemos ir para o próximo nível", 30, 2)
    assert lines[0] != "Sim,"


def test_avoids_a_single_word_on_the_last_line() -> None:
    # A divisão mais equilibrada deixaria "urgentemente" sozinha na última linha.
    assert wrap_text("Corre para lá urgentemente", 18, 2) == ("Corre para", "lá urgentemente")


def test_avoids_ending_a_line_with_a_short_function_word_pt() -> None:
    # A divisão mais equilibrada terminaria a primeira linha em "que".
    lines = wrap_text("Vamos pegar a chave que está no fundo da caverna", 30, 2)
    assert lines == ("Vamos pegar a chave", "que está no fundo da caverna")


def test_avoids_ending_a_line_with_a_short_function_word_en() -> None:
    # A divisão mais equilibrada terminaria a primeira linha em "to".
    lines = wrap_text("We have to go and talk to the old man of the village", 30, 2)
    assert lines == ("We have to go and talk", "to the old man of the village")


def test_weak_word_is_avoided_when_possible() -> None:
    assert wrap_text("Eu vi o dragão", 8, 2) == ("Eu vi", "o dragão")


def test_weak_word_is_kept_when_there_is_no_alternative() -> None:
    assert wrap_text("Eu vi o dragão", 7, 2) == ("Eu vi o", "dragão")
