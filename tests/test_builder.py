"""Testes do montador de blocos de legenda com casos concretos (português e inglês)."""

import pytest

from separador import config
from separador.models import Cue, Segment, SubtitleRules, Transcript, Word
from separador.subtitles.builder import (
    TimedWord,
    build_cues,
    extended_end,
    natural_end,
    punctuation_bonus,
)

RULES = SubtitleRules()  # 42 caracteres, 2 linhas, 1 a 6 s, pausa 0,6 s, 17 cps, 0,08 s
WordSpec = tuple[str, float, float]


def segment(*words: WordSpec) -> Segment:
    built = tuple(Word(text, start, end, 0.9) for text, start, end in words)
    return Segment(
        text=" ".join(w.text for w in built), start=built[0].start, end=built[-1].end, words=built
    )


def transcript(*segments: Segment) -> Transcript:
    return Transcript(language="pt", segments=segments)


def spoken(text: str, start: float, word_seconds: float = 0.3, gap: float = 0.05) -> Segment:
    """Segmento com palavras de duração fixa, uma logo depois da outra."""
    words: list[WordSpec] = []
    time = start
    for token in text.split():
        words.append((token, time, time + word_seconds))
        time += word_seconds + gap
    return segment(*words)


def texts(cues: list[Cue]) -> list[str]:
    return [" ".join(cue.lines) for cue in cues]


# --- Casos básicos -------------------------------------------------------------------


def test_empty_transcript_gives_no_cues() -> None:
    assert build_cues(transcript(), RULES) == []
    assert build_cues(Transcript(language="pt", segments=(Segment("", 0, 1, ()),)), RULES) == []


def test_short_sentence_is_one_cue() -> None:
    cues = build_cues(transcript(spoken("Olá, tudo bem?", 2.0)), RULES)
    assert len(cues) == 1
    cue = cues[0]
    assert cue.index == 1
    assert cue.lines == ("Olá, tudo bem?",)
    assert cue.start == 2.0
    # Fala de 0,95 s estendida até a duração mínima (último bloco: sem limite à frente).
    assert cue.end == pytest.approx(3.0)


def test_long_sentence_becomes_several_cues() -> None:
    text = (
        "Então pessoal hoje nós vamos atravessar a floresta inteira sem usar nenhuma poção "
        "e depois enfrentar o chefe final da fase que dizem ser o mais difícil do jogo todo"
    )
    cues = build_cues(transcript(spoken(text, 0.0, word_seconds=0.2, gap=0.02)), RULES)
    assert len(text) > 2 * RULES.max_lines * RULES.max_chars_per_line - 10
    assert len(cues) >= 2
    assert " ".join(texts(cues)) == text
    for cue in cues:
        assert len(cue.lines) <= RULES.max_lines
        assert all(len(line) <= RULES.max_chars_per_line for line in cue.lines)
    assert [cue.index for cue in cues] == list(range(1, len(cues) + 1))


def test_long_pause_splits_cues() -> None:
    seg = segment(
        ("Espera", 0.0, 0.4), ("aí.", 0.45, 0.8), ("Pronto", 2.0, 2.4), ("agora", 2.45, 2.9)
    )
    cues = build_cues(transcript(seg), RULES)
    assert texts(cues) == ["Espera aí.", "Pronto agora"]


def test_short_pause_does_not_split() -> None:
    seg = segment(("Wait", 0.0, 0.4), ("for", 0.9, 1.1), ("it", 1.15, 1.3))
    assert texts(build_cues(transcript(seg), RULES)) == ["Wait for it"]


def test_max_duration_splits_slow_speech() -> None:
    slow = segment(*[(f"palavra{i}", i * 0.5, i * 0.5 + 0.45) for i in range(16)])
    cues = build_cues(transcript(slow), RULES)
    assert len(cues) >= 2
    for cue in cues:
        assert cue.end - cue.start <= RULES.max_duration + 1e-9


# --- Troca de segmento e pontuação -----------------------------------------------------------


def test_segment_change_closes_a_reasonably_filled_cue() -> None:
    first = spoken("Nós finalmente chegamos ao castelo", 0.0)  # 34 caracteres
    second = spoken("e agora", first.end + 0.1)
    assert texts(build_cues(transcript(first, second), RULES)) == [
        "Nós finalmente chegamos ao castelo",
        "e agora",
    ]


def test_segment_change_keeps_a_tiny_cue_open() -> None:
    first = spoken("Ok", 0.0)
    second = spoken("vamos nessa", first.end + 0.1)
    assert texts(build_cues(transcript(first, second), RULES)) == ["Ok vamos nessa"]


def test_sentence_end_closes_a_half_full_cue() -> None:
    seg = spoken("We finally reached the castle gate at night. Now what?", 0.0)
    assert texts(build_cues(transcript(seg), RULES)) == [
        "We finally reached the castle gate at night.",
        "Now what?",
    ]


def test_sentence_end_keeps_a_short_cue_open() -> None:
    seg = spoken("Sim. Vamos.", 0.0)
    assert texts(build_cues(transcript(seg), RULES)) == ["Sim. Vamos."]


def test_text_is_normalized() -> None:
    seg = segment(("Olá", 0.0, 0.3), (",", 0.3, 0.31), ("  mundo", 0.35, 0.7), ("!", 0.7, 0.72))
    assert build_cues(transcript(seg), RULES)[0].lines == ("Olá, mundo!",)


def test_giant_word_is_kept_whole() -> None:
    giant = "Pneumoultramicroscopicossilicovulcanoconiótico"
    seg = segment(("A", 0.0, 0.2), ("palavra", 0.25, 0.6), ("é", 0.65, 0.7), (giant, 0.75, 2.0))
    cues = build_cues(transcript(seg), SubtitleRules(max_chars_per_line=20))
    assert any(giant in cue.lines for cue in cues)
    assert " ".join(texts(cues)) == f"A palavra é {giant}"


# --- Tempos: extensão e limites ---------------------------------------------------------------


def test_min_duration_extension_is_limited_by_next_cue() -> None:
    first = segment(("Oi.", 0.0, 0.3))
    second = segment(("Tudo", 0.9, 1.2), ("bem?", 1.25, 1.6))
    cues = build_cues(transcript(first, second), RULES)
    assert texts(cues) == ["Oi.", "Tudo bem?"]
    # Queria ir até 1,0 s (duração mínima), mas para a min_gap antes do próximo bloco.
    assert cues[0].end == pytest.approx(0.9 - RULES.min_gap)
    assert cues[1].start == 0.9


def test_min_duration_extension_when_there_is_room() -> None:
    first = segment(("Oi.", 0.0, 0.3))
    second = segment(("Tudo", 5.0, 5.3), ("bem?", 5.35, 5.7))
    cues = build_cues(transcript(first, second), RULES)
    assert cues[0].end == pytest.approx(RULES.min_duration)


FAST_TEXT = "Corre corre que o monstro está logo atrás de você"  # 49 caracteres


def test_reading_speed_extension_limited_by_next_cue() -> None:
    fast = spoken(FAST_TEXT, 0.0, 0.1, 0.0)
    following = spoken("Ufa", 2.0)
    cues = build_cues(transcript(fast, following), RULES)
    assert texts(cues) == [FAST_TEXT, "Ufa"]
    # 49 caracteres a 17 cps pediriam 2,88 s; o próximo bloco começa em 2,0 s.
    assert cues[0].end == pytest.approx(2.0 - RULES.min_gap)


def test_reading_speed_extension_with_room() -> None:
    fast = spoken(FAST_TEXT, 0.0, 0.1, 0.0)
    cues = build_cues(transcript(fast, spoken("Ufa", 10.0)), RULES)
    assert cues[0].end == pytest.approx(len(FAST_TEXT) / RULES.max_chars_per_second)


def test_no_extension_when_next_cue_is_too_close() -> None:
    first = segment(("Ei", 0.0, 0.5))
    second = segment(("você", 0.55, 0.9))
    rules = SubtitleRules(pause_split=0.04)  # a pausa de 0,05 s já separa os blocos
    cues = build_cues(transcript(first, second), rules)
    assert cues[0].end == pytest.approx(0.5)  # sem espaço para estender: mantém o natural


def test_overlapping_words_never_produce_overlapping_cues() -> None:
    first = segment(("Primeira", 0.0, 0.6), ("frase.", 0.65, 2.5))
    second = segment(("Segunda", 2.0, 2.4), ("aqui", 2.45, 2.8))  # começa antes do fim acima
    cues = build_cues(transcript(first, second), SubtitleRules(pause_split=10))
    for current, following in zip(cues, cues[1:], strict=False):
        assert current.end <= following.start


def test_identical_word_times_keep_cues_in_order() -> None:
    same = segment(*[(f"p{i}", 1.0, 1.0) for i in range(40)])
    cues = build_cues(transcript(same), RULES)
    assert [c.index for c in cues] == list(range(1, len(cues) + 1))
    for current, following in zip(cues, cues[1:], strict=False):
        assert current.start < following.start
        assert current.end <= following.start
    assert all(c.end > c.start for c in cues)


@pytest.mark.parametrize(
    ("natural_end", "chars", "next_start", "expected"),
    [
        (1.5, 10, None, 1.5),  # já passa da duração mínima e da leitura
        (0.2, 5, None, 1.0),  # duração mínima
        (0.5, 51, None, 3.0),  # 51 / 17 = 3 s de leitura
        (0.5, 200, None, 6.0),  # leitura limitada por max_duration
        (0.2, 5, 0.58, 0.5),  # limitado pelo próximo bloco menos min_gap
        (0.55, 5, 0.6, 0.55),  # sem espaço: mantém o natural
        (0.9, 5, 0.7, 0.7),  # palavras sobrepostas: corta no início do próximo
    ],
)
def test_extended_end(
    natural_end: float, chars: int, next_start: float | None, expected: float
) -> None:
    assert extended_end(0.0, natural_end, chars, next_start, RULES) == pytest.approx(expected)


def test_constants_used_by_builder_exist() -> None:
    assert "." in config.SUBTITLE_SENTENCE_END
    assert "the" in config.SUBTITLE_WEAK_LINE_ENDINGS


# --- Melhor ponto de quebra quando o bloco enche (passo 1.5.1) -----------------------

CAPACITY = RULES.max_lines * RULES.max_chars_per_line
FAST = {"word_seconds": 0.2, "gap": 0.02}  # fala rápida: a duração máxima não interfere


def test_dialogue_breaks_after_comma_and_keeps_sentence_together() -> None:
    # Reprodução do diálogo do passo 1.5, que antes saía "…beat the" + "fire temple." (1 s).
    first = spoken(
        "Okay guys, welcome back to the channel, today we are finally going to beat the "
        "fire temple.",
        0.0,
        word_seconds=0.27,
    )
    second = spoken(
        "Wait, do you hear that? I think there is something behind the door.",
        6.62,
        word_seconds=0.27,
    )
    result = texts(build_cues(transcript(first, second), RULES))
    assert result[0].endswith("channel,")
    assert result[1] == "today we are finally going to beat the fire temple."
    assert result[2] == "Wait, do you hear that? I think there is something behind the door."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Eu acho que a gente consegue passar por essa parte sem gastar nenhuma poção "
            "se tomar cuidado com os inimigos",
            [
                "Eu acho que a gente consegue passar por essa parte sem",
                "gastar nenhuma poção se tomar cuidado com os inimigos",
            ],
        ),
        (
            "I really think we can get through this part without using any potions "
            "if we are careful with the enemies",
            [
                "I really think we can get through this part without",
                "using any potions if we are careful with the enemies",
            ],
        ),
    ],
)
def test_capacity_cut_balances_blocks_without_punctuation(text: str, expected: list[str]) -> None:
    # Quebrar na última palavra que coube deixaria uma sobra curta e isolada.
    result = texts(build_cues(transcript(spoken(text, 0.0, **FAST)), RULES))
    assert result == expected
    assert all(len(block) >= config.SUBTITLE_CUT_SHORT_TAIL_FRACTION * CAPACITY for block in result)


@pytest.mark.parametrize(
    ("text", "weak_end", "expected"),
    [
        (
            "Precisamos voltar correndo até a velha entrada da caverna escura antes que "
            "os monstros apareçam de novo",
            "da",
            [
                "Precisamos voltar correndo até a velha entrada",
                "da caverna escura antes que os monstros apareçam de novo",
            ],
        ),
        (
            "He hid the secret map inside the tallest tower of the city and nobody has "
            "managed to find it yet",
            "of",
            [
                "He hid the secret map inside the tallest tower",
                "of the city and nobody has managed to find it yet",
            ],
        ),
    ],
)
def test_capacity_cut_avoids_weak_word_at_block_end(
    text: str, weak_end: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seg = spoken(text, 0.0, **FAST)
    assert texts(build_cues(transcript(seg), RULES)) == expected
    # Sem a penalidade, o ponto mais equilibrado terminaria na palavra fraca.
    monkeypatch.setattr(config, "SUBTITLE_CUT_WEAK_PENALTY", 0.0)
    assert texts(build_cues(transcript(seg), RULES))[0].endswith(f" {weak_end}")


def test_capacity_cut_prefers_sentence_end_over_comma() -> None:
    text = (
        "Pega a espada, o escudo e a poção azul. Depois a gente volta pela ponte e enfrenta "
        "o dragão"
    )
    result = texts(build_cues(transcript(spoken(text, 0.0, **FAST)), RULES))
    assert result[0] == "Pega a espada, o escudo e a poção azul."


def test_short_block_points_are_not_cut_candidates() -> None:
    # A vírgula logo no começo deixaria o bloco quase vazio: não é candidata.
    text = (
        "Olha, a gente precisa atravessar essa ponte velha bem devagar porque ela pode cair "
        "a qualquer momento"
    )
    result = texts(build_cues(transcript(spoken(text, 0.0, **FAST)), RULES))
    assert len(result[0]) >= config.SUBTITLE_CUT_MIN_FILL * CAPACITY


def test_other_closings_are_unchanged() -> None:
    # Pausa longa ainda fecha exatamente onde ocorre, mesmo com bloco curto.
    seg = segment(("Cuidado", 0.0, 0.4), ("com", 0.45, 0.6), ("a", 0.65, 0.7), ("lava", 2.0, 2.4))
    assert texts(build_cues(transcript(seg), RULES)) == ["Cuidado com a", "lava"]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("templo.", config.SUBTITLE_CUT_SENTENCE_BONUS),
        ("agora?", config.SUBTITLE_CUT_SENTENCE_BONUS),
        ("channel,", config.SUBTITLE_CUT_CLAUSE_BONUS),
        ("assim:", config.SUBTITLE_CUT_CLAUSE_BONUS),
        ("castelo", 0.0),
    ],
)
def test_punctuation_bonus(word: str, expected: float) -> None:
    assert punctuation_bonus(word) == expected


def test_cut_weights_rank_punctuation_and_penalties() -> None:
    assert config.SUBTITLE_CUT_SENTENCE_BONUS > config.SUBTITLE_CUT_CLAUSE_BONUS > 0
    assert 0 < config.SUBTITLE_CUT_SHORT_TAIL_FRACTION < config.SUBTITLE_CUT_MIN_FILL <= 0.5
    assert config.SUBTITLE_CUT_WEAK_PENALTY > 0
    assert config.SUBTITLE_CUT_SHORT_TAIL_PENALTY > 0


def timed(*specs: tuple[str, float, float, int]) -> list[TimedWord]:
    return [TimedWord(text, start, end, seg) for text, start, end, seg in specs]


def test_natural_end_stops_at_sentence_end_pause_and_segment() -> None:
    words = timed(
        ("um", 0.0, 0.2, 0),
        ("dois.", 0.25, 0.4, 0),
        ("três", 0.45, 0.6, 0),
        ("quatro", 2.0, 2.2, 0),  # pausa longa antes
        ("cinco", 2.25, 2.4, 0),
        ("seis", 2.45, 2.6, 1),  # outro segmento
    )
    assert natural_end(words, 0, RULES) == 2  # fim de frase depois de "dois."
    assert natural_end(words, 2, RULES) == 3  # pausa antes de "quatro"
    assert natural_end(words, 3, RULES) == 5  # troca de segmento antes de "seis"
    assert natural_end(words, 5, RULES) == 6  # fim do texto


def test_natural_end_stops_after_capacity() -> None:
    words = timed(*[(f"palavra{i:02d}", i * 0.1, i * 0.1 + 0.05, 0) for i in range(30)])
    end = natural_end(words, 0, RULES)
    assert end < len(words)
    assert len(" ".join(w.text for w in words[:end])) > CAPACITY
