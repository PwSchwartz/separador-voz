"""Testes da procura de termos como palavra inteira, nos idiomas do app."""

import pytest

from separador.word_match import find_term, has_term


@pytest.mark.parametrize(
    ("text", "term", "expected"),
    [
        ("Open the chest!", "chest", True),
        ("CHEST", "chest", True),
        ("The orchestra plays", "chest", False),
        ("Two bosses", "boss", False),
        ("Use C++ here", "C++", True),
        ("the save  point", "save point", True),
        # Nome: só com a inicial maiúscula
        ("a rose for you", "Rose", False),
        ("ROSE, come here", "Rose", True),
        # Letras com acento também são letras
        ("O chão é de pedra", "ch", False),
        ("Más allá", "All", False),
        # Japonês, chinês e coreano
        ("中ボスを倒せ", "ボス", True),
        ("ボスニアに行く", "ボス", False),
        ("これはGeraltです", "Geralt", True),
        ("杰洛特来了", "杰洛特", True),
        ("게롤트가 왔다", "게롤트", True),
        ("신게롤트", "게롤트", False),
        # Russo: o nome pode estar declinado, mas não ser o começo de outra palavra
        ("Я видел Геральта", "Геральт", True),
        ("Геральтовский", "Геральт", False),
        ("Томат", "Том", False),
        ("потом", "Том", False),
    ],
)
def test_has_term(text: str, term: str, expected: bool) -> None:
    assert has_term(text, term) is expected


def test_find_term_does_not_accept_inflections_by_default() -> None:
    assert [match.span() for match in find_term("Геральт и Геральта", "Геральт")] == [(0, 7)]
