"""Procura de um termo no texto como palavra inteira, em qualquer dos idiomas do app.

Um termo com inicial maiúscula é um nome, e só vale com ela: "Rose" não está em "a rose".

Nos alfabetos com espaços, "chest" não está em "orchestra". O japonês e o chinês não separam
as palavras, e o coreano cola partículas no fim delas: ali, o limite é a troca de escrita.
"""

import re
from collections.abc import Iterator
from functools import lru_cache

from separador import config

_KATAKANA = "ァ-ヺー"
_HANGUL = "가-힣"
_CJK = f"ぁ-ゟ{_KATAKANA}㐀-䶿一-鿿々{_HANGUL}"
_LETTER = rf"[^\W{_CJK}]"  # letras e números dos alfabetos com espaços entre as palavras
_CYRILLIC = "Ѐ-ӿ"


def find_term(text: str, term: str, inflected: bool = False) -> Iterator[re.Match[str]]:
    """Lugares do texto em que o termo aparece.

    `inflected` aceita o termo declinado do russo ("Геральт" está em "Геральта").
    """
    for match in _pattern(term, inflected).finditer(text):
        if match.group()[0].isupper() or not term[0].isupper():
            yield match


def has_term(text: str, term: str) -> bool:
    """Indica se o termo, declinado ou não, está no texto."""
    return any(find_term(text, term, inflected=True))


@lru_cache(maxsize=10_000)
def _pattern(term: str, inflected: bool) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(part) for part in term.split())
    end = _end_boundary(term[-1])
    if inflected and len(term) >= config.CYRILLIC_INFLECTED_MIN_CHARS and _is(_CYRILLIC, term[-1]):
        end = rf"(?![{_CYRILLIC}]{{{config.CYRILLIC_ENDING_MAX_CHARS + 1}}})"
    return re.compile(_start_boundary(term[0]) + body + end, re.IGNORECASE)


def _start_boundary(char: str) -> str:
    for script in (_KATAKANA, _HANGUL):
        if _is(script, char):
            return f"(?<![{script}])"
    return "" if _is(_CJK, char) else f"(?<!{_LETTER})"


def _end_boundary(char: str) -> str:
    if _is(_KATAKANA, char):
        return f"(?![{_KATAKANA}])"
    return "" if _is(_CJK, char) else f"(?!{_LETTER})"


def _is(script: str, char: str) -> bool:
    return re.fullmatch(f"[{script}]", char) is not None
