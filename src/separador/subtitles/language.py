"""Palpite do idioma de um texto de legenda, sem bibliotecas nem internet.

Serve para traduzir um .srt existente sem informar o idioma: o modelo não precisa dele, mas
a junção das frases em japonês e chinês e o aviso de "já está nesse idioma" precisam. Nos
vídeos, quem diz o idioma é o Whisper.
"""

import re
from collections import Counter

# Palavras muito comuns que distinguem os idiomas latinos entre si. As que aparecem em mais
# de um contam para todos, sem desempatar.
_COMMON_WORDS: dict[str, str] = {
    "pt": "não que você vocês está estão uma um com para isso ele ela eu meu minha muito mais "
    "como mas o os e é foi são do da no na em por se tem aqui agora então também",
    "en": "the and you is are to of it that this not what we i he she have has was do don't "
    "for with in on my your be there here it's i'm",
    "es": "no que usted ustedes está están una un con para eso él ella yo mi muy más como pero "
    "el los y es fue son del la las en por se tiene aquí ahora entonces también lo",
    "fr": "ne pas que vous tu est sont une un avec pour ça il elle je mon ma très plus comme "
    "mais le les et des du la dans par se ici maintenant alors aussi c'est j'ai nous",
    "de": "nicht dass sie du ist sind eine ein mit für das er ich mein meine sehr mehr wie "
    "aber der die den und war im in von zu hier jetzt dann auch es wir hat haben",
    "it": "non che voi è sono una un con per questo lui lei io mio mia molto più come ma il lo "
    "gli e di del della la in se ha qui adesso allora anche ho ci c'è",
}
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_MIN_LETTERS = 12  # menos que isto não dá para dizer
_SCRIPT_SHARE = 0.3  # fração das letras que define o alfabeto
_MIN_MARGIN = 1.3  # o vencedor precisa desta vantagem sobre o segundo


def guess_language(text: str) -> str | None:
    """Código do idioma do texto, entre os SPOKEN_LANGUAGES, ou None na dúvida."""
    letters = [char for char in text if char.isalpha()]
    if len(letters) < _MIN_LETTERS:
        return None
    scripts = Counter(map(_script, letters))
    if scripts["kana"] and scripts["kana"] + scripts["han"] >= _SCRIPT_SHARE * len(letters):
        return "ja"
    for script, language in (("hangul", "ko"), ("han", "zh"), ("cyrillic", "ru")):
        if scripts[script] >= _SCRIPT_SHARE * len(letters):
            return language
    return _guess_latin(text)


def _script(char: str) -> str:
    if "぀" <= char <= "ヿ":
        return "kana"
    if "一" <= char <= "鿿":
        return "han"
    if "가" <= char <= "힣":
        return "hangul"
    return "cyrillic" if "Ѐ" <= char <= "ӿ" else "latin"


def _guess_latin(text: str) -> str | None:
    words = Counter(_WORD.findall(text.lower().replace("’", "'")))
    scores = Counter(
        {
            language: sum(words[word] for word in common.split())
            for language, common in _COMMON_WORDS.items()
        }
    )
    (best, first), (_, second) = scores.most_common(2)
    return best if first >= 2 and first >= _MIN_MARGIN * second else None
