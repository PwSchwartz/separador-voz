"""Palpite do idioma de um .srt."""

import pytest

from separador import config
from separador.subtitles.language import guess_language

SAMPLES = {
    "pt": "Você não pode fazer isso agora. Eu sei que ele está aqui com a minha irmã.",
    "en": "You can't do this now. I know that he is here with my sister and the dog.",
    "es": "Usted no puede hacer esto ahora. Yo sé que él está aquí con mi hermana.",
    "fr": "Vous ne pouvez pas faire ça maintenant. Je sais qu'il est ici avec ma sœur.",
    "de": "Das kannst du jetzt nicht machen. Ich weiß, dass er mit meiner Schwester hier ist.",
    "it": "Non puoi farlo adesso. Io so che lui è qui con mia sorella e il cane.",
    "ja": "後ろに敵がいるぞ。気をつけろ。回復アイテム、まだ持ってる。",
    "ko": "단아 안에는 큰 숲이 없었기 때문에 나무가 무척 비쌌다.",
    "zh": "亚马逊河也是地球上最宽的河流，有些河段的宽度可达6英里。",
    "ru": "Ты не можешь сделать это сейчас. Я знаю, что он здесь.",
}


def test_every_language_has_a_sample() -> None:
    assert set(SAMPLES) == set(config.SPOKEN_LANGUAGES)


@pytest.mark.parametrize(("language", "text"), SAMPLES.items())
def test_guess(language: str, text: str) -> None:
    assert guess_language(text) == language


@pytest.mark.parametrize("text", ["", "OK!", "♪♪ 123 ...", "Tom Celia Barley Thom Silio"])
def test_no_guess_when_in_doubt(text: str) -> None:
    assert guess_language(text) is None
