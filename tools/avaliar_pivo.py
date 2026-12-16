"""Pares distantes (ja, ko, zh, ru ↔ pt): direto × passando pelo inglês (passo 3.1).

Ferramenta de desenvolvimento: não faz parte do aplicativo nem do instalador.

    uv run python tools/avaliar_pivo.py --modelos PASTA --flores PASTA --saida PASTA

Os caminhos com LLM usam o llama-server (ver avaliar_llm.py) e só rodam com --servidor.
"""

import argparse
import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from avaliar_llm import Server
from avaliar_traducao import CANDIDATES, Candidate, Model, flores

DISTANT = ("ja", "ko", "zh", "ru")
PAIRS = (*((source, "pt") for source in DISTANT), *(("pt", target) for target in DISTANT))

# Diálogo de jogo escrito para este teste (não é de nenhuma obra); o português é a
# tradução de referência, também escrita aqui, e não um gabarito profissional.
DIALOGUE: dict[str, tuple[str, ...]] = {
    "pt": (
        "Ei, tem um inimigo atrás de você! Cuidado!",
        "Sério? Nem percebi.",
        "Você ainda tem itens de cura?",
        "Foi mal, já usei tudo.",
        "Então vamos voltar até o ponto de salvamento.",
        "Espera aí, deixa eu só abrir aquele baú.",
        "Esse chefão não é forte demais? Já perdi três vezes.",
        "Beleza, desta vez a gente derrota ele!",
        "Essa foi por pouco... Achei que ia morrer.",
        "Pessoal, obrigado por assistir ao vídeo de hoje!",
    ),
    "ja": (
        "おい、後ろに敵がいるぞ！気をつけろ！",
        "マジで？全然気づかなかった。",
        "回復アイテム、まだ持ってる？",
        "ごめん、もう全部使っちゃった。",
        "じゃあ、一旦セーブポイントまで戻ろうか。",
        "ちょっと待って、あの宝箱だけ開けさせて。",
        "このボス、強すぎない？もう三回も負けてるんだけど。",
        "よし、今度こそ倒すぞ！",
        "危なかった…死ぬかと思った。",
        "みんな、今日も動画を見てくれてありがとう！",
    ),
    "ko": (
        "야, 뒤에 적이 있어! 조심해!",
        "진짜? 전혀 몰랐어.",
        "회복 아이템 아직 있어?",
        "미안, 벌써 다 써 버렸어.",
        "그럼 일단 세이브 포인트까지 돌아가자.",
        "잠깐만, 저 보물 상자만 열고 갈게.",
        "이 보스 너무 세지 않아? 벌써 세 번이나 졌는데.",
        "좋아, 이번엔 꼭 잡는다!",
        "아슬아슬했다... 죽는 줄 알았어.",
        "여러분, 오늘도 영상 봐 주셔서 감사합니다!",
    ),
    "zh": (
        "喂，你后面有敌人！小心！",
        "真的假的？我完全没注意到。",
        "你还有回血道具吗？",
        "抱歉，已经全用完了。",
        "那我们先回存档点吧。",
        "等一下，让我先把那个宝箱打开。",
        "这个Boss也太强了吧？我都输了三次了。",
        "好，这次一定要打倒它！",
        "好险……我还以为要死了。",
        "大家好，感谢你们收看今天的视频！",
    ),
    "ru": (
        "Эй, сзади враг! Осторожно!",
        "Серьёзно? Я вообще не заметил.",
        "У тебя ещё остались аптечки?",
        "Прости, я уже всё потратил.",
        "Тогда давай вернёмся к точке сохранения.",
        "Погоди, дай я только открою тот сундук.",
        "Этот босс не слишком сильный? Я уже три раза проиграл.",
        "Ну всё, на этот раз мы его завалим!",
        "Чуть не попались... Я думал, что умру.",
        "Ребята, спасибо, что смотрите сегодняшнее видео!",
    ),
}

# Modelos OPUS-MT de cada par: pasta e rótulo do idioma de destino (None = não usa).
# Os de coreano (-orig) vêm do arquivo Marian original: no Hugging Face o vocabulário de
# origem está errado e a tradução sai sem sentido.
OPUS: dict[tuple[str, str], tuple[str, str | None]] = {
    ("ja", "en"): ("opus-ja-en", None),
    ("ko", "en"): ("opus-ko-en-orig", None),
    ("zh", "en"): ("opus-zh-en", None),
    ("ru", "en"): ("opus-ru-en", None),
    ("en", "pt"): ("opus-big-en-pt", ">>pob<<"),
    ("pt", "en"): ("opus-romance-en", None),
    ("en", "ja"): ("opus-en-ja", None),
    ("en", "ko"): ("opus-en-ko-orig", None),
    ("en", "zh"): ("opus-en-zh", ">>cmn_Hans<<"),
    ("en", "ru"): ("opus-en-ru", ">>rus<<"),
    ("ja", "pt"): ("opus-ja-pt", ">>por<<"),
    ("ru", "pt"): ("opus-ru-pt", ">>pob<<"),
    ("pt", "ru"): ("opus-pt-ru", ">>rus<<"),
}

SENTENCE = re.compile(r"\S.*?(?:[。！？!?]+|\.+(?=\s|$)|$)")

# Função que traduz: (textos, origem, destino) → textos.
Translate = Callable[[Sequence[str], str, str], list[str]]


def through_english(translate: Translate) -> Translate:
    """A mesma função em dois passos, com o inglês no meio."""

    def run(texts: Sequence[str], source: str, target: str) -> list[str]:
        return translate(translate(texts, source, "en"), "en", target)

    return run


def opus(folder: Path) -> Translate:
    """Modelos OPUS-MT de um par só, carregados quando usados."""
    models: dict[tuple[str, str], Model] = {}

    def run(texts: Sequence[str], source: str, target: str) -> list[str]:
        pair = (source, target)
        if pair not in models:
            name, label = OPUS[pair]
            labels = ((target, label),) if label else ()
            candidate = Candidate(name, "marian", (pair,), labels)
            models[pair] = Model(candidate, folder / name, "cuda", "int8_float16")
        return models[pair].translate(texts, source, target)

    return run


def universal(folder: Path, name: str) -> Translate:
    candidate = next(item for item in CANDIDATES if item.folder == name)
    return Model(candidate, folder / name, "cuda", "int8_float16").translate


def one_by_one(translate: Translate) -> Translate:
    """Traduz uma frase por vez: com duas frases juntas, o OPUS-MT costuma engolir uma."""

    def run(texts: Sequence[str], source: str, target: str) -> list[str]:
        parts = [[part.strip() for part in SENTENCE.findall(text)] for text in texts]
        flat = iter(translate([part for text in parts for part in text], source, target))
        return [" ".join(next(flat) for _ in text) for text in parts]

    return run


def run_route(
    name: str,
    translate: Translate,
    args: argparse.Namespace,
    pairs: Sequence[tuple[str, str]] = PAIRS,
) -> None:
    data: dict[str, Any] = {}
    dialogue = one_by_one(translate) if name.startswith("opus") else translate
    started = time.perf_counter()
    for source, target in pairs:
        data[f"{source}-{target}"] = {
            "flores": translate(flores(args.flores, source), source, target),
            "dialogo": dialogue(DIALOGUE[source], source, target),
        }
    path = args.saida / f"pares.{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path.name, f"{time.perf_counter() - started:.0f} s", flush=True)


def run_llm(args: argparse.Namespace) -> None:
    vars(args).update(dispositivo="pares", camadas=99, contexto=8192)
    with Server(args) as server:

        def ask(texts: Sequence[str], _source: str, target: str) -> list[str]:
            return server.translate(texts, target)

        run_route(f"{args.nome}-direto", ask, args)
        run_route(f"{args.nome}-pivo", through_english(ask), args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelos", type=Path, required=True)
    parser.add_argument("--flores", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--servidor", type=Path, help="llama-server.exe (caminhos com LLM)")
    parser.add_argument("--modelo", type=Path)
    parser.add_argument("--nome", default="llm")
    parser.add_argument("--formato", default="hy")
    parser.add_argument("--paralelo", type=int, default=4)
    args = parser.parse_args()
    if args.servidor:
        run_llm(args)
        return
    from separador.cuda_libs import preload_cuda12_libraries

    preload_cuda12_libraries()
    run_route("opus-direto", opus(args.modelos), args, [pair for pair in PAIRS if pair in OPUS])
    run_route("opus-pivo", through_english(opus(args.modelos)), args)
    for name in ("m2m-1.2b", "madlad-3b"):
        translate = universal(args.modelos, name)
        run_route(f"{name}-direto", translate, args)
        run_route(f"{name}-pivo", through_english(translate), args)


if __name__ == "__main__":
    main()
