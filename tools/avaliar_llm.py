"""Avaliação de LLMs locais (GGUF, llama.cpp) como tradutores (passo 3.1, parte 1).

Ferramenta de desenvolvimento: não faz parte do aplicativo nem do instalador.

    uv run python tools/avaliar_llm.py --servidor llama-server.exe --modelo ARQUIVO.gguf \
        --nome hy-mt3-7b --formato hy --flores PASTA --saida PASTA

Sobe o llama-server só em 127.0.0.1, traduz os mesmos textos do avaliar_traducao.py e
grava o JSON que o comando `tabelas` dele sabe ler.
"""

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from avaliar_traducao import (
    BOTH_WAYS,
    SPEED_REPEAT,
    VramPeak,
    flores,
    read_blocks,
    sentences_of,
)

PORT = 8791
URL = f"http://127.0.0.1:{PORT}"
CONTEXT_SENTENCES = 6  # frases anteriores e seguintes enviadas como contexto
LANGUAGE_NAMES = {
    "pt": "Brazilian Portuguese",
    "en": "English",
    "es": "Spanish",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Simplified Chinese",
    "ru": "Russian",
}

PLAIN = (
    "Translate the following text into {target}. Note that you should only output the "
    "translated result without any additional explanation:\n\n{text}"
)
# Formato "Structured Data 2" da ficha do Hy-MT3; os modelos gerais também o entendem.
CONTEXT = (
    "[Background Information]\nMovie or game dialogue, for subtitles. Nearby lines:\n{context}\n\n"
    "Please translate the following text into {target}, taking the provided background "
    "information into consideration. Only output the translated result, without any "
    "additional explanation.\n\n[Source Text]\n{text}"
)


class Server:
    """llama-server em segundo plano, encerrado no fim do bloco `with`."""

    def __init__(self, args: argparse.Namespace) -> None:
        command = [
            str(args.servidor), "-m", str(args.modelo), "--host", "127.0.0.1",
            "--port", str(PORT), "-ngl", str(args.camadas), "-c", str(args.contexto),
            "-np", str(args.paralelo), "--jinja", "--no-webui",
        ]  # fmt: skip
        self.parallel = args.paralelo
        self.extra: dict[str, Any] = {"temperature": 0, "max_tokens": 512}
        if args.formato == "hy":
            self.extra["repeat_penalty"] = 1.05  # recomendado na ficha do modelo
        else:
            self.extra["chat_template_kwargs"] = {"enable_thinking": False}
        log = args.saida / f"{args.nome}.{args.dispositivo}.log"
        self._log = log.open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            command, stdout=self._log, stderr=self._log, creationflags=subprocess.CREATE_NO_WINDOW
        )

    def __enter__(self) -> "Server":
        while True:
            if self._process.poll() is not None:
                raise SystemExit(f"o llama-server fechou: veja {self._log.name}")
            try:
                with urllib.request.urlopen(f"{URL}/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)

    def __exit__(self, *_: object) -> None:
        self._process.terminate()
        self._process.wait()
        self._log.close()

    def ask(self, prompt: str) -> str:
        body = {"messages": [{"role": "user", "content": prompt}], **self.extra}
        request = urllib.request.Request(
            f"{URL}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
        return " ".join(str(answer["choices"][0]["message"]["content"]).split())

    def translate(self, texts: Sequence[str], target: str) -> list[str]:
        name = LANGUAGE_NAMES[target]
        return self._all([PLAIN.format(target=name, text=text) for text in texts])

    def translate_with_context(self, texts: Sequence[str], target: str) -> list[str]:
        prompts = []
        for index, text in enumerate(texts):
            first = max(0, index - CONTEXT_SENTENCES)
            context = "\n".join(texts[first : index + CONTEXT_SENTENCES + 1])
            prompts.append(
                CONTEXT.format(context=context, target=LANGUAGE_NAMES[target], text=text)
            )
        return self._all(prompts)

    def _all(self, prompts: Sequence[str]) -> list[str]:
        with ThreadPoolExecutor(self.parallel) as pool:
            return list(pool.map(self.ask, prompts))


def timed(data: dict[str, Any], key: str, started: float) -> None:
    data[key] = round(time.perf_counter() - started, 2)


def main() -> None:
    film = Path("C:/dev/teste-real")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servidor", type=Path, required=True)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--nome", required=True)
    parser.add_argument("--formato", choices=("hy", "geral"), default="geral")
    parser.add_argument("--dispositivo", default="cuda", help="só rótulo: cuda, vulkan ou cpu")
    parser.add_argument("--camadas", type=int, default=99)
    parser.add_argument("--contexto", type=int, default=8192)
    parser.add_argument("--paralelo", type=int, default=4)
    parser.add_argument("--so-tempo", action="store_true")
    parser.add_argument("--pares", nargs="*", help="pares do FLORES, como en-pt (padrão: todos)")
    parser.add_argument("--flores", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--legenda", type=Path, default=film / "tears_of_steel_720p/legenda.srt")
    parser.add_argument("--oficial-en", type=Path, default=film / "legenda_oficial_en.srt")
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    blocks = read_blocks(args.legenda)
    sentences = [sentence.text for sentence in sentences_of(blocks)]
    data: dict[str, Any] = {"compute": args.modelo.stem}
    vram = VramPeak()
    started = time.perf_counter()
    with Server(args) as server:
        timed(data, "load_seconds", started)
        server.translate(sentences[:4], "pt")  # aquecimento
        started = time.perf_counter()
        data["sentences"] = server.translate(sentences, "pt")
        timed(data, "film_seconds", started)
        started = time.perf_counter()
        data["context"] = server.translate_with_context(sentences, "pt")
        timed(data, "context_seconds", started)
        if not args.so_tempo:
            started = time.perf_counter()
            server.translate(sentences * SPEED_REPEAT, "pt")
            timed(data, "long_seconds", started)
            data["blocks"] = server.translate([block.text for block in blocks], "pt")
            official = [block.text for block in read_blocks(args.oficial_en)]
            data["official"] = server.translate(official, "pt")
            data["flores"] = {
                f"{source}-{target}": server.translate(flores(args.flores, source), target)
                for source, target in BOTH_WAYS
                if not args.pares or f"{source}-{target}" in args.pares
            }
        data["vram_mb"] = vram.close()
    kind = "tempo" if args.so_tempo else "llm"
    output = args.saida / f"{args.nome}.{args.dispositivo}.{kind}.json"
    output.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(output.name, {k: v for k, v in data.items() if isinstance(v, (int, float))}, flush=True)


if __name__ == "__main__":
    main()
