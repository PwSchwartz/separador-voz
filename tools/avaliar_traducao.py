"""Avaliação de modelos de tradução locais com o CTranslate2 (passo 3.1, parte 1).

Ferramenta de desenvolvimento: não faz parte do aplicativo nem do instalador.

    uv run python tools/avaliar_traducao.py medir --modelos PASTA --flores PASTA --saida PASTA
    uv run python tools/avaliar_traducao.py tabelas --saida PASTA

`medir` roda cada modelo num processo próprio (para a VRAM de um não contar no outro) e
grava um JSON por modelo. `tabelas` calcula chrF e BLEU e escreve tudo em Markdown.
"""

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BEAM_SIZE = 4
BATCH_SIZE = 32
SENTENCE_GAP_SECONDS = 2.0  # silêncio que separa frases mesmo sem pontuação
FLORES_SENTENCES = 200
SPEED_REPEAT = 10  # repete a legenda do filme para simular um vídeo mais longo

# Idiomas do SPOKEN_LANGUAGES: código do app → (FLORES/NLLB, M2M-100).
LANGUAGES = {
    "pt": "por_Latn",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "ja": "jpn_Jpan",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "ru": "rus_Cyrl",
}
EVERY = tuple(LANGUAGES)
TO_PT = tuple((source, "pt") for source in EVERY if source != "pt")


@dataclass(frozen=True)
class Candidate:
    """Modelo avaliado: pasta, formato dos códigos de idioma e pares medidos no FLORES."""

    folder: str
    family: str  # "marian", "nllb", "m2m" ou "madlad"
    pairs: tuple[tuple[str, str], ...]
    marian_targets: tuple[tuple[str, str], ...] = ()


BOTH_WAYS = (*TO_PT, ("pt", "en"), ("en", "es"))
CANDIDATES = (
    Candidate("opus-big-en-pt", "marian", (("en", "pt"),), (("pt", ">>pob<<"),)),
    Candidate("opus-en-romance", "marian", (("en", "pt"), ("en", "es")),
              (("pt", ">>pt_br<<"), ("es", ">>es<<"))),
    Candidate("opus-romance-en", "marian", (("pt", "en"),)),
    Candidate("opus-bible-mul-pt", "marian", (*TO_PT, ("pt", "en"), ("en", "es")),
              (("pt", ">>por<<"), ("en", ">>eng<<"), ("es", ">>spa<<"))),
    Candidate("nllb-600m", "nllb", BOTH_WAYS),
    Candidate("nllb-1.3b", "nllb", BOTH_WAYS),
    Candidate("m2m-418m", "m2m", BOTH_WAYS),
    Candidate("m2m-1.2b", "m2m", BOTH_WAYS),
    Candidate("madlad-3b", "madlad", BOTH_WAYS),
)  # fmt: skip


# --- Modelo ------------------------------------------------------------------------------


class Model:
    """Modelo no formato do CTranslate2 com a tokenização feita só pelo sentencepiece."""

    def __init__(self, candidate: Candidate, folder: Path, device: str, compute: str) -> None:
        import ctranslate2
        import sentencepiece

        self.candidate = candidate
        started = time.perf_counter()
        self.translator = ctranslate2.Translator(
            str(folder), device=device, compute_type=compute, intra_threads=0
        )
        self.load_seconds = time.perf_counter() - started
        names = ("source.spm", "target.spm") if candidate.family == "marian" else ("*.model",) * 2
        paths = [next(folder.glob(name)) for name in names]
        self.source, self.target = (
            sentencepiece.SentencePieceProcessor(model_file=str(path)) for path in paths
        )

    def translate(self, texts: Sequence[str], source: str, target: str) -> list[str]:
        tokens = [self._encode(text, source, target) for text in texts]
        prefix = self._prefix(target)
        results = self.translator.translate_batch(
            tokens,
            target_prefix=[[prefix]] * len(tokens) if prefix else None,
            beam_size=BEAM_SIZE,
            max_batch_size=BATCH_SIZE,
            max_decoding_length=256,
        )
        skip = 1 if prefix else 0
        return [str(self.target.decode(result.hypotheses[0][skip:])) for result in results]

    def _encode(self, text: str, source: str, target: str) -> list[str]:
        family = self.candidate.family
        if family == "madlad":
            return [*self.source.encode(f"<2{target}> {text}", out_type=str), "</s>"]
        pieces = self.source.encode(text, out_type=str)
        first = {
            "marian": dict(self.candidate.marian_targets).get(target),
            "nllb": LANGUAGES[source],
            "m2m": f"__{source}__",
        }[family]
        return [*([first] if first else []), *pieces, "</s>"]

    def _prefix(self, target: str) -> str | None:
        if self.candidate.family == "nllb":
            return LANGUAGES[target]
        return f"__{target}__" if self.candidate.family == "m2m" else None


# --- Textos ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    start: float
    end: float
    text: str


_TIMING = re.compile(r"([\d:,]+)\s*-{1,2}>\s*([\d:,]+)")  # o gabarito usa "->"


def _seconds(text: str) -> float:
    hours, minutes, seconds = text.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def read_blocks(path: Path) -> list[Block]:
    blocks = []
    for raw in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        lines = raw.splitlines()
        match = _TIMING.search(lines[1])
        assert match is not None, lines
        text = " ".join(" ".join(lines[2:]).split())
        blocks.append(Block(_seconds(match[1]), _seconds(match[2]), text))
    return blocks


@dataclass(frozen=True)
class Sentence:
    """Frase completa e os blocos (a partir de 1) com quantas palavras ela tem em cada um."""

    text: str
    parts: tuple[tuple[int, int], ...]


def sentences_of(blocks: Sequence[Block]) -> list[Sentence]:
    """Junta os blocos e separa nas pontuações finais e nos silêncios longos."""
    result: list[Sentence] = []
    words: list[tuple[int, str]] = []

    def close() -> None:
        if words:
            numbers = [number for number, _ in words]
            parts = tuple((number, numbers.count(number)) for number in dict.fromkeys(numbers))
            result.append(Sentence(" ".join(word for _, word in words), parts))
            words.clear()

    for number, block in enumerate(blocks, start=1):
        if number > 1 and block.start - blocks[number - 2].end > SENTENCE_GAP_SECONDS:
            close()
        for word in block.text.split():
            words.append((number, word))
            if word.endswith((".", "?", "!", "…")):
                close()
    close()
    return result


# Trechos do filme: (blocos da nossa legenda, blocos da oficial). Feito à mão, porque as
# duas legendas dividem as falas de jeitos diferentes. Ficam de fora as falas que só uma tem.
SEGMENTS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((2,), (1, 2)), ((3,), (3,)), ((4,), (4,)), ((5,), (5,)), ((6, 7), (6, 7, 8)),
    ((8, 9), (9,)), ((10,), (10,)), ((11,), (11,)), ((12,), (12,)), ((13,), (13,)),
    ((14,), (14,)), ((15,), (15,)), ((16,), (16,)), ((17,), (17, 18)), ((18,), (19,)),
    ((19, 20), (20,)), ((21,), (23, 24, 25)), ((22,), (26,)), ((23,), (28,)), ((24,), (29,)),
    ((25,), (30,)), ((26, 27), (31,)), ((28,), (32,)), ((29,), (34,)), ((30,), (35,)),
    ((31, 32), (36,)), ((33,), (37,)), ((34,), (38,)), ((35, 36), (39, 40)), ((37,), (41,)),
    ((38, 39), (42, 43)), ((40,), (44,)), ((41,), (45, 46)), ((42,), (47,)), ((43,), (48,)),
    ((44,), (49,)), ((45,), (55,)), ((46,), (56, 57)), ((47,), (58,)), ((48,), (59,)),
    ((49,), (61,)), ((50,), (62,)), ((51,), (63,)), ((52,), (65,)), ((53,), (69, 70)),
    ((54,), (71,)), ((55,), (75,)), ((56,), (76,)),
)  # fmt: skip
CAPTION = re.compile(r'^"[^"]*" ')  # letreiro "Quarenta anos mais tarde", que não é fala


def reference_segments(official: Sequence[Block]) -> list[str]:
    return [
        " ".join(CAPTION.sub("", official[number - 1].text) for number in numbers)
        for _, numbers in SEGMENTS
    ]


def flores(folder: Path, language: str) -> list[str]:
    path = next(folder.rglob(f"devtest/{LANGUAGES[language]}.devtest"))
    return path.read_text(encoding="utf-8").splitlines()[:FLORES_SENTENCES]


# --- Medição -----------------------------------------------------------------------------


class VramPeak:
    """Maior uso de VRAM (MB) visto no nvidia-smi, descontado o de antes."""

    def __init__(self) -> None:
        self._base = self._read()
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    @staticmethod
    def _read() -> int:
        command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.run(command, capture_output=True, text=True).stdout.split()[0])

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read() - self._base)
            self._stop.wait(0.05)

    def close(self) -> int:
        self._stop.set()
        self._thread.join()
        return self.peak


def measure_one(args: argparse.Namespace) -> None:
    """Mede um modelo num dispositivo; a qualidade só é medida na GPU."""
    from separador.cuda_libs import preload_cuda12_libraries

    candidate = next(item for item in CANDIDATES if item.folder == args.modelo)
    folder = args.modelos / candidate.folder
    on_gpu = args.dispositivo == "cuda"
    if on_gpu:
        preload_cuda12_libraries()
    vram = VramPeak() if on_gpu else None
    model = Model(candidate, folder, args.dispositivo, args.tipo)
    data: dict[str, Any] = {"load_seconds": model.load_seconds, "compute": args.tipo}
    blocks = read_blocks(args.legenda)
    if ("en", "pt") in candidate.pairs:
        sentences = [sentence.text for sentence in sentences_of(blocks)]
        model.translate(sentences[:4], "en", "pt")  # aquecimento
        started = time.perf_counter()
        data["sentences"] = model.translate(sentences, "en", "pt")
        data["film_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        model.translate(sentences * SPEED_REPEAT, "en", "pt")
        data["long_seconds"] = time.perf_counter() - started
        if on_gpu:
            data["blocks"] = model.translate([block.text for block in blocks], "en", "pt")
            official = [block.text for block in read_blocks(args.oficial_en)]
            data["official"] = model.translate(official, "en", "pt")
    if on_gpu:
        data["flores"] = {
            f"{source}-{target}": model.translate(flores(args.flores, source), source, target)
            for source, target in candidate.pairs
        }
    if vram is not None:
        data["vram_mb"] = vram.close()
    output = args.saida / f"{candidate.folder}.{args.dispositivo}.{args.tipo}.json"
    output.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(output.name, {k: v for k, v in data.items() if isinstance(v, (int, float))}, flush=True)


def measure(args: argparse.Namespace) -> None:
    args.saida.mkdir(parents=True, exist_ok=True)
    if args.modelo:
        measure_one(args)
        return
    for candidate in CANDIDATES:
        if not (args.modelos / candidate.folder / "model.bin").is_file():
            print(f"{candidate.folder}: não encontrado", flush=True)
            continue
        for device, compute in (("cuda", "int8_float16"), ("cpu", "int8")):
            options = ["--modelo", candidate.folder, "--dispositivo", device, "--tipo", compute]
            subprocess.run([sys.executable, *sys.argv, *options], check=False)


# --- Tabelas -----------------------------------------------------------------------------


def scores(hypotheses: Sequence[str], references: Sequence[str], target: str) -> tuple[float, ...]:
    """(chrF, BLEU); no FLORES, o 13a serve para os destinos medidos (pt, en, es)."""
    import sacrebleu

    chrf = sacrebleu.corpus_chrf(list(hypotheses), [list(references)]).score
    bleu = sacrebleu.corpus_bleu(list(hypotheses), [list(references)]).score
    return chrf, bleu


def film_segments(data: dict[str, Any], blocks: Sequence[Block], key: str) -> list[str]:
    """Tradução de cada trecho de SEGMENTS; `key` diz se veio por bloco, frase ou contexto."""
    if key == "blocks":
        return [" ".join(data["blocks"][n - 1] for n in ours) for ours, _ in SEGMENTS]
    result = []
    pairs = list(zip(sentences_of(blocks), data[key], strict=True))
    for ours, _ in SEGMENTS:
        result.append(" ".join(text for sentence, text in pairs if sentence.parts[0][0] in ours))
    return result


def cell(hypotheses: Sequence[str], references: Sequence[str], target: str) -> str:
    chrf, bleu = scores(hypotheses, references, target)
    return f"{chrf:.1f} / {bleu:.1f}"


def load_results(folder: Path) -> dict[str, dict[str, Any]]:
    """Resultados de qualidade, na ordem de CANDIDATES e depois os LLMs."""
    paths = [folder / f"{item.folder}.cuda.int8_float16.json" for item in CANDIDATES]
    paths += sorted(folder.glob("*.llm.json"))
    return {
        path.name.split(".cuda.")[0].split(".vulkan.")[0]: json.loads(
            path.read_text(encoding="utf-8")
        )
        for path in paths
        if path.is_file()
    }


def tables(args: argparse.Namespace) -> None:
    blocks = read_blocks(args.legenda)
    official_pt = [block.text for block in read_blocks(args.oficial_pt)]
    references = reference_segments(read_blocks(args.oficial_pt))
    results = load_results(args.saida)
    film = {name: data for name, data in results.items() if "sentences" in data}
    print("## Filme (chrF / BLEU)\n")
    print(
        "| Modelo | Por bloco | Por frase | Com contexto | Inglês oficial |\n|---|---|---|---|---|"
    )
    for name, data in film.items():
        cells = [
            cell(film_segments(data, blocks, key), references, "pt") if key in data else "—"
            for key in ("blocks", "sentences", "context")
        ]
        cells.append(cell(data["official"], official_pt, "pt"))
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\n## FLORES (chrF / BLEU)\n")
    pairs = [f"{source}-{target}" for source, target in BOTH_WAYS]
    print("| Modelo | " + " | ".join(pairs) + " |\n|---" + "|---" * len(pairs) + "|")
    for name, data in results.items():
        cells = []
        for pair in pairs:
            target = pair.split("-")[1]
            texts = data["flores"].get(pair)
            cells.append(cell(texts, flores(args.flores, target), target) if texts else "—")
        print(f"| {name} | " + " | ".join(cells) + " |")
    distant = ("ja", "ko", "zh", "ru")
    pairs = [*(f"{code}-pt" for code in distant), *(f"pt-{code}" for code in distant)]
    print("\n## Pares distantes no FLORES (chrF)\n")
    print("| Caminho | " + " | ".join(pairs) + " |\n|---" + "|---" * len(pairs) + "|")
    for path in sorted(args.saida.glob("pares.*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for pair in pairs:
            target = pair.split("-")[1]
            texts = data[pair]["flores"] if pair in data else None
            score = scores(texts, flores(args.flores, target), target)[0] if texts else 0.0
            cells.append(f"{score:.1f}" if texts else "—")
        print(f"| {path.name[6:-5]} | " + " | ".join(cells) + " |")
    print("\n## Trechos do filme, por frase")
    for index, (ours, _) in enumerate(SEGMENTS):
        print(f"\n[{index}] EN: " + " ".join(blocks[n - 1].text for n in ours))
        print(f"    GABARITO: {references[index]}")
        for name, data in film.items():
            print(f"    {name}: {film_segments(data, blocks, 'sentences')[index]}")
            if "context" in data:
                print(f"    {name} (contexto): {film_segments(data, blocks, 'context')[index]}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    film = Path("C:/dev/teste-real")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=("medir", "tabelas"))
    parser.add_argument("--modelos", type=Path)
    parser.add_argument("--flores", type=Path)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--legenda", type=Path, default=film / "tears_of_steel_720p/legenda.srt")
    parser.add_argument("--oficial-en", type=Path, default=film / "legenda_oficial_en.srt")
    parser.add_argument("--oficial-pt", type=Path, default=film / "legenda_oficial_ptbr.srt")
    parser.add_argument("--modelo")
    parser.add_argument("--dispositivo", default="cuda")
    parser.add_argument("--tipo", default="int8_float16")
    args = parser.parse_args()
    measure(args) if args.acao == "medir" else tables(args)


if __name__ == "__main__":
    main()
