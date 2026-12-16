"""Baixa o llama.cpp (versão fixada, conferida pelo SHA-256) e separa o que o app usa.

uv run python packaging/llama_cpp.py [pasta]
    Deixa o llama-server e as DLLs dele na pasta, que é esvaziada antes. Sem a pasta, usa
    packaging/cache/llama, onde o aplicativo o procura ao rodar do código-fonte. O zip fica
    guardado em packaging/cache.

É a versão Vulkan para Windows x64: roda na GPU com o driver normal da placa e também na CPU.
"""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from fnmatch import fnmatch
from pathlib import Path
from typing import Final

from separador import config

VERSION: Final = "b13335"
ZIP_NAME: Final = f"llama-{VERSION}-bin-win-vulkan-x64.zip"
URL: Final = f"https://github.com/ggml-org/llama.cpp/releases/download/{VERSION}/{ZIP_NAME}"
SHA256: Final = "fa8d292503cb37e6962828649550eeef45418c5ebb31a8503a1fef11199174cf"
# O zip traz ainda outros programas e o acesso a placas pela rede (ggml-rpc), que ficam fora.
# As ggml-cpu-* são a mesma parte para cada geração de processador, escolhida ao abrir.
FILES: Final = (
    *("llama-server.exe", "llama-server-impl.dll", "llama.dll", "llama-common.dll", "mtmd.dll"),
    *("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "ggml-cpu-*.dll", "libomp.dll"),
)


def main(arguments: list[str]) -> int:
    default = config.development_llama_dir()
    folder = Path(arguments[0]) if arguments else default
    archive = downloaded_zip(default.parent)
    names = extract(archive, folder)
    print(f"llama.cpp {VERSION}: {len(names)} arquivos em {folder}")
    return 0


def downloaded_zip(cache: Path) -> Path:
    """O zip em cache ou, se ele não existe ou não confere, baixado de novo."""
    path = cache / ZIP_NAME
    if path.is_file() and sha256_of(path) == SHA256:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parcial")
    print(f"baixando {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    found = sha256_of(partial)
    if found != SHA256:
        partial.unlink()
        raise SystemExit(f"O SHA-256 de {ZIP_NAME} não confere: {found}")
    partial.replace(path)
    return path


def extract(archive: Path, folder: Path) -> list[str]:
    """Extrai só os FILES, sem subpastas; falha se algum deles não estiver no zip."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(archive) as content:
        names = [name for name in content.namelist() if any(fnmatch(name, f) for f in FILES)]
        missing = [f for f in FILES if not any(fnmatch(name, f) for name in names)]
        if missing:
            raise SystemExit(f"O zip do llama.cpp não tem: {', '.join(missing)}")
        for name in names:
            content.extract(name, folder)
    return names


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
