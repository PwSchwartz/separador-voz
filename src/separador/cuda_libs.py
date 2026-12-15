"""Bibliotecas CUDA 12 exigidas pelo CTranslate2 (faster-whisper) no Windows.

O CTranslate2 4.x foi compilado para CUDA 12 e procura cublas64_12.dll com um
LoadLibrary simples, que não enxerga as pastas registradas com
os.add_dll_directory. O PyTorch do projeto usa CUDA 13 (cublas64_13.dll), que
não serve. A wheel nvidia-cublas-cu12 traz as DLLs certas: aqui elas são
carregadas pelo caminho completo, e o Windows reaproveita a DLL já carregada
quando o CTranslate2 a pede pelo nome. As duas versões de CUDA convivem no mesmo
processo porque os nomes das DLLs são diferentes.

O cuDNN não é necessário: o CTranslate2 traz o próprio cudnn64_9.dll. Com isso
o .exe da v2 funciona sem o CUDA Toolkit instalado (basta o driver da NVIDIA).
"""

import ctypes
import functools
import importlib.util
import logging
import os
import sys
from pathlib import Path

from separador import config
from separador.errors import HardwareError

logger = logging.getLogger(__name__)

_MISSING_MESSAGE = (
    "As bibliotecas de GPU do aplicativo não foram encontradas. "
    "Reinstale o aplicativo ou escolha a CPU."
)


@functools.cache
def preload_cuda12_libraries() -> None:
    """Carrega o cuBLAS 12 (uma vez por processo); fora do Windows não faz nada.

    Lança HardwareError se as DLLs estiverem ausentes ou não puderem ser carregadas.
    """
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    if platform != "win32":
        return
    bin_dir = package_bin_dir(config.CUBLAS12_PACKAGE)
    if bin_dir is None:
        raise HardwareError(_MISSING_MESSAGE, detail=f"pacote {config.CUBLAS12_PACKAGE} ausente")
    os.add_dll_directory(str(bin_dir))
    for name in config.CUBLAS12_DLLS:
        _load_dll(bin_dir / name)
    logger.info("Bibliotecas CUDA 12 carregadas de %s", bin_dir)


def package_bin_dir(package: str) -> Path | None:
    """Pasta bin de um pacote nvidia-* (instalado ou empacotado), ou None se não existir."""
    if getattr(sys, "frozen", False):
        return bundled_bin_dir(package)
    try:
        spec = importlib.util.find_spec(package)
    except ModuleNotFoundError:
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    bin_dir = Path(next(iter(spec.submodule_search_locations))) / "bin"
    return bin_dir if bin_dir.is_dir() else None


def bundled_bin_dir(package: str) -> Path | None:
    """Pasta bin do pacote no app empacotado pelo PyInstaller.

    O packaging/separador.spec copia as DLLs para o mesmo caminho relativo da wheel
    (nvidia/cublas/bin) dentro da pasta de bibliotecas do app (sys._MEIPASS).
    """
    base = getattr(sys, "_MEIPASS", None)
    if base is None:
        return None
    bin_dir = Path(base).joinpath(*package.split("."), "bin")
    return bin_dir if bin_dir.is_dir() else None


def _load_dll(path: Path) -> None:
    try:
        ctypes.WinDLL(str(path))
    except OSError as exc:
        raise HardwareError(_MISSING_MESSAGE, detail=f"{path.name}: {exc}") from exc
