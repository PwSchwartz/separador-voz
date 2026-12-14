"""Configuração comum dos testes."""

import os
import shutil
from collections.abc import Callable

import pytest

from separador.errors import FFmpegNotFoundError
from separador.media.ffmpeg import find_ffmpeg, find_ffprobe

# Testes de interface sem abrir janelas (precisa valer antes de criar a QApplication).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def ffmpeg_available() -> bool:
    """Indica se ffmpeg e ffprobe estão instalados nesta máquina."""
    try:
        find_ffmpeg()
        find_ffprobe()
    except FFmpegNotFoundError:
        return False
    return True


def nvidia_smi_available() -> bool:
    """Indica se o nvidia-smi (driver da NVIDIA) está instalado."""
    return shutil.which("nvidia-smi") is not None


# Marcador → (verificação de disponibilidade, motivo exibido quando o teste é pulado).
REQUIREMENTS: dict[str, tuple[Callable[[], bool], str]] = {
    "ffmpeg": (ffmpeg_available, "FFmpeg não encontrado nesta máquina"),
    "gpu": (nvidia_smi_available, "nvidia-smi não encontrado nesta máquina"),
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Pula os testes cujo marcador exige algo que não está instalado."""
    for marker, (is_available, reason) in REQUIREMENTS.items():
        marked = [item for item in items if marker in item.keywords]
        if marked and not is_available():
            for item in marked:
                item.add_marker(pytest.mark.skip(reason=reason))
