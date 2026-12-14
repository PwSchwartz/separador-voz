"""Configuração comum dos testes."""

import pytest

from separador.errors import FFmpegNotFoundError
from separador.media.ffmpeg import find_ffmpeg, find_ffprobe


def ffmpeg_available() -> bool:
    """Indica se ffmpeg e ffprobe estão instalados nesta máquina."""
    try:
        find_ffmpeg()
        find_ffprobe()
    except FFmpegNotFoundError:
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Pula os testes marcados com @pytest.mark.ffmpeg se o FFmpeg não existir."""
    if ffmpeg_available():
        return
    skip = pytest.mark.skip(reason="FFmpeg não encontrado nesta máquina")
    for item in items:
        if "ffmpeg" in item.keywords:
            item.add_marker(skip)
