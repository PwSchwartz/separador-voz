"""Toca os trechos da voz de cada pessoa no painel de falantes.

O PySide6-Essentials não traz o QtMultimedia. Como o aplicativo é para Windows, o som sai pelo
winsound, da biblioteca padrão do Python, sem dependência nova; nos outros sistemas, ouvir os
trechos fica indisponível. Vários trechos (de pessoas juntadas) viram um arquivo só, tocado
sem travar a janela.
"""

import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from separador import config

logger = logging.getLogger(__name__)


class ClipPlayer(Protocol):
    """O que o painel usa para tocar os trechos (os testes trocam por um falso)."""

    @property
    def available(self) -> bool: ...

    def play(self, clips: Sequence[Path]) -> bool:
        """Toca os trechos que existirem, um depois do outro; False se não houver nenhum."""
        ...

    def stop(self) -> None: ...


def join_clips(clips: Sequence[Path], target: Path) -> Path | None:
    """Grava os trechos que existirem num arquivo só, com um silêncio entre eles."""
    pieces: list[np.ndarray] = []
    rate: int | None = None
    for clip in clips:
        try:
            samples, found = sf.read(str(clip), dtype="float32", always_2d=True)
        except (OSError, RuntimeError) as error:  # ausente ou estragado: fica de fora
            logger.warning("Trecho de voz não lido (%s): %s", clip, error)
            continue
        if rate is not None and found != rate:
            continue
        rate = found
        gap = np.zeros((round(config.SPEAKER_CLIP_GAP_SECONDS * found), 1), np.float32)
        pieces += [samples.mean(axis=1, keepdims=True), gap]
    if rate is None:
        return None
    sf.write(str(target), np.concatenate(pieces[:-1]), rate, subtype="PCM_16", format="WAV")
    return target


class SystemClipPlayer:
    """Toca pelo winsound (só no Windows)."""

    def __init__(self) -> None:
        name = f"separador-trechos-{os.getpid()}.wav"
        self._file = Path(tempfile.gettempdir()) / name

    @property
    def available(self) -> bool:
        return sys.platform == "win32"

    def play(self, clips: Sequence[Path]) -> bool:
        if not self.available:
            return False
        self.stop()  # o arquivo anterior pode estar tocando
        joined = join_clips(clips, self._file)
        if joined is None:
            return False
        import winsound

        flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
        winsound.PlaySound(str(joined), flags)
        return True

    def stop(self) -> None:
        if self.available:
            import winsound

            winsound.PlaySound(None, 0)
