"""O áudio que está sendo transcrito, para conferir trechos dele depois da primeira passada."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt

from separador import config

FloatArray = npt.NDArray[np.float32]
AudioReader = Callable[[Path], FloatArray]

_RATE = 16000  # o que o Whisper e o detector de voz recebem
_FRAME = 512  # amostras por resposta do detector
# O detector lembra do que ouviu: começa um pouco antes do intervalo que interessa.
_CONTEXT_SECONDS = 3.0


def read_audio(path: Path) -> FloatArray:
    """O áudio inteiro em mono, na taxa do Whisper."""
    from faster_whisper.audio import decode_audio

    audio: FloatArray = decode_audio(str(path), sampling_rate=_RATE)
    return audio


class Recording:
    """Trechos do áudio e a voz que há neles; o arquivo só é lido na primeira consulta."""

    def __init__(self, path: Path, reader: AudioReader = read_audio) -> None:
        self._path = path
        self._reader = reader
        self._audio: FloatArray | None = None

    def piece(self, start: float, end: float) -> FloatArray:
        """As amostras do intervalo (em segundos), até onde o áudio vai."""
        return self._samples()[max(0, int(start * _RATE)) : max(0, int(end * _RATE))]

    def voice_share(self, start: float, end: float) -> float:
        """Parte do intervalo, de 0 a 1, em que o detector do faster-whisper ouve voz."""
        from faster_whisper.vad import get_vad_model

        first = max(0, int((start - _CONTEXT_SECONDS) * _RATE) // _FRAME)
        begin = int(start * _RATE) // _FRAME
        last = max(begin + 1, int(np.ceil(end * _RATE / _FRAME)))
        piece = self._samples()[first * _FRAME : last * _FRAME]
        padded = np.pad(piece, (0, (last - first) * _FRAME - len(piece)))
        chances = np.asarray(get_vad_model()(padded)).ravel()[begin - first :]
        return float((chances >= config.WHISPER_VOICE_THRESHOLD).mean())

    def _samples(self) -> FloatArray:
        if self._audio is None:
            self._audio = self._reader(self._path)
        return self._audio
