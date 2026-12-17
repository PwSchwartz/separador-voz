"""Espectrogramas (em escala mel, logarítmicos) que os modelos de voz recebem.

Cada modelo foi treinado com uma receita própria; as duas estão aqui só com numpy, para não
trazer uma biblioteca inteira ao instalador. O áudio é mono, em DIARIZATION_SAMPLE_RATE.
"""

import math
from functools import cache

import numpy as np
import numpy.typing as npt

from separador import config

FloatArray = npt.NDArray[np.float32]

HOP: int = config.DIARIZATION_SAMPLE_RATE // 100  # 10 ms entre quadros
FRAMES_PER_SECOND: int = config.DIARIZATION_SAMPLE_RATE // HOP
_WINDOW = config.DIARIZATION_SAMPLE_RATE // 40  # 25 ms
_FFT = 512
_PREEMPHASIS = 0.97
_FREQUENCIES = np.linspace(0, config.DIARIZATION_SAMPLE_RATE / 2, _FFT // 2 + 1)


def frame_count(samples: int) -> int:
    """Quadros de 10 ms que cabem no áudio."""
    return samples // HOP


# --- Nemotron (NeMo) ---------------------------------------------------------------------

_NEMOTRON_BANDS = 128
_NEMOTRON_FLOOR = 2.0**-24


def nemotron_features(audio: FloatArray, start: int, stop: int) -> FloatArray:
    """Quadros de `start` a `stop` (sem incluí-lo), no formato do Nemotron.

    Calculados aos poucos: os de uma gravação de horas ocupariam centenas de MB.
    """
    begin = start * HOP - _FFT // 2
    end = (stop - 1) * HOP + _FFT // 2
    samples = _emphasized(audio, max(begin, 0), min(end, len(audio)))
    padded = np.pad(samples, (max(-begin, 0), max(end - len(audio), 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, _FFT)[::HOP]
    spectrum = np.abs(np.fft.rfft(frames * _centered_hann(), axis=1)) ** 2
    result: FloatArray = np.log(spectrum.astype(np.float32) @ _slaney_filters() + _NEMOTRON_FLOOR)
    return result


def _emphasized(audio: FloatArray, start: int, stop: int) -> FloatArray:
    """Amostras de `start` a `stop` menos 97% da anterior (realça os agudos)."""
    previous = audio[max(start - 1, 0) : stop - 1]
    if start == 0:
        previous = np.concatenate([np.zeros(1, np.float32), previous])
    result: FloatArray = audio[start:stop] - np.float32(_PREEMPHASIS) * previous
    return result


@cache
def _centered_hann() -> FloatArray:
    window = np.zeros(_FFT, np.float32)
    margin = (_FFT - _WINDOW) // 2
    window[margin : margin + _WINDOW] = np.hanning(_WINDOW)
    return window


@cache
def _slaney_filters() -> FloatArray:
    """Filtros na escala mel de Slaney: linear até 1 kHz e logarítmica acima; área constante."""
    step = math.log(6.4) / 27
    top = 15 + math.log(config.DIARIZATION_SAMPLE_RATE / 2 / 1000) / step
    mels = np.linspace(0, top, _NEMOTRON_BANDS + 2)
    edges = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(step * (mels - 15)))
    filters = _triangles(_FREQUENCIES, edges) * 2 / (edges[2:] - edges[:-2])
    result: FloatArray = filters.astype(np.float32)
    return result


def _triangles(points: npt.NDArray[np.float64], edges: npt.NDArray[np.float64]) -> FloatArray:
    """Um triângulo por coluna, de edges[i] a edges[i+2] com pico em edges[i+1]."""
    rising = (points[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - points[:, None]) / (edges[2:] - edges[1:-1])
    result: FloatArray = np.maximum(0, np.minimum(rising, falling))
    return result


# --- CAM++ (Kaldi) -----------------------------------------------------------------------

_CAMPPLUS_BANDS = 80
_CAMPPLUS_LOWEST_HZ = 20
_CAMPPLUS_HIGHEST_HZ = config.DIARIZATION_SAMPLE_RATE / 2 - 400
_CAMPPLUS_FLOOR = np.finfo(np.float32).eps


def campplus_features(audio: FloatArray) -> FloatArray:
    """Todos os quadros do áudio no formato do CAM++, com a média de cada faixa removida."""
    count = (len(audio) + HOP // 2) // HOP
    starts = np.arange(count) * HOP + (HOP - _WINDOW) // 2
    positions = starts[:, None] + np.arange(_WINDOW)
    frames = audio[_mirrored(positions, len(audio))].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    emphasized = frames - _PREEMPHASIS * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    spectrum = np.abs(np.fft.rfft(emphasized * _povey_window(), _FFT, axis=1)) ** 2
    features = np.log(np.maximum(spectrum @ _kaldi_filters(), _CAMPPLUS_FLOOR))
    result: FloatArray = (features - features.mean(axis=0)).astype(np.float32)
    return result


def _mirrored(positions: npt.NDArray[np.int64], size: int) -> npt.NDArray[np.int64]:
    """Posições fora do áudio voltam espelhadas na borda."""
    wrapped = positions % (2 * size)
    result: npt.NDArray[np.int64] = np.where(wrapped < size, wrapped, 2 * size - 1 - wrapped)
    return result


@cache
def _povey_window() -> npt.NDArray[np.float64]:
    result: npt.NDArray[np.float64] = np.hanning(_WINDOW) ** 0.85
    return result


@cache
def _kaldi_filters() -> FloatArray:
    """Filtros triangulares na escala mel, e não em Hz, como no Kaldi."""
    limits = _kaldi_mel(np.array([_CAMPPLUS_LOWEST_HZ, _CAMPPLUS_HIGHEST_HZ], np.float64))
    edges = np.linspace(limits[0], limits[1], _CAMPPLUS_BANDS + 2)
    return _triangles(_kaldi_mel(_FREQUENCIES), edges)


def _kaldi_mel(hertz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    result: npt.NDArray[np.float64] = 1127 * np.log(1 + hertz / 700)
    return result
