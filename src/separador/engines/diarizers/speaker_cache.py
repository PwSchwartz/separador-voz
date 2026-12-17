"""Memória do Nemotron entre os trechos do áudio: quem já falou e com que voz.

O modelo ouve um trecho por vez. Para dar o mesmo número à mesma pessoa, ele recebe antes do
trecho uma fila com os passos recentes e uma amostra dos passos antigos em que cada voz
aparece sozinha e com mais certeza. É o "arrival-order speaker cache" (AOSC) do Sortformer;
os valores são os da configuração do modelo.
"""

import math

import numpy as np
import numpy.typing as npt

from separador import config

FloatArray = npt.NDArray[np.float32]

_SPEAKERS = config.NEMOTRON_SPEAKERS
_SIZE = config.NEMOTRON_CACHE_STEPS
# Passos de silêncio guardados para cada pessoa, que separam as amostras.
_SILENCE_STEPS = 1
_PER_SPEAKER = _SIZE // _SPEAKERS - _SILENCE_STEPS
_MIN_CONFIDENT_STEPS = math.floor(_PER_SPEAKER * 0.5)
# Reforços que garantem passos de todas as pessoas: (quantos passos, bônus).
_BOOSTS = (
    (math.floor(_PER_SPEAKER * 0.75), 2 * math.log(2)),
    (math.floor(_PER_SPEAKER * 1.5), math.log(2)),
)
_RECENT_BONUS = 0.05
_PROBABILITY_FLOOR = 0.25


class SpeakerCache:
    """Passos já ouvidos (`embeddings`), na ordem em que o modelo os espera."""

    def __init__(self) -> None:
        self._kept = np.zeros((0, config.NEMOTRON_EMBEDDING_SIZE), np.float32)
        self._recent = self._kept
        # Probabilidades dos passos guardados; até a primeira compressão, valem as do último
        # trecho, que o modelo recalcula com mais contexto.
        self._kept_probabilities = np.zeros((0, _SPEAKERS), np.float32)
        self._compressed = False

    @property
    def embeddings(self) -> FloatArray:
        return np.vstack([self._kept, self._recent])

    def update(
        self, embeddings: FloatArray, probabilities: FloatArray, silence: FloatArray
    ) -> None:
        """Acrescenta os passos de um trecho.

        `probabilities` traz, para cada passo, a chance de cada pessoa estar falando: primeiro
        os que estavam em `embeddings` da memória e depois os do trecho. `silence` é como o
        modelo representa um passo de silêncio.
        """
        recent = np.vstack([self._recent, embeddings])
        overflow = len(recent) - config.NEMOTRON_RECENT_STEPS
        if overflow <= 0:
            self._recent = recent
            return
        leaving = min(max(config.NEMOTRON_UPDATE_STEPS, overflow), len(recent))
        known = len(self._kept)
        before = self._kept_probabilities if self._compressed else probabilities[:known]
        after = probabilities[known : known + leaving]
        self._kept_probabilities = np.vstack([before, after])
        self._kept = np.vstack([self._kept, recent[:leaving]])
        self._recent = recent[leaving:]
        if len(self._kept) > _SIZE:
            self._compress(silence)

    def _compress(self, silence: FloatArray) -> None:
        """Fica só com os passos que melhor representam cada voz."""
        chosen = best_steps(self._kept_probabilities)
        silent = np.zeros((1, _SPEAKERS), np.float32)
        self._kept = np.vstack([self._kept, silence[None]])[chosen]
        self._kept_probabilities = np.vstack([self._kept_probabilities, silent])[chosen]
        self._compressed = True


def best_steps(probabilities: FloatArray) -> npt.NDArray[np.int64]:
    """Os NEMOTRON_CACHE_STEPS passos a guardar, agrupados por pessoa.

    O número igual ao de passos recebidos quer dizer "um passo de silêncio".
    """
    count = len(probabilities)
    scores = _scores(probabilities)
    for size, bonus in _BOOSTS:
        _boost_best(scores, min(size, count), bonus)
    scores = np.vstack([scores, np.full((_SILENCE_STEPS, _SPEAKERS), np.inf, scores.dtype)])
    by_speaker = scores.T.reshape(-1)
    best = np.argpartition(-by_speaker, _SIZE - 1)[:_SIZE]
    useless = len(by_speaker)  # sem passos suficientes, sobram lugares: silêncio, no fim
    best = np.sort(np.where(np.isneginf(by_speaker[best]), useless, best))
    steps: npt.NDArray[np.int64] = np.where(
        best == useless, count, np.minimum(best % len(scores), count)
    )
    return steps


def _scores(probabilities: FloatArray) -> FloatArray:
    """Nota de cada passo para cada pessoa: alta se ela fala com certeza, e sozinha."""
    speaking = np.log(np.maximum(probabilities, _PROBABILITY_FLOOR))
    quiet = np.log(np.maximum(1 - probabilities, _PROBABILITY_FLOOR))
    scores: FloatArray = speaking - quiet + quiet.sum(axis=1, keepdims=True) - math.log(0.5)
    active = probabilities > 0.5
    scores[~active] = -np.inf
    confident = scores > 0
    enough = confident.sum(axis=0, keepdims=True) >= _MIN_CONFIDENT_STEPS
    scores[~confident & active & enough] = -np.inf
    scores[_SIZE:] += _RECENT_BONUS
    return scores


def _boost_best(scores: FloatArray, size: int, bonus: float) -> None:
    """Soma o bônus aos `size` melhores passos de cada pessoa."""
    best = np.argpartition(-scores, size - 1, axis=0)[:size]
    np.put_along_axis(scores, best, np.take_along_axis(scores, best, axis=0) + bonus, axis=0)
