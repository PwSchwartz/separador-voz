"""Quem diz cada palavra: junta os trechos de fala com a mesma voz.

O Nemotron acerta quando a pessoa muda, mas às vezes trata como uma só duas vozes parecidas.
Por isso ele só divide a fala em trechos: quem decide quais são da mesma pessoa é a
semelhança entre as vozes (CAM++), com um empurrão da opinião dele.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from separador import config
from separador.engines.diarizers.features import FRAMES_PER_SECOND, FloatArray
from separador.models import Transcript, Word

# Uma palavra dura pelo menos isto na leitura das probabilidades (quadros de 10 ms).
_MIN_WORD_FRAMES = 10
# Ao escolher a pessoa de um trecho curto, quanto vale a opinião do Nemotron.
_AGREEMENT_WEIGHT = 1.5 * config.DIARIZATION_DISAGREEMENT_DISTANCE


@dataclass(frozen=True, slots=True)
class Turn:
    """Palavras seguidas da mesma pessoa (`start` e `end` em segundos)."""

    words: tuple[int, ...]  # posições em Transcript.words
    start: float
    end: float
    label: int  # coluna do Nemotron

    @property
    def duration(self) -> float:
        return self.end - self.start


def word_labels(words: Sequence[Word], probabilities: FloatArray) -> list[int]:
    """A pessoa mais provável (coluna do Nemotron) durante cada palavra."""
    labels: list[int] = []
    for word in words:
        start = int(word.start * FRAMES_PER_SECOND)
        stop = max(start + _MIN_WORD_FRAMES, int(word.end * FRAMES_PER_SECOND))
        frames = probabilities[start:stop]
        labels.append(int(frames.mean(axis=0).argmax()) if len(frames) else 0)
    return labels


def split_turns(transcript: Transcript, labels: Sequence[int]) -> list[Turn]:
    """Divide a fala onde a pessoa muda, ou pode mudar: fim de frase, pausa ou novo segmento."""
    words = transcript.words
    segments = [i for i, segment in enumerate(transcript.segments) for _ in segment.words]
    groups: list[list[int]] = []
    for index, word in enumerate(words):
        previous = index - 1
        continues = (
            index > 0
            and labels[index] == labels[previous]
            and segments[index] == segments[previous]
            and word.start - words[previous].end < config.DIARIZATION_PAUSE_SECONDS
            and not words[previous].text.rstrip().endswith(config.SUBTITLE_SENTENCE_END)
        )
        if continues:
            groups[-1].append(index)
        else:
            groups.append([index])
    return [
        Turn(tuple(group), words[group[0]].start, words[group[-1]].end, labels[group[0]])
        for group in groups
    ]


def group_turns(turns: Sequence[Turn], voices: FloatArray) -> list[int]:
    """Um número por trecho, igual para os da mesma pessoa; `voices[i]` é a voz de turns[i].

    Os trechos longos formam os grupos; os curtos, e os grupos com pouca fala, vão para a
    pessoa de voz mais parecida.
    """
    durations = np.array([turn.duration for turn in turns])
    labels = np.array([turn.label for turn in turns])
    long = np.flatnonzero(durations >= config.DIARIZATION_MIN_TURN_SECONDS)
    if len(long) < 2:
        return [int(label) for label in labels]  # pouca fala para comparar vozes
    differ = labels[long][:, None] != labels[long][None]
    distances = 1 - voices[long] @ voices[long].T
    distances = np.maximum(distances + config.DIARIZATION_DISAGREEMENT_DISTANCE * differ, 0)
    groups = average_linkage(distances, config.DIARIZATION_VOICE_DISTANCE)
    members = {group: long[groups == group] for group in np.unique(groups)}
    speech = {group: float(durations[turn].sum()) for group, turn in members.items()}
    kept = [g for g in members if speech[g] >= config.DIARIZATION_MIN_SPEAKER_SECONDS]
    kept = kept or [max(speech, key=lambda group: speech[group])]
    centers = np.vstack([_center(voices[members[g]], durations[members[g]]) for g in kept])
    opinions = np.vstack(
        [
            np.bincount(labels[members[g]], durations[members[g]], config.NEMOTRON_SPEAKERS)
            / speech[g]
            for g in kept
        ]
    )
    affinity = voices @ centers.T + _AGREEMENT_WEIGHT * opinions[:, labels].T
    result = affinity.argmax(axis=1)
    for position, group in enumerate(kept):
        result[members[group]] = position
    return [int(group) for group in result]


def _center(voices: FloatArray, weights: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Voz média do grupo, em que os trechos mais longos pesam mais."""
    total = (voices * weights[:, None]).sum(axis=0)
    result: npt.NDArray[np.float64] = total / max(float(np.linalg.norm(total)), 1e-9)
    return result


def average_linkage(distances: npt.NDArray[np.float64], limit: float) -> npt.NDArray[np.int64]:
    """Agrupa enquanto a distância média entre dois grupos não passar de `limit`.

    Segue a cadeia de vizinhos mais próximos, que dá o mesmo resultado de juntar sempre o par
    mais próximo, mas em tempo quadrático: vídeos de horas têm milhares de trechos.
    """
    count = len(distances)
    matrix = distances.astype(np.float64)
    np.fill_diagonal(matrix, np.inf)
    sizes = np.ones(count)
    groups = np.arange(count)
    active = np.ones(count, bool)
    chain: list[int] = []
    for _ in range(count - 1):
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        while True:
            current = chain[-1]
            nearest = int(matrix[current].argmin())
            # No empate, volta para o anterior: senão a cadeia poderia andar em círculos.
            if len(chain) > 1 and matrix[current, chain[-2]] <= matrix[current, nearest]:
                break
            chain.append(nearest)
        first, second = chain.pop(), chain.pop()
        if matrix[first, second] <= limit:
            groups[groups == groups[first]] = groups[second]
        total = sizes[first] + sizes[second]
        merged = (sizes[first] * matrix[first] + sizes[second] * matrix[second]) / total
        matrix[second] = matrix[:, second] = merged
        matrix[first] = matrix[:, first] = np.inf
        matrix[second, second] = np.inf
        sizes[second] = total
        active[first] = False
    return groups


def numbered_by_order(groups: Sequence[int]) -> tuple[int, ...]:
    """Renumera a partir de 1, na ordem em que cada pessoa aparece."""
    numbers: dict[int, int] = {}
    return tuple(numbers.setdefault(group, len(numbers) + 1) for group in groups)
