"""Integração das falas por pessoa com os modelos reais (Nemotron e CAM++).

Duas vozes sintetizadas pelo filtro flite do FFmpeg conversam. Na primeira execução os
modelos (cerca de 430 MB) são baixados para MODELS_DIR.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from separador.cancellation import CancelToken
from separador.engines.diarizers.engine import NemotronDiarizer
from separador.engines.model_catalog import CAMPPLUS_SOURCE, NEMOTRON_SOURCE
from separador.media.ffmpeg import find_ffmpeg
from separador.models import Segment, Transcript, Word
from tests.hub_cache import ensure_downloaded

pytestmark = pytest.mark.models

RATE = 48000
PAUSE_SECONDS = 0.4
MALE, FEMALE = "kal", "slt"
TALK = [
    (MALE, "we have to leave the village before the sun goes down"),
    (FEMALE, "the bridge is broken and the river is too deep to cross"),
    (MALE, "then we will walk around the mountain until the morning"),
    (FEMALE, "nobody has ever come back from the other side of the mountain"),
]


@pytest.fixture(scope="module", autouse=True)
def speaker_models() -> None:
    ensure_downloaded(NEMOTRON_SOURCE)
    ensure_downloaded(CAMPPLUS_SOURCE)


def speak(voice: str, text: str, path: Path) -> None:
    subprocess.run(
        [
            str(find_ffmpeg()), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"flite=text='{text}':voice={voice}",
            "-ar", str(RATE), "-ac", "2", str(path),
        ],
        check=True,
    )  # fmt: skip


@pytest.fixture(scope="module")
def conversation(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Transcript]:
    """O áudio da conversa e a transcrição dela, com as palavras repartidas em cada fala."""
    folder = tmp_path_factory.mktemp("falas")
    pieces: list[np.ndarray] = []
    segments: list[Segment] = []
    time = 0.0
    for index, (voice, text) in enumerate(TALK):
        part = folder / f"{index}.wav"
        speak(voice, text, part)
        audio, _ = sf.read(part, dtype="float32")
        pieces += [audio, np.zeros((int(PAUSE_SECONDS * RATE), 2), np.float32)]
        tokens = text.split()
        size = len(audio) / RATE / len(tokens)
        words = tuple(
            Word(token, time + i * size, time + (i + 1) * size, 0.9)
            for i, token in enumerate(tokens)
        )
        segments.append(Segment(text, words[0].start, words[-1].end, words))
        time += len(audio) / RATE + PAUSE_SECONDS
    path = folder / "voz.wav"
    sf.write(path, np.concatenate(pieces), RATE)
    return path, Transcript("en", tuple(segments))


def test_two_voices_are_told_apart(conversation: tuple[Path, Transcript]) -> None:
    path, transcript = conversation
    progress: list[float] = []
    engine = NemotronDiarizer()
    speakers = engine.identify(path, transcript, progress.append, CancelToken())
    engine.release()
    expected = [
        1 if voice == MALE else 2
        for (voice, _), segment in zip(TALK, transcript.segments, strict=True)
        for _ in segment.words
    ]
    assert len(speakers) == len(expected)
    hits = sum(found == wanted for found, wanted in zip(speakers, expected, strict=True))
    assert hits >= 0.95 * len(expected), speakers
    assert set(speakers) == {1, 2}
    assert progress == sorted(progress)
