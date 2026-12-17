"""O áudio consultado depois da primeira passada (o detector de voz é o real, do faster-whisper)."""

from pathlib import Path

import numpy as np

from separador.engines.transcribers.recording import FloatArray, Recording


def test_audio_is_read_once_and_only_when_needed() -> None:
    read: list[Path] = []

    def reader(path: Path) -> FloatArray:
        read.append(path)
        return np.arange(32000, dtype=np.float32)

    recording = Recording(Path("voz.wav"), reader)
    assert read == []
    assert recording.piece(0.5, 1.0)[0] == 8000
    assert len(recording.piece(-1.0, 0.5)) == 8000
    assert len(recording.piece(1.5, 9.0)) == 8000  # até onde o áudio vai
    assert read == [Path("voz.wav")]


def test_there_is_no_voice_in_silence() -> None:
    recording = Recording(Path("voz.wav"), lambda path: np.zeros(5 * 16000, np.float32))
    assert recording.voice_share(4.0, 4.5) == 0.0
    assert recording.voice_share(4.9, 6.0) == 0.0  # passa do fim do áudio
    assert recording.voice_share(1.0, 1.0) == 0.0  # palavra sem duração
