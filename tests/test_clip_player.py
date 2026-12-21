"""Junção dos trechos de voz para o tocador (sem tocar nenhum som nos testes)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from separador import config
from separador.gui.clip_player import SystemClipPlayer, join_clips

RATE = 16000


def clip(path: Path, seconds: float, value: float, rate: int = RATE) -> Path:
    sf.write(str(path), np.full(round(seconds * rate), value, np.float32), rate)
    return path


def test_clips_are_joined_with_a_gap(tmp_path: Path) -> None:
    first = clip(tmp_path / "pessoa_1.wav", 1.0, 0.25)
    second = clip(tmp_path / "pessoa_3.wav", 0.5, -0.5)
    joined = join_clips([first, tmp_path / "pessoa_9.wav", second], tmp_path / "juntos.wav")
    assert joined == tmp_path / "juntos.wav"
    samples, rate = sf.read(str(joined), dtype="float32")
    assert rate == RATE
    gap = round(config.SPEAKER_CLIP_GAP_SECONDS * RATE)
    assert len(samples) == RATE + gap + RATE // 2
    assert samples[0] == pytest.approx(0.25, abs=1e-3)
    assert samples[-1] == pytest.approx(-0.5, abs=1e-3)
    assert not samples[RATE : RATE + gap].any()


def test_nothing_to_join(tmp_path: Path) -> None:
    broken = tmp_path / "pessoa_2.wav"
    broken.write_bytes(b"RIFF")
    assert join_clips([tmp_path / "nenhum.wav", broken], tmp_path / "juntos.wav") is None
    assert not (tmp_path / "juntos.wav").exists()


def test_clip_with_another_rate_is_left_out(tmp_path: Path) -> None:
    first = clip(tmp_path / "a.wav", 0.5, 0.1)
    other = clip(tmp_path / "b.wav", 0.5, 0.1, rate=44100)
    joined = join_clips([first, other], tmp_path / "juntos.wav")
    assert joined is not None
    assert len(sf.read(str(joined))[0]) == RATE // 2


def test_player_is_available_only_on_windows(tmp_path: Path) -> None:
    player = SystemClipPlayer()
    assert player.available is (sys.platform == "win32")
    assert player.play([tmp_path / "nenhum.wav"]) is False
