"""Testes das configurações e constantes."""

import sys
from pathlib import Path

import pytest

from separador import config
from separador.models import Precision


def test_every_precision_has_model_and_vram() -> None:
    assert set(config.WHISPER_MODELS) == set(Precision)
    assert set(config.MIN_VRAM_GB) == set(Precision)


def test_constants() -> None:
    assert config.SAMPLE_RATE == 48000
    assert config.DEMUCS_MODEL == "htdemucs"
    assert config.WHISPER_MODELS[Precision.MAX] == "large-v3"
    assert config.OUTPUT_VOICE == "voz.wav"
    assert config.OUTPUT_BACKGROUND == "fundo.wav"
    assert config.OUTPUT_SUBTITLES == "legenda.srt"
    assert config.SRT_ENCODING == "utf-8-sig"  # UTF-8 com BOM
    assert config.SRT_NEWLINE == "\r\n"
    assert config.SRT_READ_ENCODING == "utf-8-sig"  # aceita com ou sem BOM
    assert all(ext.startswith(".") for ext in config.SUPPORTED_VIDEO_EXTENSIONS)


@pytest.mark.parametrize(
    ("language", "expected"), [("en", "legenda.en.srt"), ("pt-BR", "legenda.pt-BR.srt")]
)
def test_translated_subtitles_filename(language: str, expected: str) -> None:
    assert config.translated_subtitles_filename(language) == expected


def test_app_data_dir_windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.app_data_dir() == tmp_path / config.APP_NAME


def test_app_data_dir_windows_without_localappdata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    expected = Path.home() / "AppData" / "Local" / config.APP_NAME
    assert config.app_data_dir() == expected


def test_app_data_dir_other_systems(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    expected = Path.home() / ".local" / "share" / config.APP_NAME
    assert config.app_data_dir() == expected


def test_app_data_dir_does_not_create_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert not config.app_data_dir().exists()
