"""Testes das configurações e constantes."""

import re
import sys
import tomllib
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


# --- Licença ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent


def test_app_version_matches_pyproject() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == config.APP_VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", config.APP_VERSION)


def test_installer_app_id_never_changes() -> None:
    # Mudar o AppId faz o instalador novo instalar outra cópia em vez de atualizar.
    assert config.INSTALLER_APP_ID == "371F36C8-A08D-4A14-B318-DFD8AB27A421"


def test_app_mutex_name_comes_from_the_app_name() -> None:
    assert config.APP_MUTEX_NAME == "SeparadordeVozeLegendas.Aberto"
    assert not set(config.APP_MUTEX_NAME) & {" ", ",", "\\"}


def test_app_license_matches_pyproject() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == config.APP_LICENSE == "GPL-3.0-or-later"
    assert project["license-files"] == ["LICENSE"]


def test_license_file_is_the_gpl_version_3() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in text
    assert "Version 3, 29 June 2007" in text


def test_third_party_notices_in_the_source_tree() -> None:
    path = config.third_party_notices_path()
    assert path == ROOT / "packaging" / config.THIRD_PARTY_NOTICES_FILENAME
    assert "GPL-3.0-or-later" in path.read_text(encoding="utf-8")


def test_source_code_offer_uses_the_repository_url() -> None:
    assert config.REPOSITORY_URL == "https://github.com/PwSchwartz/separador-voz"
    notices = config.third_party_notices_path().read_text(encoding="utf-8")
    assert config.REPOSITORY_URL in notices
    assert config.RELEASES_URL in (ROOT / "README.md").read_text(encoding="utf-8")


def test_third_party_notices_next_to_the_packaged_executables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "separador.exe"))
    assert config.third_party_notices_path() == tmp_path / "LICENCAS-TERCEIROS.txt"
