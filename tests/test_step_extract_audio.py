"""Testes da etapa de extração (validação de entrada e encadeamento)."""

from pathlib import Path

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.errors import InvalidInputError
from separador.models import AudioTrack, FractionCallback, MediaInfo
from separador.steps import extract_audio as step

INFO = MediaInfo(
    duration=3.0,
    audio_tracks=(AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title=None),),
)


def ignore_progress(fraction: float) -> None:
    """Callback de progresso que não faz nada."""


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="não encontrado"):
        step.validate_input(tmp_path / "nao_existe.mp4")


def test_directory_raises(tmp_path: Path) -> None:
    folder = tmp_path / "pasta.mp4"
    folder.mkdir()
    with pytest.raises(InvalidInputError, match="não é um arquivo"):
        step.validate_input(folder)


@pytest.mark.parametrize("name", ["video.txt", "video"])
def test_unsupported_extension_raises(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.touch()
    with pytest.raises(InvalidInputError, match="não suportado"):
        step.validate_input(path)


@pytest.mark.parametrize("name", ["video.mp4", "VIDEO.MKV", "audio.flac"])
def test_supported_extensions_pass(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.touch()
    step.validate_input(path)


def test_run_probes_once_and_extracts_to_work_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "gravacao.mkv"
    video.touch()
    calls: list[tuple[Path, Path, int | None, MediaInfo | None]] = []

    def fake_probe(path: Path) -> MediaInfo:
        assert path == video
        return INFO

    def fake_extract(
        input_path: Path,
        output_path: Path,
        track: int | None,
        on_progress: FractionCallback,
        cancel: CancelToken,
        info: MediaInfo | None = None,
    ) -> Path:
        calls.append((input_path, output_path, track, info))
        return output_path

    monkeypatch.setattr(step, "probe_media", fake_probe)
    monkeypatch.setattr(step, "extract_audio", fake_extract)

    work_dir = tmp_path / "trabalho"
    result = step.run_extract_audio(video, work_dir, 0, ignore_progress, CancelToken())

    expected = work_dir / config.EXTRACTED_AUDIO_FILENAME
    assert result == expected
    assert calls == [(video, expected, 0, INFO)]


def test_run_validates_before_probing(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        step.run_extract_audio(tmp_path / "x.mp4", tmp_path, None, ignore_progress, CancelToken())
