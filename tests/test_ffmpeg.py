"""Testes unitários do módulo FFmpeg (sem executar o FFmpeg)."""

import shutil
import sys
from pathlib import Path

import pytest

from separador import config
from separador.errors import FFmpegNotFoundError, InvalidInputError
from separador.media import ffmpeg
from separador.models import AudioTrack, MediaInfo

FFPROBE_TWO_TRACKS = """
{
    "streams": [
        {
            "index": 1,
            "codec_name": "aac",
            "codec_type": "audio",
            "sample_rate": "48000",
            "channels": 2,
            "tags": {"title": "Jogo", "DURATION": "00:00:03.000000000"}
        },
        {
            "index": 2,
            "codec_name": "opus",
            "codec_type": "audio",
            "sample_rate": "44100",
            "channels": 1,
            "tags": {"language": "por"}
        }
    ],
    "format": {"filename": "gravacao.mkv", "duration": "3.021000", "nb_streams": 3}
}
"""

FFPROBE_NO_AUDIO = '{"streams": [], "format": {"duration": "3.0"}}'

FFMPEG = Path("ffmpeg")
FFPROBE = Path("ffprobe")


def two_tracks() -> MediaInfo:
    return MediaInfo(
        duration=3.0,
        audio_tracks=(
            AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title="Jogo"),
            AudioTrack(index=1, codec="aac", channels=1, sample_rate=48000, title=None),
        ),
    )


def one_track() -> MediaInfo:
    track = AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title=None)
    return MediaInfo(duration=3.0, audio_tracks=(track,))


# --- Localização ----------------------------------------------------------------


@pytest.fixture
def no_ffmpeg_anywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ambiente sem variável, sem pasta empacotada e sem FFmpeg no PATH."""
    monkeypatch.delenv(config.FFMPEG_DIR_ENV_VAR, raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "platform", "win32")


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_find_uses_env_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "ffmpeg.exe").touch()
    (tmp_path / "ffprobe.exe").touch()
    monkeypatch.setenv(config.FFMPEG_DIR_ENV_VAR, str(tmp_path))
    assert ffmpeg.find_ffmpeg() == tmp_path / "ffmpeg.exe"
    assert ffmpeg.find_ffprobe() == tmp_path / "ffprobe.exe"


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_find_uses_folder_next_to_frozen_exe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bundled = tmp_path / config.FFMPEG_BUNDLED_DIRNAME
    bundled.mkdir()
    (bundled / "ffmpeg.exe").touch()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Separador.exe"))
    assert ffmpeg.find_ffmpeg() == bundled / "ffmpeg.exe"


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_env_dir_has_priority_over_bundled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    bundled = tmp_path / config.FFMPEG_BUNDLED_DIRNAME
    for folder in (env_dir, bundled):
        folder.mkdir()
        (folder / "ffmpeg.exe").touch()
    monkeypatch.setenv(config.FFMPEG_DIR_ENV_VAR, str(env_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Separador.exe"))
    assert ffmpeg.find_ffmpeg() == env_dir / "ffmpeg.exe"


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_find_skips_env_dir_without_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(config.FFMPEG_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda name: f"C:/bin/{name}.exe")
    assert ffmpeg.find_ffmpeg() == Path("C:/bin/ffmpeg.exe")


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_executable_name_without_exe_on_other_systems(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    (tmp_path / "ffprobe").touch()
    monkeypatch.setenv(config.FFMPEG_DIR_ENV_VAR, str(tmp_path))
    assert ffmpeg.find_ffprobe() == tmp_path / "ffprobe"


@pytest.mark.usefixtures("no_ffmpeg_anywhere")
def test_not_found_raises_with_install_hint() -> None:
    with pytest.raises(FFmpegNotFoundError) as info:
        ffmpeg.find_ffmpeg()
    assert "winget install Gyan.FFmpeg" in info.value.user_message


# --- ffprobe ----------------------------------------------------------------------


def test_build_probe_args() -> None:
    args = ffmpeg.build_probe_args(FFPROBE, Path("video.mkv"))
    assert args[0] == "ffprobe"
    assert args[-1] == "video.mkv"
    assert "json" in args
    assert "-show_streams" in args
    assert "-show_format" in args
    assert args[args.index("-select_streams") + 1] == "a"


def test_parse_probe_two_tracks() -> None:
    info = ffmpeg.parse_probe_output(FFPROBE_TWO_TRACKS)
    assert info.duration == pytest.approx(3.021)
    assert info.audio_tracks == (
        AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title="Jogo"),
        AudioTrack(index=1, codec="opus", channels=1, sample_rate=44100, title=None),
    )


def test_parse_probe_title_tag_in_uppercase() -> None:
    text = '{"streams": [{"codec_type": "audio", "tags": {"TITLE": " Mic "}}], "format": {}}'
    info = ffmpeg.parse_probe_output(text)
    assert info.audio_tracks[0].title == "Mic"
    assert info.duration == 0.0


def test_parse_probe_ignores_non_audio_streams() -> None:
    text = (
        '{"streams": [{"codec_type": "video"}, {"codec_type": "audio", "channels": 2}],'
        ' "format": {"duration": "N/A"}}'
    )
    info = ffmpeg.parse_probe_output(text)
    assert len(info.audio_tracks) == 1
    assert info.audio_tracks[0].index == 0
    assert info.duration == 0.0


def test_parse_probe_without_audio_raises() -> None:
    with pytest.raises(InvalidInputError, match="nenhuma faixa de áudio"):
        ffmpeg.parse_probe_output(FFPROBE_NO_AUDIO)


def test_parse_probe_invalid_json_raises() -> None:
    with pytest.raises(InvalidInputError):
        ffmpeg.parse_probe_output("isto não é json")


# --- Seleção de faixas ------------------------------------------------------------


def test_select_single_track_when_none() -> None:
    assert ffmpeg.select_tracks(one_track(), None) == (0,)


def test_select_all_tracks_when_none() -> None:
    assert ffmpeg.select_tracks(two_tracks(), None) == (0, 1)


def test_select_chosen_track() -> None:
    assert ffmpeg.select_tracks(two_tracks(), 1) == (1,)


@pytest.mark.parametrize("track", [2, -1])
def test_select_invalid_track_lists_available(track: int) -> None:
    with pytest.raises(InvalidInputError) as info:
        ffmpeg.select_tracks(two_tracks(), track)
    message = info.value.user_message
    assert f"faixa de áudio {track} não existe" in message
    assert "0 = Jogo" in message
    assert "1 = sem título" in message


# --- Argumentos do ffmpeg ---------------------------------------------------------


def common_output_args(args: list[str]) -> None:
    assert args[args.index("-ar") + 1] == "48000"
    assert args[args.index("-ac") + 1] == "2"
    assert args[args.index("-c:a") + 1] == "pcm_s16le"
    assert args[args.index("-progress") + 1] == "pipe:1"
    assert "-nostats" in args
    assert "-vn" in args
    assert args[-1] == "saida.wav"


def test_build_extract_args_single_track() -> None:
    args = ffmpeg.build_extract_args(FFMPEG, Path("in.mkv"), Path("saida.wav"), (0,))
    assert args[0] == "ffmpeg"
    assert args[args.index("-i") + 1] == "in.mkv"
    assert args[args.index("-map") + 1] == "0:a:0"
    assert "-filter_complex" not in args
    common_output_args(args)


def test_build_extract_args_chosen_track() -> None:
    args = ffmpeg.build_extract_args(FFMPEG, Path("in.mkv"), Path("saida.wav"), (1,))
    assert args[args.index("-map") + 1] == "0:a:1"
    common_output_args(args)


def test_build_extract_args_mix() -> None:
    args = ffmpeg.build_extract_args(FFMPEG, Path("in.mkv"), Path("saida.wav"), (0, 1, 2))
    graph = args[args.index("-filter_complex") + 1]
    assert graph == "[0:a:0][0:a:1][0:a:2]amix=inputs=3:normalize=0[aout]"
    assert args[args.index("-map") + 1] == "[aout]"
    common_output_args(args)


def test_build_extract_args_without_tracks_raises() -> None:
    with pytest.raises(InvalidInputError):
        ffmpeg.build_extract_args(FFMPEG, Path("in.mkv"), Path("saida.wav"), ())


# --- Progresso --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("out_time_us=1500000\n", 1.5),
        ("out_time_us=0", 0.0),
        ("out_time_us=-5000", 0.0),
        ("out_time_us=N/A", None),
        ("out_time_ms=1500000", None),
        ("progress=continue", None),
        ("", None),
    ],
)
def test_parse_progress_seconds(line: str, expected: float | None) -> None:
    assert ffmpeg.parse_progress_seconds(line) == expected


@pytest.mark.parametrize(
    ("seconds", "duration", "expected"),
    [(1.5, 3.0, 0.5), (4.0, 3.0, 1.0), (0.0, 3.0, 0.0), (1.0, 0.0, 0.0)],
)
def test_progress_fraction(seconds: float, duration: float, expected: float) -> None:
    assert ffmpeg.progress_fraction(seconds, duration) == expected
