"""Testes de integração com o FFmpeg real (pulados se ele não estiver instalado).

O vídeo de teste é gerado pelo próprio FFmpeg em uma pasta temporária: nenhum
arquivo de mídia fica no repositório.
"""

import subprocess
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

import pytest

from separador.cancellation import CancelToken
from separador.errors import AudioExtractionError, InvalidInputError, ProcessingCancelled
from separador.media import ffmpeg
from separador.models import AudioTrack, MediaInfo
from separador.steps.extract_audio import run_extract_audio

pytestmark = pytest.mark.ffmpeg

DURATION = 3
GAME_HZ = 440
MIC_HZ = 880


@pytest.fixture(scope="module")
def two_track_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """MKV de 3 s com vídeo e duas faixas de áudio: "Jogo" (440 Hz) e "Microfone" (880 Hz)."""
    path = tmp_path_factory.mktemp("midia") / "gravacao.mkv"
    lavfi = [
        f"testsrc=duration={DURATION}:size=160x120:rate=10",
        f"sine=frequency={GAME_HZ}:duration={DURATION}",
        f"sine=frequency={MIC_HZ}:duration={DURATION}",
    ]
    args = [str(ffmpeg.find_ffmpeg()), "-hide_banner", "-loglevel", "error", "-y"]
    for source in lavfi:
        args += ["-f", "lavfi", "-i", source]
    args += ["-map", "0:v", "-map", "1:a", "-map", "2:a"]
    args += ["-c:v", "mpeg4", "-c:a", "aac"]
    args += ["-metadata:s:a:0", "title=Jogo", "-metadata:s:a:1", "title=Microfone"]
    args.append(str(path))
    subprocess.run(args, check=True, capture_output=True)
    return path


@dataclass(frozen=True)
class WavData:
    """Parâmetros de um WAV e as amostras do canal esquerdo."""

    channels: int
    rate: int
    sample_width: int
    frames: int
    left: list[int]


def read_wav(path: Path) -> WavData:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        frames = wav.getnframes()
        samples = array("h", wav.readframes(frames))
        return WavData(
            channels=channels,
            rate=wav.getframerate(),
            sample_width=wav.getsampwidth(),
            frames=frames,
            left=list(samples[::channels]),
        )


def zero_crossings_per_second(wav: WavData) -> float:
    left = wav.left
    crossings = sum(1 for a, b in zip(left, left[1:], strict=False) if (a < 0) != (b < 0))
    return crossings / (len(left) / wav.rate)


def assert_standard_wav(wav: WavData) -> None:
    assert wav.channels == 2
    assert wav.rate == 48000
    assert wav.sample_width == 2
    assert wav.frames / wav.rate == pytest.approx(DURATION, abs=0.1)


def test_probe_media_reads_tracks_and_titles(two_track_video: Path) -> None:
    info = ffmpeg.probe_media(two_track_video)
    assert info.duration == pytest.approx(DURATION, abs=0.1)
    assert [t.title for t in info.audio_tracks] == ["Jogo", "Microfone"]
    assert [t.index for t in info.audio_tracks] == [0, 1]
    assert all(t.codec == "aac" for t in info.audio_tracks)


def test_probe_media_invalid_file(tmp_path: Path) -> None:
    fake = tmp_path / "falso.mkv"
    fake.write_text("isto não é um vídeo", encoding="utf-8")
    with pytest.raises(InvalidInputError) as info:
        ffmpeg.probe_media(fake)
    assert info.value.detail


@pytest.mark.parametrize(("track", "frequency"), [(0, GAME_HZ), (1, MIC_HZ)])
def test_extract_each_track(
    two_track_video: Path, tmp_path: Path, track: int, frequency: int
) -> None:
    output = tmp_path / "saida" / "audio.wav"
    progress: list[float] = []
    result = ffmpeg.extract_audio(two_track_video, output, track, progress.append, CancelToken())

    assert result == output
    wav = read_wav(output)
    assert_standard_wav(wav)
    # Um seno de f Hz cruza o zero 2f vezes por segundo.
    assert zero_crossings_per_second(wav) == pytest.approx(2 * frequency, rel=0.05)


def test_extract_mixes_all_tracks(
    two_track_video: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    single = ffmpeg.extract_audio(
        two_track_video, tmp_path / "jogo.wav", 0, lambda f: None, CancelToken()
    )
    mixed = ffmpeg.extract_audio(
        two_track_video, tmp_path / "mistura.wav", None, lambda f: None, CancelToken()
    )

    mixed_wav = read_wav(mixed)
    assert_standard_wav(mixed_wav)
    # normalize=0: a mistura soma as faixas, então o pico fica maior que o de uma só.
    assert max(mixed_wav.left) > 1.3 * max(read_wav(single).left)
    assert "misturadas" in caplog.text


def test_progress_reaches_one(two_track_video: Path, tmp_path: Path) -> None:
    progress: list[float] = []
    ffmpeg.extract_audio(two_track_video, tmp_path / "a.wav", 0, progress.append, CancelToken())
    assert progress[0] == 0.0
    assert progress[-1] == 1.0
    assert progress == sorted(progress)
    assert all(0.0 <= f <= 1.0 for f in progress)


def test_cancel_stops_and_removes_partial_output(two_track_video: Path, tmp_path: Path) -> None:
    output = tmp_path / "cancelado.wav"
    token = CancelToken()

    def cancel_on_first_real_progress(fraction: float) -> None:
        if fraction > 0:
            token.cancel()

    with pytest.raises(ProcessingCancelled):
        ffmpeg.extract_audio(two_track_video, output, 0, cancel_on_first_real_progress, token)
    assert not output.exists()


def test_invalid_track_raises(two_track_video: Path, tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="Microfone"):
        ffmpeg.extract_audio(two_track_video, tmp_path / "a.wav", 5, lambda f: None, CancelToken())


def test_ffmpeg_failure_raises_with_stderr_detail(two_track_video: Path, tmp_path: Path) -> None:
    # Informações falsas: o arquivo não tem uma terceira faixa, então o ffmpeg falha.
    track = AudioTrack(index=0, codec="aac", channels=2, sample_rate=48000, title=None)
    fake_info = MediaInfo(duration=DURATION, audio_tracks=(track, track, track))
    output = tmp_path / "falha.wav"
    with pytest.raises(AudioExtractionError) as info:
        ffmpeg.extract_audio(
            two_track_video, output, 2, lambda f: None, CancelToken(), info=fake_info
        )
    assert info.value.detail
    assert not output.exists()


def test_step_extracts_to_work_dir(two_track_video: Path, tmp_path: Path) -> None:
    result = run_extract_audio(two_track_video, tmp_path, 1, lambda f: None, CancelToken())
    assert result.parent == tmp_path
    assert_standard_wav(read_wav(result))
