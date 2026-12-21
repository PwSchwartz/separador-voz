"""Integração do pipeline real: FFmpeg + Demucs + faster-whisper na GPU.

Gera um .mkv de 15 s com duas faixas de áudio: a faixa 0 tem fala sintetizada
(flite) misturada com um tom de fundo, e a faixa 1 ("Microfone") só outro tom.
O pipeline roda na faixa 0 com a precisão rápida (modelo small).
"""

import re
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from separador import config
from separador.cancellation import CancelToken
from separador.media.ffmpeg import find_ffmpeg, probe_media
from separador.models import Device, JobConfig, JobResult, Precision, ProgressEvent
from separador.pipeline import Pipeline
from separador.subtitles.srt import read_srt
from tests.test_faster_whisper_integration import ffmpeg_has_flite

pytestmark = [pytest.mark.models, pytest.mark.gpu, pytest.mark.ffmpeg]

DURATION = 15
SPEECH = (
    "Welcome back to the channel. Today we are going to beat the fire temple. "
    "Watch out, the boss is coming."
)
EXPECTED_WORDS = {"welcome", "back", "channel", "today", "beat", "fire", "temple", "boss"}


def make_test_video(path: Path) -> Path:
    """Vídeo de 15 s: faixa 0 = fala + tom de 220 Hz; faixa 1 ("Microfone") = tom de 660 Hz."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg_has_flite(ffmpeg):
        pytest.fail("O FFmpeg instalado não tem o filtro flite (instale uma build completa).")
    graph = (
        "[1:a]aresample=48000,adelay=1000:all=1,apad=whole_dur=15[voz];"
        "[2:a]volume=0.15[tom];"
        "[voz][tom]amix=inputs=2:duration=first:normalize=0,aformat=channel_layouts=stereo[jogo];"
        "[3:a]volume=0.3,aformat=channel_layouts=stereo[mic]"
    )
    subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s=320x240:r=10:d={DURATION}",
            "-f", "lavfi", "-i", f"flite=text='{SPEECH}'",
            "-f", "lavfi", "-i", f"sine=frequency=220:sample_rate=48000:duration={DURATION}",
            "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=48000:duration={DURATION}",
            "-filter_complex", graph,
            "-map", "0:v", "-map", "[jogo]", "-map", "[mic]",
            "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "192k", "-t", str(DURATION),
            "-metadata:s:a:0", "title=Jogo", "-metadata:s:a:1", "title=Microfone",
            str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def run_pipeline(video: Path, output_dir: Path) -> tuple[JobResult, list[ProgressEvent]]:
    events: list[ProgressEvent] = []
    job = JobConfig(
        input_path=video, output_dir=output_dir, audio_track=0, precision=Precision.FAST
    )
    result = Pipeline().run(job, events.append, CancelToken())
    return result, events


def words_in_srt(path: Path) -> set[str]:
    text = " ".join(" ".join(cue.lines) for cue in read_srt(path))
    return set(re.findall(r"[a-z']+", text.lower()))


def test_full_pipeline_on_gpu(tmp_path: Path) -> None:
    video = make_test_video(tmp_path / "Gameplay teste.mkv")
    tracks = probe_media(video).audio_tracks
    assert [track.title for track in tracks] == ["Jogo", "Microfone"]

    result, events = run_pipeline(video, tmp_path / "saida")

    folder = tmp_path / "saida" / "Gameplay teste"
    assert result.output_folder == folder
    names = {p.name for p in folder.iterdir()}
    assert names == {"voz.wav", "fundo.wav", "legenda.srt", config.SAVED_JOB_DIRNAME}
    assert (folder / config.SAVED_JOB_DIRNAME / config.SAVED_JOB_FILENAME).is_file()
    assert not (folder / config.WORK_DIRNAME).exists()
    for wav in (result.voice_path, result.background_path):
        assert wav is not None
        info = sf.info(str(wav))
        assert info.samplerate == config.SAMPLE_RATE
        assert info.channels == 2
        assert info.duration == pytest.approx(DURATION, abs=0.1)

    assert result.subtitle_path is not None
    found = words_in_srt(result.subtitle_path)
    assert len(found & EXPECTED_WORDS) >= 6, f"palavras na legenda: {sorted(found)}"
    assert result.detected_language == "en"

    assert result.device_used is Device.CUDA
    assert result.warnings == ()
    assert list(result.step_seconds) == [
        "extract_audio",
        "separate",
        "transcribe",
        "build_subtitles",
        "export",
    ]
    overall = [event.overall for event in events]
    assert overall == sorted(overall)
    assert overall[0] == 0.0
    assert overall[-1] == 1.0
