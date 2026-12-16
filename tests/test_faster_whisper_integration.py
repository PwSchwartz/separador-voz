"""Integração com o faster-whisper real (modelo small).

A fala é sintetizada pelo filtro flite do FFmpeg numa pasta temporária. Na
primeira execução o modelo é baixado para MODELS_DIR.
"""

import re
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from separador import config
from separador.cancellation import CancelToken
from separador.engines.model_cache import huggingface_cache_dir
from separador.engines.model_catalog import WHISPER_SOURCES
from separador.engines.transcribers.faster_whisper import FasterWhisperTranscriber
from separador.media.ffmpeg import find_ffmpeg
from separador.models import Device, Precision, Transcript
from tests.hub_cache import ensure_downloaded

pytestmark = pytest.mark.models

SENTENCE = "the quick brown fox jumps over the lazy dog"
EXPECTED_WORDS = set(SENTENCE.split())
LEADING_SILENCE_MS = 1000


@pytest.fixture(scope="module", autouse=True)
def whisper_small() -> None:
    ensure_downloaded(WHISPER_SOURCES["small"])


def ffmpeg_has_flite(ffmpeg: Path) -> bool:
    result = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-filters"], capture_output=True, text=True, check=False
    )
    return re.search(r"\sflite\s", result.stdout) is not None


@pytest.fixture(scope="module")
def speech(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Fala sintética em inglês, 48 kHz estéreo, com 1 s de silêncio antes e depois."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg_has_flite(ffmpeg):
        pytest.fail(
            "O FFmpeg instalado não tem o filtro flite, necessário para sintetizar a fala "
            "de teste. Instale uma build completa (winget install Gyan.FFmpeg)."
        )
    path = tmp_path_factory.mktemp("whisper") / "voz.wav"
    filters = f"adelay={LEADING_SILENCE_MS}:all=1,apad=pad_dur=1"
    subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"flite=text='{SENTENCE}'",
            "-af", filters, "-ar", "48000", "-ac", "2", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def words_of(transcript: Transcript) -> list[str]:
    return [re.sub(r"[^\w']", "", w.text.lower()) for w in transcript.words]


def assert_good_transcript(transcript: Transcript, audio: Path) -> None:
    assert transcript.language == "en"
    found = set(words_of(transcript))
    assert len(found & EXPECTED_WORDS) >= 6, f"palavras reconhecidas: {sorted(found)}"
    duration = sf.info(str(audio)).duration
    starts = [w.start for w in transcript.words]
    assert starts == sorted(starts), "os inícios das palavras deveriam ser crescentes"
    for word in transcript.words:
        assert 0 <= word.start <= word.end <= duration + 0.01
    # A fala começa depois do silêncio inicial (com folga para o arredondamento do VAD).
    assert transcript.words[0].start >= LEADING_SILENCE_MS / 1000 - 0.3


def test_transcribe_small_on_cpu(speech: Path) -> None:
    progress: list[float] = []
    transcript = FasterWhisperTranscriber().transcribe(
        speech, None, Precision.FAST, Device.CPU, progress.append, CancelToken()
    )
    assert_good_transcript(transcript, speech)
    assert progress[0] == 0.0
    assert progress[-1] == 1.0
    assert progress == sorted(progress)


def test_model_is_stored_in_models_dir(speech: Path) -> None:
    model_dir = huggingface_cache_dir() / "models--Systran--faster-whisper-small"
    assert model_dir.is_dir(), f"modelo não encontrado em {config.MODELS_DIR}"


@pytest.mark.gpu
def test_transcribe_small_on_cuda(speech: Path) -> None:
    transcript = FasterWhisperTranscriber().transcribe(
        speech, None, Precision.FAST, Device.CUDA, lambda f: None, CancelToken()
    )
    assert_good_transcript(transcript, speech)
