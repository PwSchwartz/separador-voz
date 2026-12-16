"""Integração com o modelo Demucs real (htdemucs).

Na primeira execução os pesos são baixados para MODELS_DIR. O áudio de teste é
sintético e criado numa pasta temporária.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from separador import config
from separador.cancellation import CancelToken
from separador.engines.model_catalog import DEMUCS_SOURCE
from separador.engines.separators.demucs import DemucsSeparator, StemModel, load_demucs_model
from separador.models import Device
from tests.hub_cache import ensure_downloaded

pytestmark = pytest.mark.models

RATE = 48000
SECONDS = 10.0


@pytest.fixture(scope="module")
def demucs_model() -> StemModel:
    """Modelo real, carregado uma vez (e baixado para MODELS_DIR se ainda não estiver lá)."""
    ensure_downloaded(DEMUCS_SOURCE)
    return load_demucs_model()


@pytest.fixture(scope="module")
def synthetic_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """10 s estéreo a 48 kHz: tom com harmônicos e vibrato (tipo voz) sobre ruído e grave."""
    t = np.arange(int(SECONDS * RATE)) / RATE
    pitch = 220 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    voice = sum(np.sin(k * phase) / k for k in range(1, 6)) * (0.5 + 0.5 * np.sin(np.pi * t))
    rng = np.random.default_rng(0)
    background = 0.05 * rng.standard_normal(len(t)) + 0.2 * np.sin(2 * np.pi * 55 * t)
    mix = (0.3 * voice + background).astype(np.float32)
    path = tmp_path_factory.mktemp("demucs") / "audio.wav"
    sf.write(str(path), np.stack([mix, mix], axis=1), RATE, subtype="PCM_16")
    return path


def assert_outputs_match_input(voice: Path, background: Path, input_path: Path) -> None:
    input_frames = sf.info(str(input_path)).frames
    for path in (voice, background):
        assert path.exists()
        info = sf.info(str(path))
        assert info.samplerate == 48000
        assert info.channels == 2
        assert info.subtype == "PCM_16"
        assert info.frames == input_frames
        data, _ = sf.read(str(path), dtype="float32")
        assert np.abs(data).max() > 0.001  # não saiu silêncio


def test_weights_are_stored_in_models_dir(demucs_model: StemModel) -> None:
    assert demucs_model.samplerate == 44100
    assert "vocals" in demucs_model.sources
    weights = list(config.MODELS_DIR.rglob("*.safetensors")) + list(config.MODELS_DIR.rglob("*.th"))
    assert weights, f"nenhum peso encontrado em {config.MODELS_DIR}"


def test_separate_on_cpu(demucs_model: StemModel, synthetic_audio: Path, tmp_path: Path) -> None:
    engine = DemucsSeparator(model_loader=lambda: demucs_model)
    progress: list[float] = []
    result = engine.separate(synthetic_audio, tmp_path, Device.CPU, progress.append, CancelToken())
    assert_outputs_match_input(result.voice_path, result.background_path, synthetic_audio)
    assert progress[-1] == 1.0


@pytest.mark.gpu
def test_separate_on_cuda_in_chunks(
    demucs_model: StemModel, synthetic_audio: Path, tmp_path: Path
) -> None:
    # Trechos de 4 s com 1 s de sobreposição: exercita o crossfade com o modelo real.
    engine = DemucsSeparator(
        model_loader=lambda: demucs_model, chunk_seconds=4.0, overlap_seconds=1.0
    )
    progress: list[float] = []
    result = engine.separate(synthetic_audio, tmp_path, Device.CUDA, progress.append, CancelToken())
    assert_outputs_match_input(result.voice_path, result.background_path, synthetic_audio)
    assert len(progress) == 1 + 3
    assert progress[-1] == 1.0
