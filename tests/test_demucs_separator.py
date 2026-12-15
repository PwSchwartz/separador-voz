"""Testes unitários do motor Demucs com um modelo falso (sem baixar o modelo real)."""

import socket
import urllib.error
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
import torch

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import Separator
from separador.engines.separators import demucs
from separador.engines.separators.demucs import (
    ChunkSpan,
    CrossfadeWriter,
    DemucsSeparator,
    StemModel,
)
from separador.errors import (
    InvalidDataError,
    ModelDownloadError,
    ProcessingCancelled,
    SeparationError,
)
from separador.models import Device, ModelDownload
from tests.hub_cache import add_to_hub_cache, use_temporary_models_dir

Audio = npt.NDArray[np.float32]

MODEL_RATE = 44100
SOURCES = ("drums", "bass", "other", "vocals")


class FakeStemModel:
    """Modelo falso: cada um dos 4 stems recebe 1/4 do sinal (voz = 0,25; fundo = 0,75)."""

    def __init__(
        self,
        failures: dict[str, Exception] | None = None,
        error: Exception | None = None,
        sources: Sequence[str] = SOURCES,
        successes_before_failure: int = 0,
    ) -> None:
        self.failures = failures or {}
        self.error = error
        self.successes_before_failure = successes_before_failure
        self._sources = tuple(sources)
        self.devices: list[str] = []

    @property
    def samplerate(self) -> int:
        return MODEL_RATE

    @property
    def sources(self) -> Sequence[str]:
        return self._sources

    def separate(self, audio: Audio, device: str) -> npt.NDArray[np.float32]:
        self.devices.append(device)
        calls_on_device = self.devices.count(device)
        if device in self.failures and calls_on_device > self.successes_before_failure:
            raise self.failures[device]
        if self.error is not None:
            raise self.error
        share = (audio / len(self._sources)).astype(np.float32)
        return np.stack([share] * len(self._sources))


class Loader:
    """Fábrica do modelo falso que conta quantas vezes foi chamada."""

    def __init__(self, model: StemModel | None = None, error: Exception | None = None) -> None:
        self.model = model or FakeStemModel()
        self.error = error
        self.calls = 0

    def __call__(self) -> StemModel:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.model


def ignore_progress(fraction: float) -> None:
    """Callback de progresso que não faz nada."""


def sine(seconds: float, rate: int, frequency: float = 220.0, channels: int = 2) -> Audio:
    t = np.arange(round(seconds * rate)) / rate
    wave = (0.5 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1)


def write_input(path: Path, audio: Audio, rate: int = 48000) -> Path:
    sf.write(str(path), audio, rate, subtype="PCM_16")
    return path


def separator(loader: Loader, chunk: float = 3.0, overlap: float = 0.5) -> DemucsSeparator:
    return DemucsSeparator(model_loader=loader, chunk_seconds=chunk, overlap_seconds=overlap)


# Verificação estática: o mypy recusa esta linha se o motor não seguir o Protocol.
_protocol_check: Separator = DemucsSeparator(model_loader=Loader())


# --- Divisão em trechos ---------------------------------------------------------------


def test_short_audio_is_a_single_chunk() -> None:
    assert demucs.plan_chunks(100, 300, 20) == [ChunkSpan(0, 100)]
    assert demucs.plan_chunks(300, 300, 20) == [ChunkSpan(0, 300)]


def test_empty_audio_has_no_chunks() -> None:
    assert demucs.plan_chunks(0, 300, 20) == []


@pytest.mark.parametrize("total", [301, 1000, 1234, 5000])
def test_chunks_cover_everything_with_exact_overlap(total: int) -> None:
    chunk, overlap = 300, 40
    spans = demucs.plan_chunks(total, chunk, overlap)
    assert spans[0].start == 0
    assert spans[-1].end == total
    for previous, current in zip(spans, spans[1:], strict=False):
        assert previous.end - current.start == overlap
    assert all(span.end - span.start <= chunk for span in spans)
    assert spans[-1].end - spans[-1].start > overlap


@pytest.mark.parametrize(("chunk", "overlap"), [(100, 50), (100, 60), (100, -1)])
def test_invalid_chunk_settings(chunk: int, overlap: int) -> None:
    with pytest.raises(InvalidDataError):
        demucs.plan_chunks(1000, chunk, overlap)


# --- Crossfade ------------------------------------------------------------------------


def test_crossfade_curves_sum_to_one() -> None:
    fade_in, fade_out = demucs.crossfade_curves(1000)
    np.testing.assert_allclose(fade_in + fade_out, 1.0, atol=1e-6)
    assert np.all(np.diff(fade_in) > 0)
    assert fade_in[0] < 0.01
    assert fade_in[-1] > 0.99


def run_through_writer(signal: Audio, chunk: int, overlap: int) -> Audio:
    """Divide o sinal em trechos sobrepostos e os une de volta com o CrossfadeWriter."""
    pieces: list[Audio] = []
    writer = CrossfadeWriter(pieces.append)
    spans = demucs.plan_chunks(len(signal), chunk, overlap)
    for index, span in enumerate(spans):
        before = overlap if index > 0 else 0
        after = overlap if index + 1 < len(spans) else 0
        writer.add(signal[span.start : span.end], before, after)
    return np.concatenate(pieces)


def test_crossfade_reconstructs_constant_signal() -> None:
    ones = np.ones((10_000, 2), dtype=np.float32)
    np.testing.assert_allclose(run_through_writer(ones, 3000, 500), ones, atol=1e-6)


def test_crossfade_keeps_sine_continuous() -> None:
    signal = sine(1.0, 48000, frequency=440.0)
    rebuilt = run_through_writer(signal, 12_000, 2_000)
    assert rebuilt.shape == signal.shape
    np.testing.assert_allclose(rebuilt, signal, atol=1e-6)
    # Sem saltos nas emendas: a maior variação entre amostras é a do próprio seno.
    assert np.abs(np.diff(rebuilt[:, 0])).max() <= np.abs(np.diff(signal[:, 0])).max() + 1e-6


def test_writer_rejects_inconsistent_overlap() -> None:
    writer = CrossfadeWriter(lambda block: None)
    writer.add(np.ones((100, 2), dtype=np.float32), 0, 10)
    with pytest.raises(InvalidDataError):
        writer.add(np.ones((100, 2), dtype=np.float32), 20, 0)


# --- Stems e conversões ---------------------------------------------------------------


def test_split_stems_voice_and_sum_of_others() -> None:
    stems = np.stack([np.full((2, 4), value, dtype=np.float32) for value in (1.0, 2.0, 3.0, 10.0)])
    voice, background = demucs.split_stems(stems, SOURCES)
    np.testing.assert_array_equal(voice, np.full((2, 4), 10.0))
    np.testing.assert_array_equal(background, np.full((2, 4), 6.0))


def test_split_stems_without_vocals_raises() -> None:
    stems = np.zeros((2, 2, 4), dtype=np.float32)
    with pytest.raises(SeparationError):
        demucs.split_stems(stems, ("drums", "bass"))


@pytest.mark.parametrize(("source", "target"), [(48000, 44100), (44100, 48000), (16000, 48000)])
def test_resample_preserves_duration_and_pitch(source: int, target: int) -> None:
    audio = sine(2.0, source, frequency=440.0)
    length = round(len(audio) * target / source)
    result = demucs.resample(audio, source, target, length)
    assert result.shape == (length, 2)
    assert len(result) / target == pytest.approx(len(audio) / source, abs=1e-4)
    crossings = np.count_nonzero(np.diff(np.signbit(result[:, 0])))
    assert crossings / 2.0 == pytest.approx(2 * 440, rel=0.01)


def test_resample_same_rate_only_fits_length() -> None:
    audio = sine(0.1, 48000)
    np.testing.assert_array_equal(demucs.resample(audio, 48000, 48000, len(audio)), audio)
    assert len(demucs.resample(audio, 48000, 48000, len(audio) + 5)) == len(audio) + 5


@pytest.mark.parametrize("channels", [1, 2, 4])
def test_to_stereo(channels: int) -> None:
    audio = sine(0.01, 48000, channels=channels)
    assert demucs.to_stereo(audio).shape == (len(audio), 2)


# --- Motor com modelo falso -----------------------------------------------------------


def test_separate_writes_48k_stereo_pcm16_with_same_duration(tmp_path: Path) -> None:
    source = sine(10.0, 48000)
    audio_path = write_input(tmp_path / "audio.wav", source)
    result = separator(Loader()).separate(
        audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken()
    )
    assert result.voice_path == tmp_path / config.OUTPUT_VOICE
    assert result.background_path == tmp_path / config.OUTPUT_BACKGROUND
    for path in (result.voice_path, result.background_path):
        info = sf.info(str(path))
        assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_16")
        assert info.frames == len(source)

    voice, _ = sf.read(str(result.voice_path), dtype="float32")
    background, _ = sf.read(str(result.background_path), dtype="float32")
    inner = slice(2400, -2400)  # ignora 50 ms nas pontas do arquivo (borda da reamostragem)
    np.testing.assert_allclose(voice[inner], 0.25 * source[inner], atol=5e-3)
    np.testing.assert_allclose(background[inner], 0.75 * source[inner], atol=5e-3)


def test_separate_converts_other_rates_and_mono(tmp_path: Path) -> None:
    source = sine(5.0, 44100, channels=1)
    audio_path = write_input(tmp_path / "audio.wav", source, rate=44100)
    result = separator(Loader()).separate(
        audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken()
    )
    info = sf.info(str(result.voice_path))
    assert (info.samplerate, info.channels) == (48000, 2)
    assert info.frames == round(len(source) * 48000 / 44100)


def test_progress_goes_from_zero_to_one(tmp_path: Path) -> None:
    audio_path = write_input(tmp_path / "audio.wav", sine(10.0, 48000))
    progress: list[float] = []
    separator(Loader()).separate(audio_path, tmp_path, Device.CPU, progress.append, CancelToken())
    assert progress[0] == 0.0
    assert progress[-1] == 1.0
    assert progress == sorted(progress)
    assert len(progress) == 1 + 4  # 10 s em trechos de 3 s com 0,5 s de sobreposição


GPU_FAILURES = [
    pytest.param(torch.cuda.OutOfMemoryError("CUDA out of memory (simulado)"), id="oom"),
    pytest.param(RuntimeError("CUDA error: no kernel image is available"), id="kernel"),
    pytest.param(AssertionError("Torch not compiled with CUDA enabled"), id="sem-cuda"),
]


@pytest.mark.parametrize("failure", GPU_FAILURES)
def test_any_gpu_failure_falls_back_to_cpu(
    failure: Exception,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    model = FakeStemModel(failures={"cuda": failure})
    audio_path = write_input(tmp_path / "audio.wav", sine(10.0, 48000))
    engine = separator(Loader(model))

    result = engine.separate(audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken())

    assert result.voice_path.exists()
    # Tenta a GPU uma vez, refaz o mesmo trecho na CPU e segue na CPU até o fim.
    assert model.devices == ["cuda", "cpu", "cpu", "cpu", "cpu"]
    assert emptied == [True]
    assert engine.last_device is Device.CPU
    assert engine.last_fallback_reason is not None
    assert "CPU" in engine.last_fallback_reason
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert str(failure) in warnings[0].getMessage()


def test_out_of_memory_reason_is_explicit(tmp_path: Path) -> None:
    model = FakeStemModel(failures={"cuda": torch.cuda.OutOfMemoryError("CUDA out of memory")})
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    engine = separator(Loader(model))
    engine.separate(audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken())
    assert engine.last_fallback_reason is not None
    assert "faltou memória na GPU" in engine.last_fallback_reason


def test_gpu_failure_in_a_later_chunk_continues_on_cpu(tmp_path: Path) -> None:
    model = FakeStemModel(failures={"cuda": RuntimeError("CUDA error")}, successes_before_failure=1)
    audio_path = write_input(tmp_path / "audio.wav", sine(10.0, 48000))
    engine = separator(Loader(model))
    engine.separate(audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken())
    assert model.devices == ["cuda", "cuda", "cpu", "cpu", "cpu"]
    assert engine.last_device is Device.CPU


def test_fallback_survives_broken_empty_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> None:
        raise RuntimeError("CUDA driver error")

    monkeypatch.setattr(torch.cuda, "empty_cache", broken)
    model = FakeStemModel(failures={"cuda": RuntimeError("CUDA error")})
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    result = separator(Loader(model)).separate(
        audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken()
    )
    assert result.voice_path.exists()


@pytest.mark.parametrize("device", [Device.CUDA, Device.CPU])
def test_success_reports_device_without_fallback(device: Device, tmp_path: Path) -> None:
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    engine = separator(Loader())
    engine.separate(audio_path, tmp_path, device, ignore_progress, CancelToken())
    assert engine.last_device is device
    assert engine.last_fallback_reason is None


def test_failure_on_cpu_becomes_separation_error(tmp_path: Path) -> None:
    model = FakeStemModel(failures={"cpu": torch.cuda.OutOfMemoryError("sem memória")})
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    with pytest.raises(SeparationError):
        separator(Loader(model)).separate(
            audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken()
        )


def test_gpu_and_cpu_failing_becomes_separation_error(tmp_path: Path) -> None:
    model = FakeStemModel(
        failures={"cuda": RuntimeError("CUDA error"), "cpu": RuntimeError("falha na CPU")}
    )
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    with pytest.raises(SeparationError) as info:
        separator(Loader(model)).separate(
            audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken()
        )
    assert info.value.detail == "RuntimeError: falha na CPU"
    assert model.devices == ["cuda", "cpu"]
    assert not (tmp_path / config.OUTPUT_VOICE).exists()


def test_cancel_during_gpu_run_does_not_fall_back(tmp_path: Path) -> None:
    model = FakeStemModel()
    audio_path = write_input(tmp_path / "audio.wav", sine(10.0, 48000))
    token = CancelToken()
    engine = separator(Loader(model))

    def cancel_after_first_chunk(fraction: float) -> None:
        if fraction > 0:
            token.cancel()

    with pytest.raises(ProcessingCancelled):
        engine.separate(audio_path, tmp_path, Device.CUDA, cancel_after_first_chunk, token)
    assert model.devices == ["cuda"]
    assert engine.last_device is Device.CUDA
    assert engine.last_fallback_reason is None


def test_cancel_between_chunks_removes_outputs(tmp_path: Path) -> None:
    model = FakeStemModel()
    audio_path = write_input(tmp_path / "audio.wav", sine(10.0, 48000))
    token = CancelToken()

    def cancel_after_first_chunk(fraction: float) -> None:
        if fraction > 0:
            token.cancel()

    with pytest.raises(ProcessingCancelled):
        separator(Loader(model)).separate(
            audio_path, tmp_path, Device.CPU, cancel_after_first_chunk, token
        )
    assert len(model.devices) == 1
    assert not (tmp_path / config.OUTPUT_VOICE).exists()
    assert not (tmp_path / config.OUTPUT_BACKGROUND).exists()


def test_cancel_before_start_does_not_load_model(tmp_path: Path) -> None:
    loader = Loader()
    token = CancelToken()
    token.cancel()
    with pytest.raises(ProcessingCancelled):
        separator(loader).separate(tmp_path / "a.wav", tmp_path, Device.CPU, ignore_progress, token)
    assert loader.calls == 0


def test_model_failure_becomes_separation_error_and_cleans_up(tmp_path: Path) -> None:
    model = FakeStemModel(error=RuntimeError("falha interna"))
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    with pytest.raises(SeparationError) as info:
        separator(Loader(model)).separate(
            audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken()
        )
    assert info.value.user_message == "Não foi possível separar a voz do fundo."
    assert info.value.detail is not None
    assert "falha interna" in info.value.detail
    assert not (tmp_path / config.OUTPUT_VOICE).exists()
    assert not (tmp_path / config.OUTPUT_BACKGROUND).exists()


def test_model_load_failure_mentions_internet(tmp_path: Path) -> None:
    loader = Loader(error=OSError("sem conexão"))
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    with pytest.raises(SeparationError) as info:
        separator(loader).separate(audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken())
    assert "internet" in info.value.user_message
    assert info.value.detail == "OSError: sem conexão"


def test_missing_input_becomes_separation_error(tmp_path: Path) -> None:
    with pytest.raises(SeparationError):
        separator(Loader()).separate(
            tmp_path / "nao_existe.wav", tmp_path, Device.CPU, ignore_progress, CancelToken()
        )


def test_empty_audio_raises(tmp_path: Path) -> None:
    audio_path = write_input(tmp_path / "audio.wav", np.zeros((0, 2), dtype=np.float32))
    with pytest.raises(SeparationError, match="vazio"):
        separator(Loader()).separate(
            audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken()
        )


def test_model_is_loaded_once_per_instance(tmp_path: Path) -> None:
    loader = Loader()
    engine = separator(loader)
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    assert loader.calls == 0  # lazy: nada é carregado ao criar o motor
    for _ in range(2):
        engine.separate(audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken())
    assert loader.calls == 1


@pytest.mark.parametrize(("available", "expected"), [(True, "cuda"), (False, "cpu")])
def test_auto_device_follows_torch(
    available: bool, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    model = FakeStemModel()
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    separator(Loader(model)).separate(
        audio_path, tmp_path, Device.AUTO, ignore_progress, CancelToken()
    )
    assert model.devices == [expected]


# --- release ---------------------------------------------------------------------------


def test_release_discards_model_and_next_call_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    loader = Loader()
    engine = separator(loader)
    audio = write_input(tmp_path / "a.wav", sine(1.0, 48000))
    engine.release()  # antes de qualquer uso: nada a fazer
    assert emptied == []
    engine.separate(audio, tmp_path, Device.CPU, ignore_progress, CancelToken())
    engine.separate(audio, tmp_path, Device.CPU, ignore_progress, CancelToken())
    assert loader.calls == 1  # modelo reaproveitado entre chamadas
    engine.release()
    engine.release()  # chamar de novo não dá erro
    assert emptied == [True]
    engine.separate(audio, tmp_path, Device.CPU, ignore_progress, CancelToken())
    assert loader.calls == 2


# --- Download do modelo na primeira vez -------------------------------------------------


def test_bag_signatures() -> None:
    assert demucs.bag_signatures("models: ['955717e8']\n") == ["955717e8"]
    assert demucs.bag_signatures("models: [a1, b2]\nweights: [[1, 1], [1, 1]]\n") == ["a1", "b2"]
    assert demucs.bag_signatures("- lista\n") == []
    assert demucs.bag_signatures("models: nada\n") == []


def test_model_cache_check_follows_the_hub_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    repo = "adefossez/HTDemucs"
    assert not demucs.is_demucs_model_cached("htdemucs")
    add_to_hub_cache(repo, {"htdemucs.yaml": "models: ['955717e8']\n"})
    assert not demucs.is_demucs_model_cached("htdemucs")  # só a definição, sem os pesos
    add_to_hub_cache(repo, {"955717e8.safetensors": "pesos"})
    assert demucs.is_demucs_model_cached("htdemucs")


def test_model_cache_check_requires_every_model_of_the_bag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    add_to_hub_cache(
        "adefossez/HTDemucs-ft",
        {"htdemucs_ft.yaml": "models: [a1, b2]\n", "a1.safetensors": "pesos"},
    )
    assert not demucs.is_demucs_model_cached("htdemucs_ft")


def test_pending_download_when_the_model_is_not_on_disk() -> None:
    engine = DemucsSeparator(model_loader=Loader(), is_model_cached=lambda: False)
    assert engine.pending_download() == ModelDownload("Demucs htdemucs", 84)


def test_no_pending_download_when_cached_or_loaded(tmp_path: Path) -> None:
    assert (
        DemucsSeparator(model_loader=Loader(), is_model_cached=lambda: True).pending_download()
        is None
    )
    engine = DemucsSeparator(
        model_loader=Loader(), chunk_seconds=3.0, overlap_seconds=0.5, is_model_cached=lambda: False
    )
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    engine.separate(audio_path, tmp_path, Device.CPU, ignore_progress, CancelToken())
    assert engine.pending_download() is None


def test_failed_cache_check_never_blocks_the_step() -> None:
    def broken() -> bool:
        raise OSError("cache ilegível")

    assert DemucsSeparator(model_loader=Loader(), is_model_cached=broken).pending_download() is None


def test_offline_first_download_is_a_clear_error(tmp_path: Path) -> None:
    offline = urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))
    audio_path = write_input(tmp_path / "audio.wav", sine(1.0, 48000))
    with pytest.raises(ModelDownloadError) as info:
        separator(Loader(error=offline)).separate(
            audio_path, tmp_path, Device.CUDA, ignore_progress, CancelToken()
        )
    assert info.value.user_message == (
        "Sem conexão para baixar o modelo Demucs htdemucs. "
        "Conecte-se à internet uma vez para concluir a instalação."
    )
    assert not (tmp_path / config.OUTPUT_VOICE).exists()
