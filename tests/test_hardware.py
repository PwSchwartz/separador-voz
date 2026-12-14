"""Testes unitários da detecção de hardware e da escolha do dispositivo."""

import os
import subprocess
from collections.abc import Iterator
from typing import Any

import pytest

from separador import config, hardware
from separador.models import Device, GpuInfo, HardwareInfo, Precision

ONE_GPU = "0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7956, 621.14\n"
TWO_GPUS = (
    "0, NVIDIA GeForce GTX 1650, 4096, 3900, 551.86\n1, NVIDIA RTX A6000, 49140, 48000, 551.86\n"
)


def gpu_with_vram(total_gb: float, index: int = 0) -> GpuInfo:
    return GpuInfo(
        index=index,
        name="GPU de teste",
        total_vram_gb=total_gb,
        free_vram_gb=total_gb,
        driver_version="1.0",
    )


def hardware_with(*gpus: GpuInfo) -> HardwareInfo:
    return HardwareInfo(gpus=gpus, cpu_count=8)


# --- Parse do CSV -------------------------------------------------------------------


def test_parse_one_gpu() -> None:
    (gpu,) = hardware.parse_nvidia_smi_output(ONE_GPU)
    assert gpu.index == 0
    assert gpu.name == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert gpu.total_vram_gb == pytest.approx(8188 / 1024)
    assert gpu.free_vram_gb == pytest.approx(7956 / 1024)
    assert gpu.driver_version == "621.14"


def test_parse_two_gpus() -> None:
    gpus = hardware.parse_nvidia_smi_output(TWO_GPUS)
    assert [g.index for g in gpus] == [0, 1]
    assert gpus[1].name == "NVIDIA RTX A6000"
    assert gpus[1].total_vram_gb == pytest.approx(49140 / 1024)


@pytest.mark.parametrize("text", ["", "\n", "   \n\n"])
def test_parse_empty(text: str) -> None:
    assert hardware.parse_nvidia_smi_output(text) == ()


def test_parse_name_with_comma() -> None:
    (gpu,) = hardware.parse_nvidia_smi_output("0, Placa, Modelo X, 2048, 1024, 500.1")
    assert gpu.name == "Placa, Modelo X"
    assert gpu.total_vram_gb == 2.0


@pytest.mark.parametrize(
    "bad_line",
    [
        "0, GPU sem colunas suficientes, 4096",  # poucas colunas
        "x, GPU, 4096, 4000, 1.0",  # índice não numérico
        "0, GPU, [N/A], 4000, 1.0",  # VRAM não numérica
        "0, GPU, -4096, 4000, 1.0",  # VRAM negativa
    ],
)
def test_parse_skips_malformed_lines_with_warning(
    bad_line: str, caplog: pytest.LogCaptureFixture
) -> None:
    gpus = hardware.parse_nvidia_smi_output(f"{bad_line}\n{ONE_GPU}")
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert "ignorada" in caplog.text


def test_nvidia_smi_args() -> None:
    args = hardware.build_nvidia_smi_args()
    assert args[0] == "nvidia-smi"
    assert "--query-gpu=index,name,memory.total,memory.free,driver_version" in args
    assert "--format=csv,noheader,nounits" in args


# --- detect_hardware com subprocess simulado ----------------------------------------


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    hardware.clear_hardware_cache()
    yield
    hardware.clear_hardware_cache()


class FakeRun:
    """Substituto de subprocess.run: devolve o resultado dado ou lança `error`."""

    def __init__(
        self, stdout: str = "", returncode: int = 0, error: Exception | None = None
    ) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append({"args": args, **kwargs})
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(args, self.returncode, self.stdout, "falhou")


def test_detect_success(monkeypatch: pytest.MonkeyPatch) -> None:
    run = FakeRun(stdout=TWO_GPUS)
    monkeypatch.setattr(subprocess, "run", run)
    info = hardware.detect_hardware()
    assert len(info.gpus) == 2
    assert info.cpu_count >= 1
    call = run.calls[0]
    assert call["timeout"] == config.NVIDIA_SMI_TIMEOUT_SECONDS
    assert call["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


@pytest.mark.parametrize(
    "run",
    [
        FakeRun(error=FileNotFoundError("nvidia-smi")),
        FakeRun(error=subprocess.TimeoutExpired("nvidia-smi", 5)),
        FakeRun(error=PermissionError("acesso negado")),
        FakeRun(stdout=ONE_GPU, returncode=9),
    ],
    ids=["ausente", "timeout", "erro-ao-executar", "codigo-de-erro"],
)
def test_detect_failure_means_no_gpu(
    run: FakeRun, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    monkeypatch.setattr(subprocess, "run", run)
    info = hardware.detect_hardware()
    assert info.gpus == ()
    assert info.best_gpu is None
    assert "nvidia-smi" in caplog.text


def test_detect_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    run = FakeRun(stdout=ONE_GPU)
    monkeypatch.setattr(subprocess, "run", run)
    first = hardware.detect_hardware()
    second = hardware.detect_hardware()
    assert first is second
    assert len(run.calls) == 1


def test_clear_cache_detects_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", FakeRun(stdout=ONE_GPU))
    assert len(hardware.detect_hardware().gpus) == 1
    hardware.clear_hardware_cache()
    monkeypatch.setattr(subprocess, "run", FakeRun(error=FileNotFoundError()))
    assert hardware.detect_hardware().gpus == ()


def test_cpu_count_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", FakeRun(stdout=""))
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert hardware.detect_hardware().cpu_count == 1


# --- choose_device -----------------------------------------------------------------


@pytest.mark.parametrize("precision", list(Precision))
@pytest.mark.parametrize(
    ("delta", "expected"),
    [(0.0, Device.CUDA), (0.5, Device.CUDA), (-0.01, Device.CPU)],
    ids=["no-limite", "acima", "abaixo"],
)
def test_auto_vram_limits(precision: Precision, delta: float, expected: Device) -> None:
    gpu = gpu_with_vram(config.MIN_VRAM_GB[precision] + delta)
    decision = hardware.choose_device(Device.AUTO, precision, hardware_with(gpu))
    assert decision.device is expected
    assert decision.gpu == (gpu if expected is Device.CUDA else None)


def test_auto_insufficient_vram_reason_cites_values() -> None:
    gpu = gpu_with_vram(3.0)
    decision = hardware.choose_device(Device.AUTO, Precision.MAX, hardware_with(gpu))
    assert decision.device is Device.CPU
    assert "3.0 GB" in decision.reason
    assert "6.0 GB" in decision.reason
    assert "máxima" in decision.reason


def test_auto_without_gpu_uses_cpu() -> None:
    decision = hardware.choose_device(Device.AUTO, Precision.FAST, hardware_with())
    assert decision.device is Device.CPU
    assert decision.gpu is None
    assert "Nenhuma GPU NVIDIA" in decision.reason


def test_auto_uses_gpu_with_most_vram() -> None:
    small, big = gpu_with_vram(4.0, index=0), gpu_with_vram(24.0, index=1)
    decision = hardware.choose_device(Device.AUTO, Precision.MAX, hardware_with(small, big))
    assert decision.device is Device.CUDA
    assert decision.gpu == big
    assert "24.0 GB" in decision.reason


def test_cuda_requested_with_enough_vram() -> None:
    gpu = gpu_with_vram(8.0)
    decision = hardware.choose_device(Device.CUDA, Precision.BALANCED, hardware_with(gpu))
    assert decision.device is Device.CUDA


@pytest.mark.parametrize(
    "hw", [hardware_with(), hardware_with(gpu_with_vram(1.0))], ids=["sem-gpu", "pouca-vram"]
)
def test_cuda_requested_falls_back_to_cpu_with_warning(
    hw: HardwareInfo, caplog: pytest.LogCaptureFixture
) -> None:
    decision = hardware.choose_device(Device.CUDA, Precision.FAST, hw)
    assert decision.device is Device.CPU
    assert "A GPU foi pedida" in decision.reason
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_cpu_requested() -> None:
    decision = hardware.choose_device(Device.CPU, Precision.MAX, hardware_with(gpu_with_vram(24.0)))
    assert decision.device is Device.CPU
    assert decision.gpu is None
    assert decision.reason == "Escolhido pelo usuário."
