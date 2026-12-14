"""Integração com o nvidia-smi real (pulado se ele não estiver instalado)."""

from collections.abc import Iterator

import pytest

from separador import hardware
from separador.models import Device, Precision

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    hardware.clear_hardware_cache()
    yield
    hardware.clear_hardware_cache()


def test_detect_hardware_real_data_is_consistent() -> None:
    info = hardware.detect_hardware()
    assert info.gpus, "nvidia-smi existe, mas nenhuma GPU foi lida"
    assert info.cpu_count >= 1
    assert sorted(g.index for g in info.gpus) == list(range(len(info.gpus)))
    for gpu in info.gpus:
        assert gpu.name
        assert gpu.driver_version
        assert gpu.total_vram_gb > 0
        assert 0 <= gpu.free_vram_gb <= gpu.total_vram_gb
    assert info.best_gpu in info.gpus


def test_choose_device_real_torch_uses_gpu() -> None:
    decision = hardware.choose_device(Device.AUTO, Precision.FAST, hardware.detect_hardware())
    assert decision.device is Device.CUDA, decision.reason
