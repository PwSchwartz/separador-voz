"""Detecção de hardware (GPU NVIDIA e CPU) e escolha do dispositivo de processamento.

As GPUs são lidas com o nvidia-smi, que vem junto com o driver da NVIDIA. Sem
nvidia-smi, ou se ele falhar, considera-se que não há GPU e o processamento usa
a CPU. Antes de escolher CUDA, choose_device confirma que o PyTorch consegue
usar a GPU (import lazy do torch, com resultado em cache), porque a placa pode
existir e mesmo assim ser incompatível com o driver ou com a versão do PyTorch.

Atenção para os próximos passos: a decisão de choose_device é apenas a inicial,
baseada na VRAM total. Os motores (passos 1.3 e 1.4) ainda devem tratar falta
de memória na GPU durante o processamento, voltando para a CPU.
"""

import functools
import logging
import os
import subprocess
from types import ModuleType

from separador import config
from separador.errors import InvalidDataError
from separador.models import (
    Device,
    DeviceDecision,
    GpuInfo,
    HardwareInfo,
    Precision,
    TranslationQuality,
)
from separador.processes import creation_flags

logger = logging.getLogger(__name__)

_MIB_PER_GB = 1024


# --- nvidia-smi -------------------------------------------------------------------


def build_nvidia_smi_args() -> list[str]:
    """Argumentos do nvidia-smi para listar as GPUs em CSV, sem cabeçalho e sem unidades."""
    return [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]


def parse_nvidia_smi_output(text: str) -> tuple[GpuInfo, ...]:
    """Interpreta a saída CSV do nvidia-smi; linhas malformadas são ignoradas com aviso."""
    gpus: list[GpuInfo] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        gpu = _parse_gpu_line(line)
        if gpu is None:
            logger.warning("Linha do nvidia-smi ignorada (formato inesperado): %r", line)
        else:
            gpus.append(gpu)
    return tuple(gpus)


def _parse_gpu_line(line: str) -> GpuInfo | None:
    """Uma linha "índice, nome, total MiB, livre MiB, driver"; None se malformada."""
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 5:
        return None
    index, total, free, driver = parts[0], parts[-3], parts[-2], parts[-1]
    name = ", ".join(parts[1:-3])  # o nome pode conter vírgulas
    try:
        return GpuInfo(
            index=int(index),
            name=name,
            total_vram_gb=float(total) / _MIB_PER_GB,
            free_vram_gb=float(free) / _MIB_PER_GB,
            driver_version=driver,
        )
    except (ValueError, InvalidDataError):  # número inválido ou valor negativo
        return None


def _query_gpus() -> tuple[GpuInfo, ...]:
    """Executa o nvidia-smi; qualquer falha resulta em nenhuma GPU (sem exceção)."""
    try:
        result = subprocess.run(
            build_nvidia_smi_args(),
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=config.NVIDIA_SMI_TIMEOUT_SECONDS,
            creationflags=creation_flags(),
            check=False,
        )
    except FileNotFoundError:
        logger.info("nvidia-smi não encontrado: nenhuma GPU NVIDIA disponível.")
        return ()
    except subprocess.TimeoutExpired:
        logger.warning(
            "nvidia-smi não respondeu em %.0f s: GPU ignorada.", config.NVIDIA_SMI_TIMEOUT_SECONDS
        )
        return ()
    except OSError as exc:
        logger.warning("Não foi possível executar o nvidia-smi: %s", exc)
        return ()
    if result.returncode != 0:
        logger.warning(
            "nvidia-smi saiu com código %d: %s", result.returncode, result.stderr.strip()
        )
        return ()
    return parse_nvidia_smi_output(result.stdout)


# --- Detecção (com cache) ---------------------------------------------------------


def detect_hardware() -> HardwareInfo:
    """GPUs NVIDIA e número de CPUs; o resultado fica em cache."""
    return _detect_hardware_cached()


def clear_hardware_cache() -> None:
    """Esquece o resultado guardado de detect_hardware (usado nos testes)."""
    _detect_hardware_cached.cache_clear()
    _torch_cuda_problem.cache_clear()


@functools.cache
def _detect_hardware_cached() -> HardwareInfo:
    hardware = HardwareInfo(gpus=_query_gpus(), cpu_count=os.cpu_count() or 1)
    for gpu in hardware.gpus:
        logger.info(
            "GPU %d: %s, %.1f GB de VRAM (%.1f GB livres), driver %s",
            gpu.index,
            gpu.name,
            gpu.total_vram_gb,
            gpu.free_vram_gb,
            gpu.driver_version,
        )
    logger.info("CPUs disponíveis: %d", hardware.cpu_count)
    return hardware


# --- Escolha do dispositivo -------------------------------------------------------


def choose_device(
    requested: Device, precision: Precision, hardware: HardwareInfo
) -> DeviceDecision:
    """Decide entre CPU e CUDA; nunca lança erro, voltando para a CPU quando preciso."""
    if requested is Device.CPU:
        return DeviceDecision(device=Device.CPU, gpu=None, reason="Escolhido pelo usuário.")
    gpu = hardware.best_gpu
    problem = _gpu_problem(gpu, precision)
    if gpu is not None and problem is None:
        reason = f"Usando a GPU {gpu.name} ({gpu.total_vram_gb:.1f} GB de VRAM)."
        logger.info(reason)
        return DeviceDecision(device=Device.CUDA, gpu=gpu, reason=reason)
    if requested is Device.CUDA:
        reason = f"A GPU foi pedida, mas não pode ser usada: {problem} Usando a CPU."
        logger.warning(reason)
    else:
        reason = f"{problem} Usando a CPU."
        logger.info(reason)
    return DeviceDecision(device=Device.CPU, gpu=None, reason=reason)


def _gpu_problem(gpu: GpuInfo | None, precision: Precision) -> str | None:
    """Motivo pelo qual a GPU não serve para a precisão, ou None se ela serve."""
    if gpu is None:
        return "Nenhuma GPU NVIDIA foi encontrada."
    required = config.MIN_VRAM_GB[precision]
    if gpu.total_vram_gb < required:
        label = config.PRECISION_LABELS[precision]
        return (
            f"A GPU {gpu.name} tem {gpu.total_vram_gb:.1f} GB de VRAM, e a precisão "
            f"{label} precisa de pelo menos {required:.1f} GB."
        )
    torch_problem = _torch_cuda_problem()
    if torch_problem is not None:
        return f"A GPU {gpu.name} foi encontrada, mas {torch_problem}"
    return None


# --- Tradução ---------------------------------------------------------------------


def choose_translation_device(
    requested: Device, quality: TranslationQuality, hardware: HardwareInfo
) -> DeviceDecision:
    """Decide entre CPU e CUDA para traduzir; nunca lança erro.

    É uma decisão à parte de choose_device: o modelo é outro, com outra exigência de VRAM,
    e não usa o PyTorch, cuja incompatibilidade com a placa não atrapalha aqui.
    """
    if requested is Device.CPU:
        return DeviceDecision(device=Device.CPU, gpu=None, reason="Escolhido pelo usuário.")
    gpu = hardware.best_gpu
    required = config.TRANSLATION_MIN_VRAM_GB[quality]
    if gpu is None:
        reason = "Nenhuma GPU NVIDIA foi encontrada."
    elif gpu.total_vram_gb < required:
        reason = (
            f"A GPU {gpu.name} tem {gpu.total_vram_gb:.1f} GB de VRAM, e a tradução "
            f"{config.TRANSLATION_QUALITY_LABELS[quality]} precisa de pelo menos {required:.0f} GB."
        )
    else:
        reason = f"Usando a GPU {gpu.name} ({gpu.total_vram_gb:.1f} GB de VRAM)."
        return DeviceDecision(device=Device.CUDA, gpu=gpu, reason=reason)
    return DeviceDecision(device=Device.CPU, gpu=None, reason=reason)


def natural_translation_problem(requested: Device, hardware: HardwareInfo) -> str | None:
    """Por que a "tradução natural" não está disponível, ou None se está.

    Na CPU o modelo maior até funciona, mas é lento demais para ser oferecido.
    """
    if requested is Device.CPU:
        return "A tradução natural exige a GPU, e o processamento está na CPU."
    decision = choose_translation_device(requested, TranslationQuality.NATURAL, hardware)
    return None if decision.device is Device.CUDA else decision.reason


# --- Compatibilidade do PyTorch com a GPU -----------------------------------------

_INCOMPATIBLE = "não é compatível com esta versão. Atualize o driver da NVIDIA."


@functools.cache
def _torch_cuda_problem() -> str | None:
    """Por que o PyTorch não consegue usar a GPU (fim de frase), ou None se consegue."""
    try:
        torch = _import_torch()
    except ImportError as exc:
        logger.warning("PyTorch indisponível: %s", exc)
        return "o PyTorch não está instalado. Reinstale o aplicativo."
    if torch.version.cuda is None:
        logger.warning("PyTorch %s foi instalado sem suporte a CUDA.", torch.__version__)
        return "esta instalação do PyTorch não tem suporte a CUDA. Reinstale o aplicativo."
    if not torch.cuda.is_available():
        logger.warning("torch.cuda.is_available() é False (CUDA %s).", torch.version.cuda)
        return _INCOMPATIBLE
    try:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
    except Exception as exc:  # o PyTorch lança tipos variados conforme a falha
        logger.warning("Falha na alocação de teste na GPU: %s", exc)
        return _INCOMPATIBLE
    return None


def _import_torch() -> ModuleType:
    """Importa o torch só quando preciso (ele demora para carregar)."""
    import torch

    return torch
