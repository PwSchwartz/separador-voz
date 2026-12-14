"""Testes da classificação de falhas da GPU e do motivo mostrado ao usuário."""

import pytest
import torch

from separador.engines.gpu_fallback import (
    describe_exception,
    gpu_fallback_reason,
    is_cuda_out_of_memory,
)
from separador.errors import HardwareError, TranscriptionError


def chained(outer: Exception, cause: Exception) -> Exception:
    """`outer` lançado a partir de `cause` (raise outer from cause)."""
    try:
        try:
            raise cause
        except Exception as inner:
            raise outer from inner
    except Exception as exc:
        return exc


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("CUDA failed with error out of memory"), True),
        (RuntimeError("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED"), True),
        (torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"), True),
        (RuntimeError("Library cublas64_12.dll is not found"), False),
        (ValueError("out of memory"), False),
    ],
)
def test_is_cuda_out_of_memory(error: Exception, expected: bool) -> None:
    assert is_cuda_out_of_memory(error) is expected


def test_out_of_memory_found_in_cause_chain() -> None:
    error = chained(TranscriptionError("Falhou."), RuntimeError("CUDA out of memory"))
    assert is_cuda_out_of_memory(error)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("CUDA out of memory"), "faltou memória na GPU"),
        (HardwareError("Bibliotecas ausentes."), "faltam bibliotecas de GPU do aplicativo"),
        (RuntimeError("no kernel image is available"), "a GPU apresentou um erro"),
    ],
)
def test_gpu_fallback_reason(error: Exception, expected: str) -> None:
    reason = gpu_fallback_reason(error)
    assert reason == (
        f"Não foi possível usar a GPU ({expected}); o processamento continuou na CPU, mais lento."
    )


def test_describe_exception_includes_chain_and_detail() -> None:
    error = chained(TranscriptionError("Falhou.", detail="modelo small"), OSError("disco cheio"))
    assert describe_exception(error) == (
        "TranscriptionError: Falhou. (modelo small) <- OSError: disco cheio"
    )
