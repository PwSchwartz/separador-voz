"""Volta para a CPU quando a GPU falha: classificação do erro e motivo para o usuário.

Os motores tentam a GPU e, diante de qualquer falha dela (falta de memória, DLL
ausente, erro de inicialização do CUDA), seguem na CPU. O motivo devolvido aqui
é mostrado ao usuário; o detalhe técnico vai para o log.
"""

from separador.errors import HardwareError, SeparadorError

_OUT_OF_MEMORY_MARKERS = (
    "out of memory",
    "cublas_status_alloc_failed",
    "cudaerrormemoryallocation",
    # Vulkan (llama.cpp)
    "erroroutofdevicememory",
    "device memory allocation of size",
)


def _causes(exc: BaseException) -> list[BaseException]:
    """O erro e a cadeia de causas (raise ... from ...), sem repetir."""
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def is_cuda_out_of_memory(exc: BaseException) -> bool:
    """Indica se o erro (ou uma causa dele) é falta de memória na GPU."""
    return any(
        isinstance(cause, (RuntimeError, MemoryError, SeparadorError))
        and any(marker in str(cause).lower() for marker in _OUT_OF_MEMORY_MARKERS)
        for cause in _causes(exc)
    )


def gpu_fallback_reason(exc: BaseException) -> str:
    """Motivo, em português, de o processamento ter ido para a CPU."""
    if is_cuda_out_of_memory(exc):
        cause = "faltou memória na GPU"
    elif any(isinstance(cause, HardwareError) for cause in _causes(exc)):
        cause = "faltam bibliotecas de GPU do aplicativo"
    else:
        cause = "a GPU apresentou um erro"
    return f"Não foi possível usar a GPU ({cause}); o processamento continuou na CPU, mais lento."


def describe_exception(exc: BaseException) -> str:
    """Descrição técnica para o log: tipo, mensagem e detalhe de cada causa."""
    parts = []
    for cause in _causes(exc):
        text = f"{type(cause).__name__}: {cause}"
        if isinstance(cause, SeparadorError) and cause.detail and cause.detail not in text:
            text += f" ({cause.detail})"
        parts.append(text)
    return " <- ".join(parts)
