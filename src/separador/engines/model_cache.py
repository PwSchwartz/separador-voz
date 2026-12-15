"""Pasta onde os motores guardam os modelos baixados do Hugging Face Hub."""

import logging
import socket
import urllib.error
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from separador import config
from separador.errors import ModelDownloadError

logger = logging.getLogger(__name__)

OFFLINE_MESSAGE = (
    "Sem conexão para baixar o modelo {model}. "
    "Conecte-se à internet uma vez para concluir a instalação."
)

# Falhas de rede que aparecem na cadeia de exceções de um download (DNS, recusa, tempo
# esgotado). O httpx do huggingface_hub as encadeia; o urllib do demucs as guarda em
# URLError.reason. Um URLError por outro motivo (ex.: "unknown url type") não é falta de rede.
_NETWORK_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    socket.gaierror,
)


def huggingface_cache_dir() -> Path:
    """Cache do Hugging Face Hub dentro de MODELS_DIR."""
    return config.MODELS_DIR / "huggingface"


def use_models_dir() -> None:
    """Faz o Hugging Face Hub baixar e procurar os modelos em MODELS_DIR.

    O huggingface_hub lê constants.HF_HUB_CACHE a cada download, então basta
    ajustá-la antes de carregar um modelo. Vale para o processo inteiro.
    """
    import huggingface_hub.constants

    cache = huggingface_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    huggingface_hub.constants.HF_HUB_CACHE = str(cache)
    route_huggingface_logs()


def route_huggingface_logs() -> None:
    """Faz os avisos do huggingface_hub passarem só pelo logging do aplicativo.

    A biblioteca instala um handler próprio que escreve direto no stderr; sem ele, os
    registros seguem para o logger raiz (arquivo de log e console, conforme a interface).
    """
    # O handler é instalado quando este módulo é importado: importá-lo antes garante
    # que ele já exista aqui e não apareça depois.
    import huggingface_hub.utils.logging  # noqa: F401

    hf_logger = logging.getLogger(config.HUGGINGFACE_LOGGER)
    for handler in list(hf_logger.handlers):
        if type(handler) is logging.StreamHandler:
            hf_logger.removeHandler(handler)


def cached_hub_file(repo_id: str, filename: str) -> Path | None:
    """Arquivo do repositório já baixado para o cache em MODELS_DIR (sem acessar a rede)."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo_id, filename, cache_dir=str(huggingface_cache_dir()))
    return Path(found) if isinstance(found, str) else None


def are_cached(repo_id: str, filenames: Sequence[str]) -> bool:
    """True se todos os arquivos do repositório já estão em MODELS_DIR (consulta só o disco)."""
    return all(cached_hub_file(repo_id, name) is not None for name in filenames)


@contextmanager
def hub_offline(offline: bool) -> Iterator[None]:
    """Com `offline`, o huggingface_hub usa só o disco durante o bloco.

    Mesmo com o modelo baixado, ele consulta o servidor a cada arquivo; sem internet,
    cada consulta pode esperar o prazo inteiro.
    """
    from huggingface_hub import constants

    previous = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = offline or previous
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = previous


def is_connection_error(exc: BaseException) -> bool:
    """True se a falha (ou alguma causa encadeada a ela) for falta de conexão com a internet.

    Inclui o LocalEntryNotFoundError do huggingface_hub: o modelo não está no cache e o
    Hub não pôde ser consultado.
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (*_NETWORK_ERRORS, LocalEntryNotFoundError)):
            return True
        seen.add(id(current))
        current = _next_in_chain(current)
    return False


def _next_in_chain(exc: BaseException) -> BaseException | None:
    """Causa da falha: o motivo guardado no URLError ou a exceção encadeada."""
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        return exc.reason
    return exc.__cause__ or exc.__context__


def offline_error(model: str, exc: BaseException) -> ModelDownloadError:
    """Erro mostrado quando o primeiro download do modelo falha por falta de conexão."""
    return ModelDownloadError(
        OFFLINE_MESSAGE.format(model=model), detail=f"{type(exc).__name__}: {exc}"
    )
