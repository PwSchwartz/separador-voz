"""Testes da integração com o cache, o logging e os downloads do Hugging Face Hub."""

import itertools
import logging
import socket
import urllib.error
from collections.abc import Iterator
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from separador import config
from separador.engines.model_cache import (
    cached_hub_file,
    is_connection_error,
    offline_error,
    route_huggingface_logs,
)
from separador.errors import ModelDownloadError
from tests.hub_cache import add_to_hub_cache, use_temporary_models_dir


@pytest.fixture
def hf_logger() -> Iterator[logging.Logger]:
    logger = logging.getLogger(config.HUGGINGFACE_LOGGER)
    handlers = list(logger.handlers)
    yield logger
    logger.handlers = handlers


def test_huggingface_stderr_handler_is_removed(hf_logger: logging.Logger) -> None:
    own_stderr = logging.StreamHandler()
    log_file = logging.FileHandler  # subclasse de StreamHandler: não é removida
    other = logging.NullHandler()
    hf_logger.addHandler(own_stderr)
    hf_logger.addHandler(other)
    route_huggingface_logs()
    route_huggingface_logs()  # idempotente
    assert own_stderr not in hf_logger.handlers
    assert other in hf_logger.handlers
    assert issubclass(log_file, logging.StreamHandler)


def test_handler_installed_on_import_is_removed(hf_logger: logging.Logger) -> None:
    # O huggingface_hub instala o handler ao importar utils.logging; a função cuida disso.
    route_huggingface_logs()
    assert not [h for h in hf_logger.handlers if type(h) is logging.StreamHandler]


# --- Download sem conexão e consulta ao cache ------------------------------------------


def chained(*errors: BaseException) -> BaseException:
    """Encadeia as exceções como `raise errors[i] from errors[i + 1]`."""
    for outer, cause in itertools.pairwise(errors):
        outer.__cause__ = cause
    return errors[0]


def implicit_context(outer: BaseException, inner: BaseException) -> BaseException:
    """Exceção lançada durante o tratamento de outra (sem `from`)."""
    outer.__context__ = inner
    return outer


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
        chained(RuntimeError("legado"), urllib.error.URLError(ConnectionRefusedError("recusada"))),
        chained(
            LocalEntryNotFoundError("cannot find the requested files"),
            RuntimeError("ConnectError"),
            socket.gaierror(11001, "getaddrinfo failed"),
        ),
        chained(RuntimeError("falha ao carregar"), ConnectionRefusedError("recusada")),
        implicit_context(ValueError("depois"), TimeoutError("tempo esgotado")),
        ConnectionResetError("conexão caiu"),
    ],
    ids=[
        "demucs-dns",
        "urllib-recusada",
        "hub-sem-cache",
        "recusada",
        "timeout-implicito",
        "reset",
    ],
)
def test_connection_errors_are_recognized_anywhere_in_the_chain(error: BaseException) -> None:
    assert is_connection_error(error)


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("unknown url type: https"),
        chained(RuntimeError("falha"), urllib.error.URLError("unknown url type: https")),
        OSError("disco cheio"),
        PermissionError("acesso negado"),
        chained(RuntimeError("falha"), ValueError("arquivo corrompido")),
    ],
    ids=["url-sem-https", "url-sem-https-encadeado", "oserror", "permissao", "cadeia-sem-rede"],
)
def test_other_failures_are_not_connection_errors(error: BaseException) -> None:
    assert not is_connection_error(error)


def test_cyclic_chain_does_not_loop_forever() -> None:
    first, second = RuntimeError("a"), ValueError("b")
    first.__cause__ = second
    second.__context__ = first
    assert not is_connection_error(first)


def test_offline_error_message() -> None:
    error = offline_error("Whisper small", urllib.error.URLError("getaddrinfo failed"))
    assert isinstance(error, ModelDownloadError)
    assert error.user_message == (
        "Sem conexão para baixar o modelo Whisper small. "
        "Conecte-se à internet uma vez para concluir a instalação."
    )
    assert error.detail is not None
    assert "URLError" in error.detail


def test_cached_hub_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    assert cached_hub_file("org/modelo", "pesos.bin") is None
    snapshot = add_to_hub_cache("org/modelo", {"pesos.bin": "x"})
    assert cached_hub_file("org/modelo", "pesos.bin") == snapshot / "pesos.bin"
    assert cached_hub_file("org/modelo", "outro.bin") is None
