"""Testes da integração com o cache, o logging e os downloads do Hugging Face Hub."""

import logging
import urllib.error
from collections.abc import Iterator
from pathlib import Path

import pytest

from separador import config
from separador.engines.model_cache import (
    is_complete,
    offline_error,
    require_model_dir,
    route_huggingface_logs,
)
from separador.errors import ModelDownloadError
from tests.hub_cache import add_to_hub_cache, pin, use_temporary_models_dir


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


def test_offline_error_message() -> None:
    error = offline_error("Whisper small", urllib.error.URLError("getaddrinfo failed"))
    assert isinstance(error, ModelDownloadError)
    assert error.user_message == (
        "Sem conexão para baixar o modelo Whisper small. "
        "Conecte-se à internet uma vez para concluir a instalação."
    )
    assert error.detail is not None
    assert "URLError" in error.detail


def test_only_the_pinned_revision_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    files = {"config.json": b"{}", "pesos.bin": b"12345"}
    pinned = pin("org/modelo", files)
    other = pin("org/modelo", files, revision="f" * 40)
    add_to_hub_cache(other, files)  # a mesma coisa, mas de outra revisão
    assert is_complete(other)
    assert not is_complete(pinned)
    folder = add_to_hub_cache(pinned, files)
    assert is_complete(pinned)
    assert require_model_dir("Modelo X", pinned) == folder


@pytest.mark.parametrize("weights", [None, b"1234", b"123456"], ids=["falta", "menor", "maior"])
def test_incomplete_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weights: bytes | None
) -> None:
    use_temporary_models_dir(monkeypatch, tmp_path)
    pinned = pin("org/modelo", {"config.json": b"{}", "pesos.bin": b"12345"})
    add_to_hub_cache(pinned, {"config.json": b"{}"})
    if weights is not None:
        add_to_hub_cache(pinned, {"pesos.bin": weights})
    assert not is_complete(pinned)
    with pytest.raises(ModelDownloadError, match="Modelo X não está completo") as caught:
        require_model_dir("Modelo X", pinned)
    assert pinned.revision in (caught.value.detail or "")
