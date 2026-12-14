"""Testes da integração com o cache e o logging do Hugging Face Hub."""

import logging
from collections.abc import Iterator

import pytest

from separador import config
from separador.engines.model_cache import route_huggingface_logs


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
