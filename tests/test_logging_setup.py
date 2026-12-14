"""Testes da configuração de logging."""

import logging
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from separador import config
from separador.logging_setup import configure_logging

OWN_HANDLERS = ("separador.console", "separador.file")


def own_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if h.get_name() in OWN_HANDLERS]


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    """Remove os handlers criados no teste e restaura o nível do logger raiz."""
    root = logging.getLogger()
    level = root.level
    yield
    for handler in own_handlers():
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


def test_console_only_returns_none() -> None:
    assert configure_logging() is None
    assert [h.get_name() for h in own_handlers()] == ["separador.console"]


def test_sets_level() -> None:
    configure_logging(level=logging.DEBUG)
    assert logging.getLogger().level == logging.DEBUG


def test_creates_log_dir_and_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs" / "aninhada"
    log_path = configure_logging(log_dir=log_dir)
    assert log_path == log_dir / config.LOG_FILENAME
    assert log_dir.is_dir()

    logging.getLogger("separador.teste").info("mensagem de teste ç")
    for handler in own_handlers():
        handler.flush()

    content = log_path.read_text(encoding="utf-8")
    assert "INFO" in content
    assert "separador.teste" in content
    assert "mensagem de teste ç" in content


def test_file_handler_rotation_settings(tmp_path: Path) -> None:
    configure_logging(log_dir=tmp_path)
    file_handlers = [h for h in own_handlers() if isinstance(h, RotatingFileHandler)]
    assert len(file_handlers) == 1
    assert file_handlers[0].maxBytes == config.LOG_MAX_BYTES
    assert file_handlers[0].backupCount == config.LOG_BACKUP_COUNT


def test_calling_twice_does_not_duplicate_handlers(tmp_path: Path) -> None:
    configure_logging(log_dir=tmp_path)
    configure_logging(log_dir=tmp_path)
    names = sorted(h.get_name() for h in own_handlers())
    assert names == ["separador.console", "separador.file"]


def test_reconfigure_without_dir_removes_file_handler(tmp_path: Path) -> None:
    configure_logging(log_dir=tmp_path)
    configure_logging()
    assert [h.get_name() for h in own_handlers()] == ["separador.console"]


def test_keeps_foreign_handlers() -> None:
    root = logging.getLogger()
    foreign = logging.NullHandler()
    root.addHandler(foreign)
    try:
        configure_logging()
        assert foreign in root.handlers
    finally:
        root.removeHandler(foreign)


def test_custom_console_handler_replaces_default_and_keeps_its_level() -> None:
    custom = logging.StreamHandler()
    custom.setLevel(logging.WARNING)
    configure_logging(console_handler=custom)
    handlers = own_handlers()
    assert handlers == [custom]
    assert custom.level == logging.WARNING
    configure_logging()  # reconfigurar remove o handler personalizado
    assert custom not in logging.getLogger().handlers
