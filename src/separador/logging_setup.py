"""Configuração do logging do aplicativo (console e arquivo rotativo)."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from separador import config

# Nomes que identificam os handlers criados aqui, para não duplicá-los.
_CONSOLE_HANDLER_NAME = "separador.console"
_FILE_HANDLER_NAME = "separador.file"


def configure_logging(level: int = logging.INFO, log_dir: Path | None = None) -> Path | None:
    """Configura o logger raiz e devolve o caminho do arquivo de log, se houver.

    Pode ser chamada mais de uma vez: os handlers criados antes são substituídos.
    """
    root = logging.getLogger()
    root.setLevel(level)
    _remove_own_handlers(root)
    root.addHandler(_console_handler())
    if log_dir is None:
        return None
    log_path = log_dir / config.LOG_FILENAME
    root.addHandler(_file_handler(log_path))
    return log_path


def _remove_own_handlers(logger: logging.Logger) -> None:
    """Remove e fecha os handlers criados por configure_logging."""
    for handler in list(logger.handlers):
        if handler.get_name() in (_CONSOLE_HANDLER_NAME, _FILE_HANDLER_NAME):
            logger.removeHandler(handler)
            handler.close()


def _console_handler() -> logging.Handler:
    handler = logging.StreamHandler()
    handler.set_name(_CONSOLE_HANDLER_NAME)
    handler.setFormatter(logging.Formatter(config.LOG_CONSOLE_FORMAT))
    return handler


def _file_handler(log_path: Path) -> logging.Handler:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_path,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.set_name(_FILE_HANDLER_NAME)
    handler.setFormatter(logging.Formatter(config.LOG_FILE_FORMAT))
    return handler
