"""Gravação e cópia de segurança dos arquivos de dados do usuário (preferências, glossários)."""

import logging
import os
import tempfile
from pathlib import Path

from separador import config

logger = logging.getLogger(__name__)


def write_atomically(path: Path, data: bytes) -> None:
    """Grava num temporário da mesma pasta e só então substitui o arquivo."""
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def back_up_corrupted(path: Path) -> None:
    """Renomeia o arquivo corrompido para .bak (substituindo um .bak anterior)."""
    backup = path.with_name(path.name + config.CORRUPTED_BACKUP_SUFFIX)
    try:
        os.replace(path, backup)
    except OSError as error:
        logger.warning("Não foi possível guardar a cópia %s: %s", backup, error)
    else:
        logger.warning("Cópia do arquivo corrompido guardada em %s.", backup)
