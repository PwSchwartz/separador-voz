"""Pastas de um trabalho: a pasta de saída do vídeo e a pasta de trabalho temporária.

A pasta de saída é `<output_dir>/<nome do vídeo sem extensão>/`. A pasta de
trabalho fica dentro dela (no mesmo disco, para que mover os arquivos finais seja
atômico), oculta, e é apagada no fim do trabalho.
"""

import contextlib
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from separador import config
from separador.errors import InvalidInputError

logger = logging.getLogger(__name__)

_FILE_ATTRIBUTE_HIDDEN = 0x02  # atributo "oculto" da API do Windows


def output_folder_for(output_dir: Path, input_path: Path) -> Path:
    """Pasta de saída de um vídeo: o nome do arquivo sem a extensão."""
    return output_dir / input_path.stem


def prepare_output_folder(folder: Path) -> bool:
    """Cria a pasta (se preciso) e confere se dá para gravar nela.

    Devolve True se a pasta foi criada agora. Lança InvalidInputError se não for
    possível criá-la ou gravar nela.
    """
    created = not folder.exists()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as error:
        raise InvalidInputError(
            f"Não é possível gravar na pasta de saída “{folder}”. Escolha outra pasta "
            "ou verifique as permissões.",
            f"{type(error).__name__}: {error}",
        ) from error
    return created


def create_work_dir(output_folder: Path) -> Path:
    """Cria a pasta de trabalho, oculta, descartando restos de uma execução anterior."""
    work_dir = output_folder / config.WORK_DIRNAME
    if work_dir.exists():
        logger.info("Removendo pasta de trabalho antiga: %s", work_dir)
        remove_tree(work_dir)
    work_dir.mkdir()
    hide(work_dir)
    return work_dir


def cleanup_work_dir(work_dir: Path, keep: bool = False) -> None:
    """Apaga a pasta de trabalho, a menos que `keep` ou KEEP_WORK_FILES peçam para mantê-la."""
    if keep or config.KEEP_WORK_FILES:
        logger.info("Arquivos de trabalho mantidos para depuração em %s", work_dir)
        return
    remove_tree(work_dir)


def remove_tree(path: Path) -> None:
    """Apaga a pasta e o conteúdo; uma falha só gera aviso no log."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Não foi possível apagar %s: %s", path, error)


def remove_if_empty(folder: Path) -> None:
    """Apaga a pasta se ela estiver vazia (por exemplo, criada por um trabalho que falhou)."""
    with contextlib.suppress(OSError):  # não vazia ou já removida: fica como está
        folder.rmdir()


def hide(path: Path) -> None:
    """Marca a pasta como oculta no Windows (nos outros sistemas, o ponto no nome basta)."""
    if sys.platform != "win32":
        return
    import ctypes

    if not ctypes.windll.kernel32.SetFileAttributesW(str(path), _FILE_ATTRIBUTE_HIDDEN):
        logger.debug("Não foi possível ocultar %s.", path)
