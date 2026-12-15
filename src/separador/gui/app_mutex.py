"""Mutex nomeado do Windows que indica que a interface está aberta.

O instalador (diretiva AppMutex do Inno Setup) procura esses nomes para pedir que o
app seja fechado antes de atualizar ou desinstalar. São criados dois: o da sessão e o
"Global\\", que o instalador enxerga mesmo quando o app roda em outra sessão do Windows.
O mutex não impede abrir mais de uma janela; o Windows o libera quando o processo termina.
"""

import logging
import sys
from collections.abc import Sequence

from separador import config

logger = logging.getLogger(__name__)

GLOBAL_PREFIX = "Global\\"


def mutex_names(name: str = config.APP_MUTEX_NAME) -> list[str]:
    """Nomes criados pelo app (e listados no AppMutex do instalador)."""
    return [name, GLOBAL_PREFIX + name]


def create_app_mutex(name: str = config.APP_MUTEX_NAME) -> list[int]:
    """Cria os mutex e devolve os handles, que devem ficar abertos enquanto o app roda.

    Fora do Windows, ou se o Windows recusar, devolve o que conseguiu (o app segue normal).
    """
    if sys.platform != "win32":
        return []
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    handles: list[int] = []
    for mutex_name in mutex_names(name):
        handle = kernel32.CreateMutexW(None, False, mutex_name)
        if handle:
            handles.append(handle)
        else:
            logger.warning(
                "Não foi possível criar o mutex %s (erro %d).", mutex_name, ctypes.get_last_error()
            )
    return handles


def close_app_mutex(handles: Sequence[int]) -> None:
    """Fecha os handles (o Windows também os fecha sozinho quando o processo termina)."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    for handle in handles:
        kernel32.CloseHandle(handle)
