"""Testes do mutex nomeado que o instalador usa para detectar o app aberto."""

import ctypes
import sys
import uuid

import pytest

from separador import config
from separador.gui.app_mutex import close_app_mutex, create_app_mutex, mutex_names

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="mutex nomeado é do Windows")

SYNCHRONIZE = 0x00100000


def is_open(name: str) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenMutexW.restype = ctypes.c_void_p
    kernel32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenMutexW(SYNCHRONIZE, False, name)
    if not handle:
        return False
    kernel32.CloseHandle(handle)
    return True


def test_names_are_the_session_and_the_global_ones() -> None:
    assert mutex_names() == [config.APP_MUTEX_NAME, "Global\\" + config.APP_MUTEX_NAME]


def test_mutex_exists_while_open_and_disappears_when_closed() -> None:
    name = f"SeparadorTeste.{uuid.uuid4().hex}"  # nunca o nome real: o app pode estar aberto
    handles = create_app_mutex(name)
    try:
        assert len(handles) == 2
        assert all(is_open(mutex) for mutex in mutex_names(name))
    finally:
        close_app_mutex(handles)
    assert not any(is_open(mutex) for mutex in mutex_names(name))


def test_creating_twice_is_harmless() -> None:
    name = f"SeparadorTeste.{uuid.uuid4().hex}"
    first = create_app_mutex(name)
    second = create_app_mutex(name)  # segunda janela: o Windows devolve o mesmo mutex
    try:
        assert len(second) == 2
    finally:
        close_app_mutex(first + second)
    assert not is_open(name)
