"""Utilidades comuns para executar programas externos."""

import ctypes
import logging
import subprocess
import sys
from collections.abc import Callable
from ctypes import wintypes
from typing import Any

logger = logging.getLogger(__name__)

_JOB_EXTENDED_LIMIT_INFORMATION = 9
_JOB_LIMIT_KILL_ON_CLOSE = 0x2000


def creation_flags() -> int:
    """CREATE_NO_WINDOW no Windows (não abre console na v2); 0 nos outros sistemas."""
    flag: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return flag


def end_with_app(process: "subprocess.Popen[Any]") -> Callable[[], None]:
    """Faz o Windows encerrar `process` se o aplicativo terminar de qualquer jeito.

    Sem isso, um programa aberto em segundo plano continuaria vivo, ocupando a GPU, depois
    de o aplicativo travar ou ser encerrado pelo Gerenciador de Tarefas. Devolve a função
    que solta o vínculo, a ser chamada quando o processo já terminou. Uma falha aqui só vai
    para o log: o processo funciona do mesmo jeito.
    """
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    if platform != "win32":
        return lambda: None
    kernel32 = _kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    limits = _ExtendedLimits()
    limits.basic.limit_flags = _JOB_LIMIT_KILL_ON_CLOSE
    handle = wintypes.HANDLE(int(getattr(process, "_handle", 0)))
    linked = (
        bool(job)
        and kernel32.SetInformationJobObject(
            job, _JOB_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        )
        and kernel32.AssignProcessToJobObject(job, handle)
    )
    if not linked:
        logger.warning("Processo %d sem vínculo com o aplicativo.", process.pid)
    return lambda: kernel32.CloseHandle(job) if job else None


class _BasicLimits(ctypes.Structure):
    """JOBOBJECT_BASIC_LIMIT_INFORMATION."""

    _fields_ = [
        ("per_process_user_time_limit", ctypes.c_int64),
        ("per_job_user_time_limit", ctypes.c_int64),
        ("limit_flags", wintypes.DWORD),
        ("minimum_working_set_size", ctypes.c_size_t),
        ("maximum_working_set_size", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

    _fields_ = [
        ("basic", _BasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory_used", ctypes.c_size_t),
        ("peak_job_memory_used", ctypes.c_size_t),
    ]


def _kernel32() -> Any:
    """kernel32 com os tipos declarados: sem eles, os handles seriam cortados em 32 bits."""
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    library.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    library.CreateJobObjectW.restype = wintypes.HANDLE
    library.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    library.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    library.CloseHandle.argtypes = [wintypes.HANDLE]
    return library
