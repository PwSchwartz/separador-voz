"""Utilidades comuns para executar programas externos."""

import subprocess


def creation_flags() -> int:
    """CREATE_NO_WINDOW no Windows (não abre console na v2); 0 nos outros sistemas."""
    flag: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return flag
