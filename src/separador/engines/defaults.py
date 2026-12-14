"""Registro dos motores padrão.

Importar este módulo não registra nada nem carrega bibliotecas pesadas: o
pipeline ou a CLI chamam register_default_engines(), e cada motor só é
importado (com torch e afins) quando é criado.
"""

from separador.engines.base import Separator
from separador.engines.registry import separators


def register_default_engines() -> None:
    """Registra os motores padrão; chamar de novo não tem efeito."""
    if "demucs" not in separators.names():
        separators.register("demucs", _create_demucs)


def _create_demucs() -> Separator:
    from separador.engines.separators.demucs import DemucsSeparator

    return DemucsSeparator()
