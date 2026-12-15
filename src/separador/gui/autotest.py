"""Autoteste da interface (argumento oculto --autoteste).

Abre a janela normalmente, espera a detecção do hardware terminar, confere os recursos
que o Qt carrega de forma dinâmica e as bibliotecas de IA (que podem faltar no app
empacotado) e fecha com código 0, ou 1 se algo faltar ou se a detecção não terminar a
tempo. Serve para verificar o executável sem interação.
"""

import importlib
import logging
from collections.abc import Callable, Sequence

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QIcon, QImageReader
from PySide6.QtWidgets import QWidget

from separador.gui.controller import Controller
from separador.models import HardwareInfo

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1


def missing_resources(translated: bool, icon: QIcon) -> list[str]:
    """Recursos dinâmicos do Qt que não puderam ser carregados (lista vazia se tudo certo)."""
    problems: list[str] = []
    if not translated:
        problems.append("tradução pt_BR do Qt (qtbase_pt_BR.qm)")
    if b"svg" not in QImageReader.supportedImageFormats():
        problems.append("suporte a SVG do Qt (plugin imageformats/qsvg)")
    if icon.pixmap(32, 32).isNull():
        problems.append("ícone do aplicativo (plugin iconengines/qsvgicon)")
    return problems


def missing_modules(modules: Sequence[str]) -> list[str]:
    """Módulos que não puderam ser importados, com o motivo."""
    problems: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # qualquer falha ao importar torna o pacote inutilizável
            problems.append(f"a biblioteca {name} ({type(exc).__name__}: {exc})")
    return problems


class Autotest(QObject):
    """Fecha a janela quando o hardware for detectado e informa o código de saída."""

    def __init__(
        self,
        window: QWidget,
        controller: Controller,
        problems: list[str],
        exit_app: Callable[[int], None],
        timeout_ms: int,
        modules: Sequence[str] = (),
    ) -> None:
        super().__init__(window)
        self._window = window
        self._problems = problems
        self._modules = tuple(modules)
        self._exit_app = exit_app
        self._finished = False
        controller.hardware_ready.connect(self._on_hardware)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timeout)
        self._timer.start(timeout_ms)

    def _on_hardware(self, hardware: object) -> None:
        assert isinstance(hardware, HardwareInfo)
        gpus = ", ".join(gpu.name for gpu in hardware.gpus) or "nenhuma GPU NVIDIA"
        logger.info("Autoteste: hardware detectado (%s).", gpus)
        problems = self._problems + missing_modules(self._modules)
        for problem in problems:
            logger.error("Autoteste: não foi possível carregar %s.", problem)
        self._finish(EXIT_FAILED if problems else EXIT_OK)

    def _on_timeout(self) -> None:
        logger.error("Autoteste: a detecção do hardware não terminou a tempo.")
        self._finish(EXIT_FAILED)

    def _finish(self, code: int) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        logger.info("Autoteste concluído com código %d.", code)
        self._window.close()
        self._exit_app(code)
