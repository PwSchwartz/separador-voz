"""Threads da interface: o processamento do vídeo e tarefas curtas em segundo plano.

Os sinais são emitidos na thread de trabalho e entregues na thread da janela (o Qt
enfileira a chamada), então os widgets nunca são tocados fora da thread principal.
"""

import logging
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal

from separador.cancellation import CancelToken
from separador.errors import ProcessingCancelled, SeparadorError
from separador.models import JobConfig
from separador.pipeline import UNEXPECTED_ERROR_MESSAGE, PipelineRunner

logger = logging.getLogger(__name__)


def unexpected_error(exc: Exception) -> SeparadorError:
    """Erro genérico para o usuário, com o tipo e a mensagem originais no detalhe."""
    return SeparadorError(UNEXPECTED_ERROR_MESSAGE, f"{type(exc).__name__}: {exc}")


class CancellableWorker(QThread):
    """Roda fora da thread da janela uma ação com progresso e cancelamento.

    `action` recebe a função que emite o progresso. Sinais: `progressed(evento)`,
    `succeeded(valor)`, `failed(SeparadorError)` e `cancelled()`. Exatamente um dos três
    últimos é emitido.
    """

    progressed = Signal(object)
    succeeded = Signal(object)
    failed = Signal(object)
    cancelled = Signal()

    def __init__(
        self,
        action: Callable[[Callable[[object], None]], object],
        cancel: CancelToken,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._action = action
        self._cancel = cancel

    def run(self) -> None:
        try:
            result = self._action(self.progressed.emit)
        except SeparadorError as error:
            # Com o cancelamento pedido, uma falha (como o FFmpeg interrompido) é cancelamento.
            if isinstance(error, ProcessingCancelled) or self._cancel.is_cancelled:
                self.cancelled.emit()
            else:
                self.failed.emit(error)
        except Exception as exc:  # o Pipeline já converte; isto protege contra falsos
            logger.exception("Erro inesperado no processamento.")
            self.failed.emit(unexpected_error(exc))
        else:
            self.succeeded.emit(result)


class PipelineWorker(CancellableWorker):
    """Roda um trabalho do Pipeline: progresso em ProgressEvent e resultado em JobResult."""

    def __init__(
        self,
        pipeline: PipelineRunner,
        job: JobConfig,
        cancel: CancelToken,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(lambda emit: pipeline.run(job, emit, cancel), cancel, parent)


class BackgroundTask(QThread):
    """Executa uma função demorada (detectar a GPU, ler as faixas) e emite o resultado.

    Sinais: `succeeded(valor)` ou `failed(SeparadorError)`.
    """

    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(self, action: Callable[[], object], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._action = action

    def run(self) -> None:
        try:
            value = self._action()
        except SeparadorError as error:
            self.failed.emit(error)
        except Exception as exc:
            logger.exception("Erro inesperado numa tarefa em segundo plano.")
            self.failed.emit(unexpected_error(exc))
        else:
            self.succeeded.emit(value)
