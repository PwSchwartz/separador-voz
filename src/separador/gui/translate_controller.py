"""Lógica do diálogo "Traduzir legenda existente…", sem widgets.

Segue o padrão do Controller: QThread sem pai, sinais entregues na thread da janela e
release_thread no fim.
"""

from PySide6.QtCore import QObject, Signal

from separador.cancellation import CancelToken
from separador.gui.controller import release_thread
from separador.gui.worker import CancellableWorker
from separador.models import SubtitleTranslationJob
from separador.translation_job import SubtitleTranslationRunner


class TranslateController(QObject):
    """Roda uma tradução por vez."""

    progressed = Signal(object)  # ProgressEvent
    succeeded = Signal(object)  # SubtitleTranslationResult
    failed = Signal(object)  # SeparadorError
    cancelled = Signal()
    busy_changed = Signal(bool)

    def __init__(
        self, translator: SubtitleTranslationRunner, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._translator = translator
        self._worker: CancellableWorker | None = None
        self._cancel: CancelToken | None = None

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def start(self, job: SubtitleTranslationJob) -> None:
        """Começa a tradução; não faz nada se já houver uma em andamento."""
        if self.busy:
            return
        cancel = self._cancel = CancelToken()
        worker = CancellableWorker(lambda emit: self._translator.run(job, emit, cancel), cancel)
        worker.progressed.connect(self.progressed)
        worker.succeeded.connect(self.succeeded)
        worker.failed.connect(self.failed)
        worker.cancelled.connect(self.cancelled)
        worker.finished.connect(self._on_finished)
        self._worker = worker  # sem pai: ver release_thread
        self.busy_changed.emit(True)
        worker.start()

    def cancel(self) -> None:
        """Pede o cancelamento; o sinal `cancelled` chega quando a tradução para."""
        if self._cancel is not None:
            self._cancel.cancel()

    def shutdown(self) -> None:
        """Cancela e espera a thread terminar (antes de apagar o diálogo)."""
        self.cancel()
        if self._worker is not None:
            self._worker.wait()

    def _on_finished(self) -> None:
        if self._worker is not None:
            release_thread(self._worker)
        self._worker = None
        self._cancel = None
        self.busy_changed.emit(False)
