"""Lógica do diálogo "Modelos…", sem widgets: uma tarefa por vez, sempre numa thread.

Segue o padrão do Controller: QThread sem pai, sinais entregues na thread da janela e
release_thread no fim.
"""

from PySide6.QtCore import QObject, QThread, Signal

from separador.cancellation import CancelToken
from separador.gui.controller import release_thread
from separador.gui.worker import BackgroundTask, CancellableWorker
from separador.model_manager import ModelManager
from separador.models import Precision, TranslationQuality


class ModelsController(QObject):
    """Lista, baixa e apaga os modelos; depois de baixar ou apagar, lista de novo."""

    overview_ready = Signal(object)  # ModelsOverview
    progressed = Signal(object)  # DownloadProgress
    downloaded = Signal(object)  # tuple[AiModel, ...] do que foi baixado
    deleted = Signal()
    failed = Signal(object)  # SeparadorError
    cancelled = Signal()
    busy_changed = Signal(bool)

    def __init__(self, manager: ModelManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        self._worker: QThread | None = None
        self._cancel: CancelToken | None = None
        self._refresh_next = False

    @property
    def busy(self) -> bool:
        return self._worker is not None

    @property
    def downloading(self) -> bool:
        return self._cancel is not None

    def refresh(self) -> None:
        """Consulta o disco e emite overview_ready."""
        if self.busy:
            return
        task = BackgroundTask(self._manager.overview)
        task.succeeded.connect(self.overview_ready)
        task.failed.connect(self.failed)
        self._start(task, refresh_next=False)

    def download(
        self,
        precision: Precision | None,
        translation: TranslationQuality | None = None,
        speakers: bool = False,
    ) -> None:
        """Baixa o que falta para processar nesta precisão, traduzir ou separar as falas."""
        if self.busy:
            return
        cancel = self._cancel = CancelToken()
        worker = CancellableWorker(
            lambda emit: self._manager.download(precision, emit, cancel, translation, speakers),
            cancel,
        )
        worker.progressed.connect(self.progressed)
        worker.succeeded.connect(self.downloaded)
        worker.failed.connect(self.failed)
        worker.cancelled.connect(self.cancelled)
        self._start(worker, refresh_next=True)

    def cancel(self) -> None:
        """Pede o cancelamento do download; o sinal `cancelled` chega quando ele para."""
        if self._cancel is not None:
            self._cancel.cancel()

    def delete_all(self) -> None:
        """Apaga todos os modelos baixados."""
        if self.busy:
            return
        task = BackgroundTask(self._manager.delete_all)
        task.succeeded.connect(lambda _: self.deleted.emit())
        task.failed.connect(self.failed)
        self._start(task, refresh_next=True)

    def shutdown(self) -> None:
        """Cancela o download e espera a thread terminar (antes de apagar o diálogo)."""
        self.cancel()
        if self._worker is not None:
            self._worker.wait()

    def _start(self, worker: QThread, refresh_next: bool) -> None:
        worker.finished.connect(self._on_finished)
        self._worker = worker  # sem pai: ver release_thread
        self._refresh_next = refresh_next
        self.busy_changed.emit(True)
        worker.start()

    def _on_finished(self) -> None:
        if self._worker is not None:
            release_thread(self._worker)
        self._worker = None
        self._cancel = None
        self.busy_changed.emit(False)
        if self._refresh_next:
            self.refresh()
