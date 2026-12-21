"""Lógica do botão "Refazer legendas" do painel de falantes, sem widgets.

Segue o padrão do Controller: QThread sem pai, sinais entregues na thread da janela e
release_thread no fim.
"""

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from separador.cancellation import CancelToken
from separador.gui.controller import release_thread
from separador.gui.worker import CancellableWorker
from separador.models import SpeakerChoices
from separador.subtitle_rebuild import SubtitleRebuildRunner


class RebuildController(QObject):
    """Refaz as legendas de uma pasta, uma vez por vez."""

    progressed = Signal(object)  # ProgressEvent
    succeeded = Signal(object)  # RebuildResult
    failed = Signal(object)  # SeparadorError
    cancelled = Signal()
    busy_changed = Signal(bool)

    def __init__(self, rebuilder: SubtitleRebuildRunner, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rebuilder = rebuilder
        self._worker: CancellableWorker | None = None
        self._cancel: CancelToken | None = None

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def start(self, folder: Path, choices: SpeakerChoices) -> None:
        """Começa; não faz nada se já estiver refazendo."""
        if self.busy:
            return
        cancel = self._cancel = CancelToken()
        worker = CancellableWorker(
            lambda emit: self._rebuilder.run(folder, choices, emit, cancel), cancel
        )
        worker.progressed.connect(self.progressed)
        worker.succeeded.connect(self.succeeded)
        worker.failed.connect(self.failed)
        worker.cancelled.connect(self.cancelled)
        worker.finished.connect(self._on_finished)
        self._worker = worker  # sem pai: ver release_thread
        self.busy_changed.emit(True)
        worker.start()

    def cancel(self) -> None:
        """Pede o cancelamento; o sinal `cancelled` chega quando parar."""
        if self._cancel is not None:
            self._cancel.cancel()

    def shutdown(self) -> None:
        """Cancela e espera a thread terminar (antes de apagar o painel)."""
        self.cancel()
        if self._worker is not None:
            self._worker.wait()

    def _on_finished(self) -> None:
        if self._worker is not None:
            release_thread(self._worker)
        self._worker = None
        self._cancel = None
        self.busy_changed.emit(False)
