"""Diálogo "Modelos…": o que está baixado, download antecipado e exclusão."""

from collections.abc import Callable
from enum import Enum, auto
from typing import Protocol, TypeAlias

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.errors import SeparadorError
from separador.formatting import format_bytes
from separador.gui.models_controller import ModelsController
from separador.gui.widgets import secondary_label, set_style_property, wrappable_path
from separador.model_manager import ModelManager, ModelsOverview, model_usage, status_text
from separador.models import AiModel, DownloadProgress, Precision, TranslationQuality
from separador.steps.download_models import download_message

INTRO = (
    "Os modelos de IA são baixados na primeira vez em que são necessários. Para usar o "
    "aplicativo sem internet, baixe antes os da precisão que você usa e, para traduzir "
    "legendas, o de tradução."
)
DOWNLOAD_LABEL = "Baixar agora"
PRECISION_READY_LABEL = "Baixado"
LOADING = "Consultando os modelos…"
STARTING = "Verificando a conexão…"
READY_OFFLINE = "Pronto: esta precisão já funciona sem internet."
TRANSLATION_READY_OFFLINE = "Pronto: esta tradução já funciona sem internet."
SPEAKERS_READY_OFFLINE = "Pronto: separar as falas por pessoa já funciona sem internet."
DELETED = "Modelos apagados. Eles serão baixados de novo quando forem necessários."
DOWNLOAD_CANCELLED = "Download cancelado. Ele continua de onde parou na próxima vez."
PROGRESS_STEPS = 1000
BUTTON_HEIGHT = 34


class Extra(Enum):
    """Função opcional com modelos próprios."""

    SPEAKERS = auto()


# O que cada botão baixa: os modelos de uma precisão, de uma tradução ou de uma função.
Choice: TypeAlias = Precision | TranslationQuality | Extra


class ModelsDialogPrompts(Protocol):
    """Perguntas e avisos que o diálogo abre (a classe Dialogs, ou uma falsa nos testes)."""

    def confirm_delete_models(self, parent: QWidget, size: str) -> bool: ...


class ModelsDialog(QDialog):
    """Uma linha por modelo, o espaço total e os botões de baixar e apagar."""

    def __init__(
        self,
        manager: ModelManager,
        prompts: ModelsDialogPrompts,
        show_error: Callable[[QWidget, SeparadorError], None],
        parent: QWidget | None = None,
        speakers: bool = False,
    ) -> None:
        """`speakers` mostra também os modelos das falas por pessoa (a opção está ligada)."""
        super().__init__(parent)
        self._prompts = prompts
        self._show_error = show_error
        self._speakers = speakers
        self._overview: ModelsOverview | None = None
        self._close_when_idle = False
        self.controller = ModelsController(manager, self)
        self.status_labels: dict[AiModel, QLabel] = {}
        self.download_buttons: dict[Choice, QPushButton] = {}
        self._ready_message = READY_OFFLINE
        self.setWindowTitle("Modelos")
        self.setMinimumWidth(640)
        self._build()
        self._connect()
        self._refresh_buttons()
        self.controller.refresh()

    # --- Montagem ----------------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(secondary_label(INTRO))
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(18)
        self.grid.setVerticalSpacing(10)
        self.grid.setColumnStretch(0, 1)
        layout.addLayout(self.grid)
        self.disk_label = QLabel(LOADING)
        self.folder_label = secondary_label()
        layout.addWidget(self.disk_label)
        layout.addWidget(self.folder_label)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        layout.addWidget(self.message)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, PROGRESS_STEPS)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        buttons = QHBoxLayout()
        self.delete_button = QPushButton("Apagar modelos baixados")
        self.cancel_button = QPushButton("Cancelar download")
        self.cancel_button.setVisible(False)
        self.close_button = QPushButton("Fechar")
        for button in (self.delete_button, self.cancel_button, self.close_button):
            button.setAutoDefault(False)
        buttons.addWidget(self.delete_button)
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

    def _connect(self) -> None:
        self.delete_button.clicked.connect(self._delete)
        self.cancel_button.clicked.connect(self._cancel)
        self.close_button.clicked.connect(self.reject)
        controller = self.controller
        controller.overview_ready.connect(self._on_overview)
        controller.progressed.connect(self._on_progress)
        controller.downloaded.connect(lambda _: self._show_message(self._ready_message))
        controller.deleted.connect(lambda: self._show_message(DELETED))
        controller.cancelled.connect(lambda: self._show_message(DOWNLOAD_CANCELLED))
        controller.failed.connect(self._on_failed)
        controller.busy_changed.connect(self._on_busy_changed)

    # --- Lista -------------------------------------------------------------------------

    def _on_overview(self, overview: object) -> None:
        assert isinstance(overview, ModelsOverview)
        first_time = self._overview is None
        self._overview = overview
        for status in overview.statuses:
            if status.model.engine == config.DEFAULT_DIARIZER and not self._speakers:
                continue
            if status.model not in self.status_labels:
                self._add_row(status.model)
            label = self.status_labels[status.model]
            label.setText(status_text(status))
            set_style_property(label, "installed", status.installed)
        self.disk_label.setText(f"Espaço em disco ocupado: {format_bytes(overview.disk_bytes)}")
        self.folder_label.setText(wrappable_path(overview.folder))
        self._refresh_buttons()
        if first_time:
            # As linhas chegaram depois de a janela ter tamanho, e o estilo delas (que muda a
            # altura do texto) só vale quando o Qt voltar a processar os eventos.
            QTimer.singleShot(0, self, self._fit_to_content)

    def _fit_to_content(self) -> None:
        """Altura para todas as linhas; o adjustSize corta o texto se a tela for baixa."""
        layout = self.layout()
        assert layout is not None
        self.resize(self.width(), layout.totalHeightForWidth(self.width()))

    def _add_row(self, model: AiModel) -> None:
        row = self.grid.rowCount()
        names = QVBoxLayout()
        names.setSpacing(0)
        name = QLabel(model.name)
        name.setObjectName("modelName")
        names.addWidget(name)
        names.addWidget(secondary_label(model_usage(model)))
        status = QLabel()
        status.setObjectName("modelStatus")
        self.grid.addLayout(names, row, 0)
        self.grid.addWidget(status, row, 1, Qt.AlignmentFlag.AlignVCenter)
        self.status_labels[model] = status
        choice = _choice_of(model)
        if choice is None or choice in self.download_buttons:
            return  # já vem junto com outro modelo da lista
        button = QPushButton(DOWNLOAD_LABEL)
        button.setAutoDefault(False)
        button.setMinimumHeight(BUTTON_HEIGHT)
        button.clicked.connect(lambda: self._download(choice))
        self.grid.addWidget(button, row, 2, Qt.AlignmentFlag.AlignVCenter)
        self.download_buttons[choice] = button

    def _refresh_buttons(self) -> None:
        idle = not self.controller.busy and self._overview is not None
        for choice, button in self.download_buttons.items():
            missing = self._overview is not None and bool(
                self._overview.missing_for(*_request(choice))
            )
            button.setText(DOWNLOAD_LABEL if missing else PRECISION_READY_LABEL)
            button.setEnabled(idle and missing)
        has_files = self._overview is not None and self._overview.disk_bytes > 0
        self.delete_button.setEnabled(idle and has_files)

    # --- Ações -------------------------------------------------------------------------

    def _download(self, choice: Choice) -> None:
        self.progress_bar.setValue(0)
        self._ready_message = READY_OFFLINE
        if isinstance(choice, TranslationQuality):
            self._ready_message = TRANSLATION_READY_OFFLINE
        elif isinstance(choice, Extra):
            self._ready_message = SPEAKERS_READY_OFFLINE
        self.controller.download(*_request(choice))
        self._show_message(STARTING)

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self._show_message("Cancelando…")
        self.controller.cancel()

    def _delete(self) -> None:
        if self._overview is None:
            return
        size = format_bytes(self._overview.disk_bytes)
        if self._prompts.confirm_delete_models(self, size):
            self._show_message("Apagando…")
            self.controller.delete_all()

    def _on_progress(self, progress: object) -> None:
        assert isinstance(progress, DownloadProgress)
        self.progress_bar.setValue(round(progress.fraction * PROGRESS_STEPS))
        if self.cancel_button.isEnabled():  # senão, já mostra "Cancelando…"
            self._show_message(download_message(progress))

    def _on_failed(self, error: object) -> None:
        assert isinstance(error, SeparadorError)
        self._show_message(error.user_message)
        if not self._close_when_idle:
            self._show_error(self, error)

    def _on_busy_changed(self, busy: bool) -> None:
        downloading = busy and self.controller.downloading
        self.progress_bar.setVisible(downloading)
        self.cancel_button.setVisible(downloading)
        self.cancel_button.setEnabled(downloading)
        self._refresh_buttons()
        if not busy and self._close_when_idle:
            self.reject()

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    # --- Janela ------------------------------------------------------------------------

    def reject(self) -> None:
        """Fechar durante um download cancela, espera ele parar e só então fecha."""
        if self.controller.downloading:
            self._close_when_idle = True
            self._cancel()
            return
        self.controller.shutdown()
        super().reject()


def _choice_of(model: AiModel) -> Choice | None:
    """O que o botão do modelo baixa; None para o Demucs, que vem com qualquer precisão."""
    if model.engine == config.DEFAULT_DIARIZER:
        return Extra.SPEAKERS
    return model.precision or model.translation


def _request(choice: Choice) -> tuple[Precision | None, TranslationQuality | None, bool]:
    """A escolha do botão nos parâmetros de download: (precisão, tradução, falas por pessoa)."""
    if isinstance(choice, Extra):
        return None, None, True
    if isinstance(choice, TranslationQuality):
        return None, choice, False
    return choice, None, False
