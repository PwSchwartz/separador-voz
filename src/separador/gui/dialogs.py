"""Diálogos da janela, reunidos numa classe para os testes poderem trocá-los."""

import os
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.errors import SeparadorError
from separador.glossaries.store import GlossaryStore
from separador.gui.clip_player import ClipPlayer
from separador.gui.glossaries_dialog import GlossariesDialog
from separador.gui.models_dialog import ModelsDialog
from separador.gui.speakers_panel import SpeakersDialog
from separador.gui.translate_dialog import TranslateDialog, TranslateOptions
from separador.gui.update_banner import ReleaseNotesDialog
from separador.model_manager import ModelManager
from separador.models import SavedJob, UpdateCheck, UpdateStatus
from separador.subtitle_rebuild import SubtitleRebuildRunner
from separador.translation_job import SubtitleTranslationRunner

CSV_FILTER = "Planilha CSV (*.csv)"


def video_file_filter() -> str:
    """Filtro do diálogo de arquivo com as extensões suportadas."""
    patterns = " ".join(f"*{extension}" for extension in config.SUPPORTED_VIDEO_EXTENSIONS)
    return f"Vídeos ({patterns})"


def error_details(error: SeparadorError, log_path: Path | None) -> str:
    """Texto do painel "Detalhes": o detalhe técnico e o caminho do log."""
    parts = [error.detail or "Sem detalhe técnico."]
    if log_path is not None:
        parts.append(f"Arquivo de log: {log_path}")
    return "\n\n".join(parts)


class ErrorDialog(QDialog):
    """Mensagem do erro; o botão "Detalhes" mostra o detalhe técnico e o log."""

    def __init__(
        self, error: SeparadorError, log_path: Path | None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Erro")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        message = QLabel(error.user_message)
        message.setObjectName("errorMessage")
        message.setWordWrap(True)
        layout.addWidget(message)
        self.details = QPlainTextEdit(error_details(error, log_path))
        self.details.setReadOnly(True)
        self.details.setVisible(False)
        layout.addWidget(self.details)
        buttons = QHBoxLayout()
        self.details_button = QPushButton("Detalhes")
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self.details.setVisible)
        ok_button = QPushButton("OK")
        ok_button.setObjectName("primary")
        ok_button.setDefault(True)
        ok_button.clicked.connect(self.accept)
        buttons.addWidget(self.details_button)
        buttons.addStretch()
        buttons.addWidget(ok_button)
        layout.addLayout(buttons)


NOTICES_LINK = "licencas-de-terceiros"
PRIVACY_NOTE = (
    "Atualizações: para avisar de uma versão nova, o aplicativo só consulta a página de "
    "versões do GitHub, sem enviar outros dados. Dá para desligar em Configurações."
)
UPDATE_RESULTS: dict[UpdateStatus, str] = {
    UpdateStatus.NEWER: "Nova versão {version} disponível. Veja o aviso no topo da janela.",
    UpdateStatus.CURRENT: "Você está na versão mais recente ({current}).",
    UpdateStatus.FAILED: (
        "Não foi possível verificar. Confira a conexão com a internet e tente mais tarde."
    ),
}


def update_result_text(check: UpdateCheck) -> str:
    """O que a verificação pedida pelo usuário encontrou."""
    return UPDATE_RESULTS[check.status].format(version=check.version, current=config.APP_VERSION)


def about_texts() -> list[str]:
    """Linhas do diálogo "Sobre", de cima para baixo."""
    return [
        config.APP_NAME,
        f"Versão {config.APP_VERSION}",
        f"{config.APP_DESCRIPTION}.",
        f"Licença: {config.APP_LICENSE_NAME} ({config.APP_LICENSE}).",
        PRIVACY_NOTE,
    ]


class AboutDialog(QDialog):
    """Nome, versão, licença e os links do código-fonte e das licenças de terceiros."""

    def __init__(
        self,
        notices: Path | None,
        open_file: Callable[[Path], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sobre")
        self.setMinimumWidth(420)
        self._notices = notices
        self._open_file = open_file
        layout = QVBoxLayout(self)
        self.labels: list[QLabel] = []
        for index, text in enumerate(about_texts()):
            label = QLabel(text)
            label.setWordWrap(True)
            if index == 0:
                label.setObjectName("appTitle")
            self.labels.append(label)
            layout.addWidget(label)
        url = config.REPOSITORY_URL
        self.source_link = QLabel(f'Código-fonte: <a href="{url}">{url}</a>')
        self.source_link.setWordWrap(True)
        self.source_link.setOpenExternalLinks(True)  # abre no navegador padrão
        layout.addWidget(self.source_link)
        self.notices_link = QLabel(self._notices_text())
        self.notices_link.setWordWrap(True)
        self.notices_link.linkActivated.connect(self._open_notices)
        layout.addWidget(self.notices_link)
        buttons = QHBoxLayout()
        ok_button = QPushButton("OK")
        ok_button.setObjectName("primary")
        ok_button.setDefault(True)
        ok_button.clicked.connect(self.accept)
        buttons.addStretch()
        buttons.addWidget(ok_button)
        layout.addLayout(buttons)

    def _notices_text(self) -> str:
        if self._notices is None:
            return f"Licenças de terceiros: {config.THIRD_PARTY_NOTICES_FILENAME} não encontrado."
        return f'<a href="{NOTICES_LINK}">Licenças de terceiros</a>'

    def _open_notices(self, link: str) -> None:
        if link == NOTICES_LINK and self._notices is not None:
            self._open_file(self._notices)


class Dialogs:
    """Diálogos e ações do sistema usados pela janela."""

    def choose_video(self, parent: QWidget, start: Path | None) -> Path | None:
        name, _ = QFileDialog.getOpenFileName(
            parent, "Escolher vídeo", str(start or ""), video_file_filter()
        )
        return Path(name) if name else None

    def choose_subtitle(self, parent: QWidget, start: Path | None) -> Path | None:
        name, _ = QFileDialog.getOpenFileName(
            parent, "Escolher legenda", str(start or ""), "Legendas (*.srt)"
        )
        return Path(name) if name else None

    def choose_folder(self, parent: QWidget, start: Path | None) -> Path | None:
        name = QFileDialog.getExistingDirectory(
            parent, "Escolher a pasta de saída", str(start or "")
        )
        return Path(name) if name else None

    def choose_job_folder(self, parent: QWidget, start: Path | None) -> Path | None:
        """A pasta de saída de um vídeo já processado."""
        name = QFileDialog.getExistingDirectory(
            parent, "Abrir trabalho anterior: a pasta de saída do vídeo", str(start or "")
        )
        return Path(name) if name else None

    def show_speakers(
        self,
        parent: QWidget,
        folder: Path,
        job: SavedJob,
        rebuilder: SubtitleRebuildRunner,
        player: ClipPlayer,
        log_path: Path | None,
    ) -> None:
        """O painel de falantes de um trabalho já processado."""

        def show_error(dialog: QWidget, error: SeparadorError) -> None:
            self.show_error(dialog, error, log_path)

        SpeakersDialog(folder, job, rebuilder, player, show_error, parent).exec()

    def show_error(self, parent: QWidget, error: SeparadorError, log_path: Path | None) -> None:
        ErrorDialog(error, log_path, parent).exec()

    def confirm_close(self, parent: QWidget) -> bool:
        """Pergunta se deve cancelar o processamento e fechar."""
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Processamento em andamento")
        box.setText("Um vídeo está sendo processado. Cancelar e fechar o aplicativo?")
        close = box.addButton("Cancelar e fechar", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Continuar processando", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is close

    def confirm_restore_defaults(self, parent: QWidget) -> bool:
        """Pergunta se deve voltar todas as opções aos valores padrão."""
        answer = QMessageBox.question(
            parent,
            "Restaurar configurações padrão",
            "Voltar todas as opções aos valores padrão? O vídeo escolhido continua o mesmo.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer is QMessageBox.StandardButton.Yes

    def show_models(
        self, parent: QWidget, manager: ModelManager, log_path: Path | None, speakers: bool
    ) -> None:
        """Lista os modelos de IA, com download e exclusão."""

        def show_error(dialog: QWidget, error: SeparadorError) -> None:
            self.show_error(dialog, error, log_path)

        ModelsDialog(manager, self, show_error, parent, speakers).exec()

    def show_translate(
        self,
        parent: QWidget,
        translator: SubtitleTranslationRunner,
        options: TranslateOptions,
        log_path: Path | None,
    ) -> None:
        """Traduz um arquivo .srt que já existe."""

        def show_error(dialog: QWidget, error: SeparadorError) -> None:
            self.show_error(dialog, error, log_path)

        TranslateDialog(translator, options, self, show_error, parent).exec()

    def confirm_delete_models(self, parent: QWidget, size: str) -> bool:
        """Pergunta se deve apagar todos os modelos baixados."""
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Apagar modelos baixados")
        box.setText(
            f"Apagar todos os modelos ({size})? Eles serão baixados de novo da internet "
            "quando forem necessários."
        )
        delete = box.addButton("Apagar", QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton("Manter", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is delete

    def edit_glossaries(
        self, parent: QWidget, store: GlossaryStore, active: str | None, log_path: Path | None
    ) -> str | None:
        """Abre a edição; devolve o nome do glossário que deve ficar em uso."""

        def show_error(dialog: QWidget, error: SeparadorError) -> None:
            self.show_error(dialog, error, log_path)

        dialog = GlossariesDialog(store, active, self, show_error, parent)
        dialog.exec()
        return dialog.active

    def ask_glossary_name(self, parent: QWidget, title: str, current: str) -> str | None:
        name, accepted = QInputDialog.getText(
            parent, title, "Nome (por exemplo, o do jogo):", text=current
        )
        return name if accepted else None

    def confirm_delete_glossary(self, parent: QWidget, name: str) -> bool:
        """Pergunta se deve apagar um glossário."""
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Apagar glossário")
        box.setText(f"Apagar o glossário “{name}” e todos os termos dele?")
        delete = box.addButton("Apagar", QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton("Manter", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is delete

    def choose_csv(self, parent: QWidget) -> Path | None:
        name, _ = QFileDialog.getOpenFileName(parent, "Importar glossário", "", CSV_FILTER)
        return Path(name) if name else None

    def choose_csv_to_save(self, parent: QWidget, filename: str) -> Path | None:
        name, _ = QFileDialog.getSaveFileName(parent, "Exportar glossário", filename, CSV_FILTER)
        return Path(name) if name else None

    def show_about(self, parent: QWidget, notices: Path | None) -> None:
        AboutDialog(notices, self.open_file, parent).exec()

    def show_update_result(self, parent: QWidget, check: UpdateCheck) -> None:
        """O resultado de "Verificar atualizações agora"."""
        QMessageBox.information(parent, "Verificar atualizações", update_result_text(check))

    def show_release_notes(self, parent: QWidget, version: str, notes: str) -> bool:
        """As notas da versão nova; True se o usuário pediu para baixar."""
        dialog = ReleaseNotesDialog(version, notes, parent)
        return dialog.exec() == QDialog.DialogCode.Accepted

    def open_url(self, url: str) -> None:
        """Abre a página no navegador padrão."""
        QDesktopServices.openUrl(QUrl(url))

    def open_folder(self, folder: Path) -> None:
        """Abre a pasta no Explorador de Arquivos (ou no gerenciador do sistema)."""
        open_with_system(folder)

    def open_file(self, path: Path) -> None:
        """Abre o arquivo no programa associado (o Bloco de Notas, para .txt)."""
        open_with_system(path)


def open_with_system(path: Path) -> None:
    """Abre pasta ou arquivo como um clique duplo no Explorador."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
