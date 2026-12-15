"""Diálogos da janela, reunidos numa classe para os testes poderem trocá-los."""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.errors import SeparadorError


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


class Dialogs:
    """Diálogos e ações do sistema usados pela janela."""

    def choose_video(self, parent: QWidget, start: Path | None) -> Path | None:
        name, _ = QFileDialog.getOpenFileName(
            parent, "Escolher vídeo", str(start or ""), video_file_filter()
        )
        return Path(name) if name else None

    def choose_folder(self, parent: QWidget, start: Path | None) -> Path | None:
        name = QFileDialog.getExistingDirectory(
            parent, "Escolher a pasta de saída", str(start or "")
        )
        return Path(name) if name else None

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

    def open_folder(self, folder: Path) -> None:
        """Abre a pasta no Explorador de Arquivos (ou no gerenciador do sistema)."""
        if sys.platform == "win32":
            os.startfile(folder)
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
