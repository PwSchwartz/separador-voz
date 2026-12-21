"""Aviso de versão nova: a faixa discreta no topo da janela e o diálogo com as novidades.

A faixa nunca abre um diálogo sozinha nem interrompe o processamento; o usuário decide se vê
as novidades, se baixa (a página da Release abre no navegador) ou se ignora aquela versão.
"""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

NO_NOTES = "Esta versão não tem notas publicadas. Veja a página dela no GitHub."


def banner_text(version: str) -> str:
    return f"Nova versão {version} disponível"


class UpdateBanner(QFrame):
    """Faixa com a versão nova e os botões; começa escondida."""

    notes_requested = Signal()
    download_requested = Signal()
    ignore_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("updateBanner")
        self.version: str | None = None
        self.message = QLabel()
        self.message.setObjectName("updateMessage")
        self.notes_button = QPushButton("Ver novidades")
        self.download_button = QPushButton("Baixar")
        self.ignore_button = QPushButton("Ignorar esta versão")
        self.close_button = QPushButton("×")
        self.close_button.setObjectName("bannerClose")
        self.close_button.setToolTip("Fechar o aviso (ele volta na próxima vez que o app abrir)")
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 8, 8, 8)
        row.addWidget(self.message, 1)
        for button in (
            self.notes_button, self.download_button, self.ignore_button, self.close_button
        ):  # fmt: skip
            button.setAutoDefault(False)
            row.addWidget(button)
        self.notes_button.clicked.connect(self.notes_requested)
        self.download_button.clicked.connect(self.download_requested)
        self.ignore_button.clicked.connect(self.ignore_requested)
        self.close_button.clicked.connect(self.hide)
        self.setVisible(False)

    def show_version(self, version: str) -> None:
        self.version = version
        self.message.setText(banner_text(version))
        self.setVisible(True)


class ReleaseNotesDialog(QDialog):
    """As notas da versão (Markdown, como no GitHub), com o botão de baixar."""

    def __init__(self, version: str, notes: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Novidades da versão {version}")
        self.setMinimumSize(560, 420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        self.notes.setMarkdown(notes or NO_NOTES)
        layout.addWidget(self.notes)
        self.download_button = QPushButton("Baixar")
        self.download_button.setObjectName("primary")
        self.close_button = QPushButton("Fechar")
        self.close_button.setAutoDefault(False)
        self.download_button.clicked.connect(self.accept)
        self.close_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.download_button)
        layout.addLayout(buttons)
