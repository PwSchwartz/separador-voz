"""Entrada da interface gráfica (`separador-gui`)."""

import logging
import sys
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from separador import config
from separador.gui.controller import Controller
from separador.gui.main_window import MainWindow
from separador.logging_setup import configure_logging

logger = logging.getLogger(__name__)

STYLESHEET = "style.qss"
ICONS_DIR = "icons"
FONT_FAMILY = "Segoe UI"
FONT_POINT_SIZE = 10


def load_stylesheet() -> str:
    """Folha de estilo do pacote (separador/gui/style.qss), com a pasta dos ícones."""
    package = resources.files("separador.gui")
    icons = Path(str(package.joinpath(ICONS_DIR))).as_posix()
    return package.joinpath(STYLESHEET).read_text(encoding="utf-8").replace("@ICONS@", icons)


def setup_application(app: QApplication) -> None:
    """Nome, fonte, estilo e textos padrão do Qt em português."""
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)
    app.setFont(QFont(FONT_FAMILY, FONT_POINT_SIZE))
    app.setStyleSheet(load_stylesheet())
    translator = QTranslator(app)
    translations = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(
        QLocale(QLocale.Language.Portuguese, QLocale.Country.Brazil), "qtbase", "_", translations
    ):
        app.installTranslator(translator)


def setup_logging() -> Path | None:
    """Log em arquivo, como na linha de comando.

    Aberta sem console (separador-gui usa o pythonw), sys.stderr é None e o
    console fica sem handler.
    """
    console = logging.NullHandler() if sys.stderr is None else None
    try:
        return configure_logging(
            logging.INFO, config.app_data_dir() / config.LOG_DIRNAME, console_handler=console
        )
    except OSError:
        configure_logging(logging.INFO, console_handler=console)
        logger.warning("Não foi possível criar o arquivo de log.")
        return None


def main() -> int:
    """Abre a janela; a detecção da GPU começa em segundo plano."""
    log_path = setup_logging()
    app = QApplication(sys.argv)
    setup_application(app)
    controller = Controller()
    window = MainWindow(controller, log_path=log_path)
    window.show_window()
    controller.check_hardware()
    logger.info("Interface gráfica aberta.")
    return app.exec()
