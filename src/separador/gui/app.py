"""Entrada da interface gráfica (`separador-gui`)."""

import logging
import os
import sys
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication

from separador import config
from separador.gui.app_mutex import close_app_mutex, create_app_mutex
from separador.gui.autotest import Autotest, missing_resources
from separador.gui.controller import Controller
from separador.gui.main_window import MainWindow
from separador.logging_setup import configure_logging

logger = logging.getLogger(__name__)

STYLESHEET = "style.qss"
ICONS_DIR = "icons"
APP_ICON = "app.svg"
FONT_FAMILY = "Segoe UI"
FONT_POINT_SIZE = 10
LINK_COLOR = "#F2A33A"  # destaque laranja do style.qss (o QSS não alcança links)


def load_stylesheet() -> str:
    """Folha de estilo do pacote (separador/gui/style.qss), com a pasta dos ícones."""
    package = resources.files("separador.gui")
    icons = Path(str(package.joinpath(ICONS_DIR))).as_posix()
    return package.joinpath(STYLESHEET).read_text(encoding="utf-8").replace("@ICONS@", icons)


def app_icon() -> QIcon:
    """Ícone do aplicativo (SVG do pacote, nítido em qualquer tamanho)."""
    return QIcon(str(resources.files("separador.gui").joinpath(ICONS_DIR, APP_ICON)))


def setup_application(app: QApplication) -> bool:
    """Nome, ícone, fonte, estilo e textos padrão do Qt em português.

    Devolve True se a tradução pt_BR do Qt foi carregada.
    """
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)
    app.setWindowIcon(app_icon())
    app.setFont(QFont(FONT_FAMILY, FONT_POINT_SIZE))
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Link, QColor(LINK_COLOR))
    app.setPalette(palette)
    app.setStyleSheet(load_stylesheet())
    return install_translator(app)


def install_translator(app: QApplication) -> bool:
    """Instala a tradução pt_BR dos textos padrão do Qt (botões, menus de contexto)."""
    translator = QTranslator(app)
    translations = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not translator.load(
        QLocale(QLocale.Language.Portuguese, QLocale.Country.Brazil), "qtbase", "_", translations
    ):
        logger.warning("Tradução pt_BR do Qt não encontrada em %s.", translations)
        return False
    app.installTranslator(translator)
    return True


def set_app_user_model_id() -> None:
    """No Windows, dá ao processo a identidade do app na barra de tarefas.

    Sem ela, o Windows agrupa a janela sob o executável do Python (com o ícone dele)
    quando o app roda fora do executável empacotado.
    """
    if sys.platform != "win32":
        return
    import ctypes

    result = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(config.APP_USER_MODEL_ID)
    if result != 0:
        logger.warning("Não foi possível definir o AppUserModelID (HRESULT %#x).", result)


def ensure_std_streams() -> None:
    """Sem console (executável da interface ou pythonw), stdout e stderr são None.

    Bibliotecas que escrevem neles direto (como as barras de progresso do download de
    modelos) falhariam; o texto delas passa a ir para o dispositivo nulo.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - dura o processo
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - dura o processo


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


def main(argv: Sequence[str] | None = None) -> int:
    """Abre a janela; a detecção da GPU começa em segundo plano.

    Com --autoteste (oculto), fecha sozinha depois da detecção: ver gui/autotest.py.
    """
    args = list(sys.argv if argv is None else argv)
    autotest = config.GUI_AUTOTEST_FLAG in args[1:]
    log_path = setup_logging()
    ensure_std_streams()
    set_app_user_model_id()
    mutex = create_app_mutex()  # aberto até o fim: o instalador vê que o app está aberto
    app = QApplication([arg for arg in args if arg != config.GUI_AUTOTEST_FLAG])
    translated = setup_application(app)
    controller = Controller()
    window = MainWindow(controller, log_path=log_path, persist=not autotest)
    if autotest:
        Autotest(
            window,
            controller,
            missing_resources(translated, app.windowIcon()),
            app.exit,
            round(config.GUI_AUTOTEST_TIMEOUT_SECONDS * 1000),
            config.GUI_AUTOTEST_MODULES,
        )
    window.show_window()
    controller.check_hardware()
    if not autotest:  # o autoteste do build não acessa a internet
        window.start_update_check()
    logger.info("Interface gráfica aberta%s.", " (autoteste)" if autotest else "")
    try:
        return app.exec()
    finally:
        close_app_mutex(mutex)
