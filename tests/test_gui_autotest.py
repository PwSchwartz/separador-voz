"""Testes do --autoteste, do ícone e da identidade do app na barra de tarefas."""

import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtGui import QIcon
from pytestqt.qtbot import QtBot

from separador import config
from separador.gui.app import app_icon, ensure_std_streams, set_app_user_model_id
from separador.gui.autotest import (
    EXIT_FAILED,
    EXIT_OK,
    Autotest,
    missing_modules,
    missing_resources,
)
from separador.gui.controller import Controller
from separador.gui.main_window import MainWindow
from separador.models import HardwareInfo, Precision
from separador.preferences import preferences_path
from tests.gui_fakes import HARDWARE, FakeDialogs, FakeMedia, FakePipeline, fake_choose_device

TIMEOUT_MS = 10_000


@pytest.fixture(autouse=True)
def app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Preferências numa pasta temporária: os testes nunca tocam as do usuário."""
    folder = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: folder)
    return folder


class SlowHardware:
    """Detecção de hardware que só termina quando `release` é sinalizado."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def __call__(self) -> HardwareInfo:
        self.release.wait(TIMEOUT_MS / 1000)
        return HARDWARE


def make_controller(hardware: SlowHardware | None = None) -> Controller:
    return Controller(
        pipeline_factory=FakePipeline,
        hardware_detector=hardware or (lambda: HARDWARE),
        device_chooser=fake_choose_device,
        media_inspector=FakeMedia(),
    )


@pytest.fixture
def controller() -> Iterator[Controller]:
    controller = make_controller()
    yield controller
    controller.shutdown()


def autotest_window(controller: Controller, qtbot: QtBot) -> MainWindow:
    window = MainWindow(controller, FakeDialogs(), persist=False)
    qtbot.addWidget(window)
    window.show_window()
    return window


def test_closes_with_success_after_hardware_detection(controller: Controller, qtbot: QtBot) -> None:
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, [], exits.append, TIMEOUT_MS)
    controller.check_hardware()
    qtbot.waitUntil(lambda: exits == [EXIT_OK], timeout=TIMEOUT_MS)
    assert not window.isVisible()


def test_waits_for_the_detection_before_closing(qtbot: QtBot) -> None:
    hardware = SlowHardware()
    controller = make_controller(hardware)
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, [], exits.append, TIMEOUT_MS)
    controller.check_hardware()
    qtbot.wait(100)
    assert exits == []
    assert window.isVisible()
    hardware.release.set()
    qtbot.waitUntil(lambda: exits == [EXIT_OK], timeout=TIMEOUT_MS)
    controller.shutdown()


def test_missing_resources_fail_the_autotest(controller: Controller, qtbot: QtBot) -> None:
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, ["tradução pt_BR do Qt"], exits.append, TIMEOUT_MS)
    controller.check_hardware()
    qtbot.waitUntil(lambda: exits == [EXIT_FAILED], timeout=TIMEOUT_MS)


def test_ai_libraries_that_do_not_import_fail_the_autotest(
    controller: Controller, qtbot: QtBot, caplog: pytest.LogCaptureFixture
) -> None:
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, [], exits.append, TIMEOUT_MS, ("json", "modulo_que_nao_existe"))
    controller.check_hardware()
    qtbot.waitUntil(lambda: exits == [EXIT_FAILED], timeout=TIMEOUT_MS)
    assert "modulo_que_nao_existe" in caplog.text
    assert "a biblioteca json" not in caplog.text


def test_missing_modules() -> None:
    assert missing_modules(["json", "os.path"]) == []
    problems = missing_modules(["modulo_que_nao_existe"])
    assert len(problems) == 1
    assert "ModuleNotFoundError" in problems[0]


def test_detection_that_never_ends_times_out(qtbot: QtBot) -> None:
    hardware = SlowHardware()
    controller = make_controller(hardware)
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, [], exits.append, 50)
    controller.check_hardware()
    qtbot.waitUntil(lambda: exits == [EXIT_FAILED], timeout=TIMEOUT_MS)
    hardware.release.set()
    controller.shutdown()
    qtbot.wait(50)
    assert exits == [EXIT_FAILED]  # a detecção que chega depois não fecha de novo


def test_autotest_never_writes_preferences(controller: Controller, qtbot: QtBot) -> None:
    window = autotest_window(controller, qtbot)
    exits: list[int] = []
    Autotest(window, controller, [], exits.append, TIMEOUT_MS)
    window.precision.button_for(Precision.MAX).click()  # mudança que agendaria a gravação
    controller.check_hardware()
    qtbot.waitUntil(lambda: exits == [EXIT_OK], timeout=TIMEOUT_MS)
    qtbot.wait(config.PREFERENCES_SAVE_DELAY_MS + 100)
    assert not preferences_path().exists()


def test_normal_window_still_writes_preferences(controller: Controller, qtbot: QtBot) -> None:
    window = MainWindow(controller, FakeDialogs())
    qtbot.addWidget(window)
    window.save_now()
    assert preferences_path().exists()


# --- Recursos dinâmicos do Qt e ícone ---------------------------------------------------


def test_development_environment_has_every_resource(qtbot: QtBot) -> None:
    assert missing_resources(True, app_icon()) == []


def test_missing_translation_and_icon_are_reported(qtbot: QtBot) -> None:
    problems = missing_resources(False, QIcon())
    assert any("qtbase_pt_BR.qm" in problem for problem in problems)
    assert any("ícone" in problem for problem in problems)


def test_app_icon_renders_from_svg(qtbot: QtBot) -> None:
    image = app_icon().pixmap(64, 64).toImage()
    assert image.width() == 64
    background = image.pixelColor(5, 32)  # fundo laranja, à esquerda das barras
    assert background.name().upper() == "#F2A33A"


def test_packaged_icon_has_every_size_from_16_to_256() -> None:
    ico = Path(__file__).resolve().parent.parent / "packaging" / "icone.ico"
    data = ico.read_bytes()
    count = int.from_bytes(data[4:6], "little")
    sizes = {data[6 + 16 * index] or 256 for index in range(count)}
    assert {16, 24, 32, 48, 256} <= sizes
    assert min(sizes) == 16
    assert max(sizes) == 256


# --- Processo -------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="AppUserModelID só existe no Windows")
def test_app_user_model_id_is_set_for_the_process() -> None:
    import ctypes

    set_app_user_model_id()
    value = ctypes.c_wchar_p()
    result = ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(value))
    assert result == 0
    assert value.value == config.APP_USER_MODEL_ID
    ctypes.windll.ole32.CoTaskMemFree(value)


def test_missing_std_streams_become_null_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    ensure_std_streams()
    assert sys.stdout is not None
    assert sys.stderr is not None
    sys.stderr.write("barra de progresso de download\n")
    sys.stdout.close()
    sys.stderr.close()


def test_existing_std_streams_are_kept() -> None:
    stdout, stderr = sys.stdout, sys.stderr
    ensure_std_streams()
    assert sys.stdout is stdout
    assert sys.stderr is stderr
