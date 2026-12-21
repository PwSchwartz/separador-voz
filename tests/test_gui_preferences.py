"""Preferências na interface: aplicar ao abrir, gravar com atraso e ao fechar, restaurar."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QRect, QSize
from PySide6.QtGui import QGuiApplication
from pytestqt.qtbot import QtBot

from separador import config
from separador.errors import PreferencesError
from separador.gui import main_window
from separador.gui.controller import Controller
from separador.gui.main_window import INITIAL_SIZE, MINIMUM_SIZE, MainWindow
from separador.gui.window_state import (
    WindowGeometry,
    centered,
    decode_geometry,
    encode_geometry,
    fit_on_screens,
)
from separador.models import Device, OutputSelection, Precision
from separador.preferences import (
    OutputMode,
    UserPreferences,
    load_preferences,
    preferences_path,
    save_preferences,
)
from tests.gui_fakes import (
    HARDWARE,
    FakeDialogs,
    FakeMedia,
    FakePipeline,
    fake_choose_device,
)

TIMEOUT_MS = 10_000
LOG = Path("C:/logs/separador.log")


@pytest.fixture(autouse=True)
def app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Preferências numa pasta temporária: os testes nunca tocam as do usuário."""
    folder = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: folder)
    return folder


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    paths = {name: tmp_path / name for name in ("gravacoes", "saida")}
    for path in paths.values():
        path.mkdir()
    return paths


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def controller(pipeline: FakePipeline) -> Iterator[Controller]:
    media = FakeMedia()
    controller = Controller(
        pipeline_factory=lambda: pipeline,
        hardware_detector=lambda: HARDWARE,
        device_chooser=fake_choose_device,
        media_inspector=media,
    )
    yield controller
    pipeline.release.set()
    media.release.set()
    controller.shutdown()


@pytest.fixture
def dialogs() -> FakeDialogs:
    return FakeDialogs()


class WindowFactory:
    """Cria a janela (que lê as preferências ao ser criada)."""

    def __init__(self, qtbot: QtBot, controller: Controller, dialogs: FakeDialogs) -> None:
        self._qtbot = qtbot
        self._controller = controller
        self._dialogs = dialogs

    def __call__(self, log_path: Path | None = LOG) -> MainWindow:
        window = MainWindow(self._controller, self._dialogs, log_path)
        self._qtbot.addWidget(window)
        return window


@pytest.fixture
def open_window(qtbot: QtBot, controller: Controller, dialogs: FakeDialogs) -> WindowFactory:
    return WindowFactory(qtbot, controller, dialogs)


def saved() -> UserPreferences:
    return load_preferences()


def custom(folders: dict[str, Path]) -> UserPreferences:
    return UserPreferences(
        precision=Precision.MAX,
        device=Device.CPU,
        source_language="ja",
        outputs=OutputSelection(voice=False, background=True, subtitles=True),
        max_chars_per_line=30,
        max_lines=3,
        output_mode=OutputMode.FIXED_FOLDER,
        fixed_output_dir=folders["saida"],
        last_open_dir=folders["gravacoes"],
        window_geometry="40,60,700,700,0",
    )


# --- Ao abrir --------------------------------------------------------------------------------


def test_saved_preferences_are_applied_on_open(
    open_window: WindowFactory, folders: dict[str, Path]
) -> None:
    save_preferences(custom(folders))
    window = open_window()
    state = window.current_state()
    assert state.precision is Precision.MAX
    assert state.device is Device.CPU
    assert state.language == "ja"
    assert window.language_combo.currentText() == "Japonês"
    assert (state.voice, state.background, state.subtitles) == (False, True, True)
    assert (state.max_chars, state.max_lines) == (30, 3)
    assert window.fixed_folder_radio.isChecked()
    assert state.output_dir == folders["saida"]
    assert not window.output_warning.isVisibleTo(window)
    assert window.geometry() == QRect(40, 60, 700, 700)
    assert window.current_preferences() == custom(folders)


def test_first_open_uses_defaults_and_writes_nothing(open_window: WindowFactory) -> None:
    window = open_window()
    assert window.current_preferences().precision is Precision.BALANCED
    assert window.video_folder_radio.isChecked()
    assert window.size() == QSize(*INITIAL_SIZE)
    assert not preferences_path().exists()


def test_corrupted_file_still_opens(open_window: WindowFactory) -> None:
    preferences_path().parent.mkdir(parents=True)
    preferences_path().write_text("{quebrado", encoding="utf-8")
    window = open_window()
    assert window.current_state().precision is Precision.BALANCED
    assert preferences_path().with_name("preferencias.json.bak").exists()


# --- Gravação --------------------------------------------------------------------------------


def test_changing_an_option_saves_after_the_delay(open_window: WindowFactory, qtbot: QtBot) -> None:
    window = open_window()
    window.precision.button_for(Precision.FAST).click()
    assert not preferences_path().exists()  # ainda não: espera o atraso
    assert window._save_timer.interval() == config.PREFERENCES_SAVE_DELAY_MS == 500
    qtbot.waitUntil(preferences_path().exists, timeout=TIMEOUT_MS)
    assert saved().precision is Precision.FAST


def test_quick_changes_are_saved_once(
    open_window: WindowFactory, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = open_window()
    writes: list[UserPreferences] = []
    monkeypatch.setattr(main_window, "save_preferences", writes.append)
    window.precision.button_for(Precision.FAST).click()
    window.max_chars.setValue(36)
    window.device_buttons[Device.CPU].click()
    window.background_check.setChecked(False)
    qtbot.waitUntil(lambda: bool(writes), timeout=TIMEOUT_MS)
    qtbot.wait(config.PREFERENCES_SAVE_DELAY_MS + 200)
    [prefs] = writes
    assert (prefs.precision, prefs.max_chars_per_line, prefs.device) == (
        Precision.FAST,
        36,
        Device.CPU,
    )
    assert not prefs.outputs.background


@pytest.mark.parametrize(
    "change",
    ["language", "max_lines", "voice", "subtitles", "device", "precision"],
)
def test_each_option_schedules_a_save(open_window: WindowFactory, change: str) -> None:
    window = open_window()
    assert not window._save_timer.isActive()
    actions = {
        "language": lambda: window.language_combo.setCurrentIndex(2),
        "max_lines": lambda: window.max_lines.setValue(1),
        "voice": lambda: window.voice_check.setChecked(False),
        "subtitles": lambda: window.subtitles_check.setChecked(False),
        "device": lambda: window.device_buttons[Device.CUDA].click(),
        "precision": lambda: window.precision.button_for(Precision.MAX).click(),
    }
    actions[change]()
    assert window._save_timer.isActive()


def test_closing_saves_immediately(open_window: WindowFactory) -> None:
    window = open_window()
    window.show()
    window.max_chars.setValue(25)
    window.close()
    assert saved().max_chars_per_line == 25
    assert not window._save_timer.isActive()


def test_closing_saves_size_and_position(open_window: WindowFactory) -> None:
    window = open_window()
    window.setGeometry(30, 50, 640, 720)
    window.close()
    assert saved().window_geometry == "30,50,640,720,0"


def test_no_output_checked_keeps_the_last_valid_selection(open_window: WindowFactory) -> None:
    window = open_window()
    window.voice_check.setChecked(False)
    window.subtitles_check.setChecked(False)
    window.background_check.setChecked(False)
    window.close()
    assert saved().outputs == OutputSelection(voice=False, background=True, subtitles=False)


def test_video_and_track_are_not_saved(
    open_window: WindowFactory, qtbot: QtBot, tmp_path: Path
) -> None:
    window = open_window()
    window.set_video(tmp_path / "partida.mkv")
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    window.track_combo.setCurrentIndex(1)
    window.close()
    text = preferences_path().read_text(encoding="utf-8")
    assert "partida" not in text
    assert "track" not in text


def test_save_failure_is_only_logged(
    open_window: WindowFactory, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    window = open_window()

    def broken(prefs: UserPreferences) -> None:
        raise PreferencesError("Não foi possível salvar as preferências.", "disco cheio")

    monkeypatch.setattr(main_window, "save_preferences", broken)
    with caplog.at_level(logging.WARNING):
        window.save_now()
    assert "Não foi possível salvar as preferências" in caplog.text


# --- Restaurar padrões e pasta de logs -------------------------------------------------------


def test_restore_defaults_after_confirmation(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path]
) -> None:
    save_preferences(custom(folders))
    window = open_window()
    window.setGeometry(40, 60, 700, 700)
    window.restore_defaults_action.trigger()
    assert dialogs.restore_questions == 1
    state = window.current_state()
    assert (state.precision, state.device, state.language) == (
        Precision.BALANCED,
        Device.AUTO,
        None,
    )
    assert (state.voice, state.background, state.subtitles) == (True, True, True)
    assert (state.max_chars, state.max_lines) == (42, 2)
    assert window.video_folder_radio.isChecked()
    assert window.geometry() == QRect(40, 60, 700, 700)  # a janela não muda de lugar
    expected = UserPreferences(window_geometry="40,60,700,700,0")
    assert saved() == expected  # gravado na hora


def test_restore_defaults_can_be_declined(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path]
) -> None:
    save_preferences(custom(folders))
    window = open_window()
    dialogs.confirm_restore = False
    window.restore_defaults_action.trigger()
    assert window.current_state().precision is Precision.MAX
    assert saved() == custom(folders)


def test_restore_defaults_is_disabled_while_processing(
    open_window: WindowFactory, controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    window = open_window()
    window.set_video(Path("C:/videos/partida.mkv"))
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    window.process_button.click()
    qtbot.waitUntil(lambda: not window.restore_defaults_action.isEnabled(), timeout=TIMEOUT_MS)
    pipeline.release.set()
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)
    assert window.restore_defaults_action.isEnabled()


def test_settings_menu_actions(open_window: WindowFactory) -> None:
    window = open_window()
    menu = window.settings_button.menu()
    assert [(action.text(), action.isSeparator()) for action in menu.actions()] == [
        ("Traduzir legenda existente…", False),
        ("Abrir trabalho anterior…", False),
        ("", True),
        ("Restaurar configurações padrão", False),
        ("Modelos…", False),
        ("Abrir pasta de logs", False),
        ("", True),
        ("Verificar atualizações agora", False),
        ("Verificar atualizações automaticamente", False),
        ("", True),
        ("Sobre", False),
    ]


def test_open_logs_folder(open_window: WindowFactory, dialogs: FakeDialogs) -> None:
    window = open_window()
    window.open_logs_action.trigger()
    assert dialogs.opened == [LOG.parent]


def test_open_logs_is_disabled_without_log_file(open_window: WindowFactory) -> None:
    window = open_window(log_path=None)
    assert not window.open_logs_action.isEnabled()


# --- Pasta de saída --------------------------------------------------------------------------


def test_missing_fixed_folder_falls_back_to_video_folder(
    open_window: WindowFactory, folders: dict[str, Path], tmp_path: Path
) -> None:
    gone = tmp_path / "pendrive" / "saida"
    save_preferences(UserPreferences(output_mode=OutputMode.FIXED_FOLDER, fixed_output_dir=gone))
    window = open_window()
    assert window.video_folder_radio.isChecked()
    assert window.current_state().output_dir is None
    assert window.output_warning.isVisibleTo(window)
    assert "não existe mais" in window.output_warning.text()
    assert str(gone) in window.output_warning.text()
    prefs = window.current_preferences()
    assert prefs.output_mode is OutputMode.VIDEO_FOLDER
    assert prefs.fixed_output_dir == gone  # lembrada, para quando o disco voltar


def test_choosing_a_folder_selects_fixed_mode(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path]
) -> None:
    window = open_window()
    dialogs.folder = folders["saida"]
    window.change_dir_button.click()
    assert window.fixed_folder_radio.isChecked()
    assert window.current_state().output_dir == folders["saida"]
    window.video_folder_radio.click()
    assert window.current_state().output_dir is None
    window.close()
    assert saved().output_mode is OutputMode.VIDEO_FOLDER
    assert saved().fixed_output_dir == folders["saida"]


def test_fixed_mode_without_folder_asks_for_one(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path]
) -> None:
    window = open_window()
    dialogs.folder = None  # o usuário desiste
    window.fixed_folder_radio.click()
    assert window.video_folder_radio.isChecked()
    dialogs.folder = folders["saida"]
    window.fixed_folder_radio.click()
    assert window.fixed_folder_radio.isChecked()
    assert window.current_state().output_dir == folders["saida"]
    assert len(dialogs.folder_starts) == 2


def test_remembered_fixed_folder_is_reused(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path]
) -> None:
    save_preferences(UserPreferences(fixed_output_dir=folders["saida"]))
    window = open_window()
    assert window.video_folder_radio.isChecked()
    window.fixed_folder_radio.click()
    assert window.current_state().output_dir == folders["saida"]
    assert dialogs.folder_starts == []  # não precisou perguntar


def test_choosing_fixed_folder_hides_the_warning(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path], tmp_path: Path
) -> None:
    gone = tmp_path / "sumiu"
    save_preferences(UserPreferences(output_mode=OutputMode.FIXED_FOLDER, fixed_output_dir=gone))
    window = open_window()
    dialogs.folder = folders["saida"]
    window.change_dir_button.click()
    assert not window.output_warning.isVisibleTo(window)


# --- Última pasta do "Escolher arquivo" ------------------------------------------------------


def test_choose_file_opens_in_the_last_folder(
    open_window: WindowFactory, dialogs: FakeDialogs, folders: dict[str, Path], qtbot: QtBot
) -> None:
    save_preferences(UserPreferences(last_open_dir=folders["gravacoes"]))
    window = open_window()
    dialogs.video = folders["saida"] / "partida.mkv"
    window.choose_button.click()
    assert dialogs.video_starts == [folders["gravacoes"]]
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    window.choose_button.click()
    assert dialogs.video_starts[-1] == folders["saida"]  # passou a ser a do último vídeo
    window.close()
    assert saved().last_open_dir == folders["saida"]


def test_missing_last_folder_is_not_used(
    open_window: WindowFactory, dialogs: FakeDialogs, tmp_path: Path
) -> None:
    save_preferences(UserPreferences(last_open_dir=tmp_path / "apagada"))
    window = open_window()
    window.choose_button.click()  # o usuário cancela (dialogs.video é None)
    assert dialogs.video_starts == [None]


# --- Tamanho e posição -----------------------------------------------------------------------


def primary() -> QRect:
    return QGuiApplication.primaryScreen().availableGeometry()


def test_off_screen_geometry_is_centered(open_window: WindowFactory) -> None:
    save_preferences(UserPreferences(window_geometry="6000,4000,600,700,0"))
    window = open_window()
    assert window.geometry() == centered(QSize(600, 700), primary())
    assert primary().contains(window.geometry().center())


def test_too_large_geometry_is_shrunk_to_the_screen(open_window: WindowFactory) -> None:
    save_preferences(UserPreferences(window_geometry="0,0,9000,9000,0"))
    window = open_window()
    assert window.size() == primary().size()


def test_invalid_geometry_keeps_the_initial_size(open_window: WindowFactory) -> None:
    save_preferences(UserPreferences(window_geometry="AdnQywADAAA="))
    window = open_window()
    assert window.size() == QSize(*INITIAL_SIZE)


def test_maximized_window_is_restored_maximized(open_window: WindowFactory) -> None:
    save_preferences(UserPreferences(window_geometry="10,20,600,700,1"))
    window = open_window()
    window.show_window()
    assert window.isMaximized()
    window.close()
    geometry = saved().window_geometry
    assert geometry is not None
    assert geometry.endswith(",1")


def test_geometry_text_round_trip() -> None:
    geometry = WindowGeometry(QRect(-1910, 25, 1280, 900), maximized=True)
    assert encode_geometry(geometry) == "-1910,25,1280,900,1"
    assert decode_geometry(encode_geometry(geometry)) == geometry


@pytest.mark.parametrize(
    "text", ["", None, "1,2,3", "a,b,c,d,e", "1,2,0,10,0", "1,2,10,-5,0", "1,2,10,10,2"]
)
def test_unknown_geometry_text_is_ignored(text: str | None) -> None:
    assert decode_geometry(text) is None


SCREEN_1 = QRect(0, 0, 1920, 1040)
SCREEN_2 = QRect(1920, 0, 2560, 1400)  # segundo monitor, à direita
MINIMUM = QSize(*MINIMUM_SIZE)


def test_window_on_a_second_monitor_stays_there() -> None:
    rect = QRect(2200, 100, 1100, 800)
    assert fit_on_screens(rect, [SCREEN_1, SCREEN_2], SCREEN_1, MINIMUM) == rect


def test_window_of_a_disconnected_monitor_is_centered() -> None:
    rect = QRect(2200, 100, 1100, 800)
    assert fit_on_screens(rect, [SCREEN_1], SCREEN_1, MINIMUM) == QRect(410, 120, 1100, 800)


def test_size_is_kept_between_minimum_and_screen() -> None:
    small = fit_on_screens(QRect(10, 10, 100, 100), [SCREEN_1], SCREEN_1, MINIMUM)
    assert small.size() == MINIMUM
    big = fit_on_screens(QRect(10, 10, 5000, 5000), [SCREEN_1], SCREEN_1, MINIMUM)
    assert big.size() == SCREEN_1.size()
