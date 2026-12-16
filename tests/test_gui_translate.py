"""Tradução na interface: opções da janela, preferências e o diálogo de .srt existente."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from separador import config
from separador.errors import SeparadorError
from separador.gui.controller import Controller
from separador.gui.main_window import CHECKING_GPU, MainWindow
from separador.gui.translate_dialog import CANCELLED, SKIPPED, TranslateDialog, TranslateOptions
from separador.gui.widgets import StepState
from separador.models import (
    Device,
    GpuInfo,
    HardwareInfo,
    StepName,
    SubtitleRules,
    SubtitleTranslationJob,
    TranslationQuality,
)
from separador.preferences import UserPreferences, load_preferences, save_preferences
from tests.gui_fakes import (
    HARDWARE,
    FakeDialogs,
    FakeMedia,
    FakePipeline,
    FakeSubtitleTranslator,
    fake_choose_device,
)

VIDEO = Path("C:/videos/partida.mkv")
SUBTITLE = Path("C:/videos/legenda.srt")
TIMEOUT_MS = 10_000
SMALL_GPU = HardwareInfo((GpuInfo(0, "GPU pequena", 6.0, 5.5, "1.0"),), 8)
NATURAL, STANDARD = TranslationQuality.NATURAL, TranslationQuality.STANDARD


@pytest.fixture(autouse=True)
def app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preferências numa pasta temporária: os testes nunca tocam as do usuário."""
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")


class Screen:
    """Janela com tudo falso; o hardware só é detectado em `detect`."""

    def __init__(self, qtbot: QtBot, hardware: HardwareInfo) -> None:
        self.qtbot = qtbot
        self.pipeline = FakePipeline()
        self.dialogs = FakeDialogs()
        self.controller = Controller(
            pipeline_factory=lambda: self.pipeline,
            hardware_detector=lambda: hardware,
            device_chooser=fake_choose_device,
            media_inspector=FakeMedia(),
        )
        self.window = MainWindow(self.controller, self.dialogs)
        qtbot.addWidget(self.window)
        self.window.show()

    def detect(self) -> None:
        self.controller.check_hardware()
        self.qtbot.waitUntil(lambda: self.controller.hardware is not None, timeout=TIMEOUT_MS)

    def choose_target(self, code: str) -> None:
        combo = self.window.translate_combo
        combo.setCurrentIndex(combo.findData(code))

    def start(self) -> None:
        window = self.window
        window.set_video(VIDEO)
        self.qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
        window.process_button.click()

    def process(self) -> None:
        self.start()
        self.wait_idle()

    def wait_idle(self) -> None:
        self.qtbot.waitUntil(lambda: not self.controller.busy, timeout=TIMEOUT_MS)


OpenScreen = Callable[..., Screen]


@pytest.fixture
def open_screen(qtbot: QtBot) -> Iterator[OpenScreen]:
    screens: list[Screen] = []

    def factory(hardware: HardwareInfo = HARDWARE) -> Screen:
        screens.append(Screen(qtbot, hardware))
        return screens[-1]

    yield factory
    for screen in screens:
        screen.pipeline.release.set()
        screen.controller.shutdown()


# --- Janela --------------------------------------------------------------------------------


def test_languages_offered(open_screen: OpenScreen) -> None:
    combo = open_screen().window.translate_combo
    assert combo.isEnabled()
    codes = [combo.itemData(index) for index in range(combo.count())]
    assert codes == [None, *config.SPOKEN_LANGUAGES]
    assert combo.itemText(0) == "Não traduzir"
    assert combo.currentData() is None


def test_chosen_language_goes_to_the_job(open_screen: OpenScreen) -> None:
    screen = open_screen()
    screen.detect()
    assert screen.window.step_list.state(StepName.TRANSLATE) is StepState.SKIPPED
    screen.choose_target("ja")
    assert screen.window.step_list.state(StepName.TRANSLATE) is StepState.WAITING
    screen.window.natural.check.click()
    screen.process()
    [job] = screen.pipeline.jobs
    assert (job.target_language, job.translation_quality) == ("ja", NATURAL)
    assert screen.window.step_list.state(StepName.TRANSLATE) is StepState.DONE
    assert "legenda.ja.srt" in screen.window.result_files.text()


def test_without_the_subtitle_there_is_no_translation(open_screen: OpenScreen) -> None:
    screen = open_screen()
    screen.choose_target("en")
    screen.window.subtitles_check.setChecked(False)
    assert not screen.window.translate_combo.isEnabled()
    assert not screen.window.natural.check.isEnabled()
    assert screen.window.step_list.state(StepName.TRANSLATE) is StepState.SKIPPED
    screen.process()
    assert screen.pipeline.jobs[0].target_language is None
    assert screen.window.translate_combo.currentData() == "en"  # a escolha continua lá


def test_inputs_are_disabled_while_processing(open_screen: OpenScreen) -> None:
    screen = open_screen()
    screen.detect()
    screen.pipeline.mode = "wait"
    window = screen.window
    inputs = (window.translate_combo, window.natural.check, window.translate_action)
    screen.start()
    assert not any(widget.isEnabled() for widget in inputs)
    screen.pipeline.release.set()
    screen.wait_idle()
    assert all(widget.isEnabled() for widget in inputs)


# --- Tradução natural ------------------------------------------------------------------------


def test_natural_label_tells_the_memory_needed() -> None:
    assert config.NATURAL_TRANSLATION_LABEL == "Tradução natural (mais lenta, exige GPU com ≥ 7 GB)"


def test_natural_is_available_with_enough_memory(open_screen: OpenScreen) -> None:
    screen = open_screen()
    natural = screen.window.natural
    assert not natural.check.isEnabled()
    assert natural.reason.text() == CHECKING_GPU
    screen.detect()
    assert natural.check.isEnabled()
    assert not natural.reason.isVisible()


@pytest.mark.parametrize(
    ("hardware", "reason"),
    [
        (SMALL_GPU, "A GPU GPU pequena tem 6.0 GB de VRAM"),
        (HardwareInfo((), 8), "Nenhuma GPU NVIDIA foi encontrada."),
    ],
)
def test_natural_is_disabled_with_the_reason(
    open_screen: OpenScreen, hardware: HardwareInfo, reason: str
) -> None:
    save_preferences(UserPreferences(target_language="en", translation_quality=NATURAL))
    screen = open_screen(hardware)
    screen.detect()
    natural = screen.window.natural
    assert not natural.check.isEnabled()
    assert not natural.check.isChecked()
    assert natural.reason.isVisible()
    assert natural.reason.text().startswith(reason)
    screen.process()
    assert screen.pipeline.jobs[0].translation_quality is STANDARD
    # A preferência continua valendo para quando houver GPU.
    assert screen.window.current_preferences().translation_quality is NATURAL


def test_natural_follows_the_chosen_device(open_screen: OpenScreen) -> None:
    screen = open_screen()
    screen.detect()
    natural = screen.window.natural
    natural.check.click()
    screen.window.device_buttons[Device.CPU].setChecked(True)
    assert not natural.check.isEnabled()
    assert "exige a GPU" in natural.reason.text()
    assert natural.quality() is STANDARD
    screen.window.device_buttons[Device.AUTO].setChecked(True)
    assert natural.check.isChecked()
    assert natural.quality() is NATURAL


# --- Preferências ----------------------------------------------------------------------------


def test_choices_are_saved_and_restored(open_screen: OpenScreen) -> None:
    screen = open_screen()
    screen.detect()
    screen.choose_target("ko")
    screen.window.natural.check.click()
    screen.window.save_now()
    saved = load_preferences()
    assert (saved.target_language, saved.translation_quality) == ("ko", NATURAL)
    other = open_screen().window
    assert other.translate_combo.currentData() == "ko"
    assert other.natural.wanted_quality() is NATURAL


def test_restoring_defaults_turns_the_translation_off(open_screen: OpenScreen) -> None:
    save_preferences(UserPreferences(target_language="en", translation_quality=NATURAL))
    screen = open_screen()
    screen.window.restore_defaults_action.trigger()
    assert screen.window.translate_combo.currentData() is None
    assert screen.window.natural.wanted_quality() is STANDARD


# --- Diálogo ---------------------------------------------------------------------------------


def test_menu_opens_the_dialog_with_the_choices_of_the_window(open_screen: OpenScreen) -> None:
    screen = open_screen(SMALL_GPU)
    screen.detect()
    screen.choose_target("es")
    screen.window.max_chars.setValue(30)
    screen.window.translate_action.trigger()
    [options] = screen.dialogs.translate_options
    assert options.target_language == "es"
    assert options.rules == SubtitleRules(max_chars_per_line=30)
    assert options.natural_problem is not None


class DialogScreen:
    """Diálogo aberto, com a tradução, o seletor de arquivo e os erros falsos."""

    def __init__(
        self, qtbot: QtBot, mode: str = "ok", options: TranslateOptions | None = None
    ) -> None:
        self.qtbot = qtbot
        self.translator = FakeSubtitleTranslator(mode)
        self.prompts = FakeDialogs()
        self.errors: list[SeparadorError] = []
        self.dialog = TranslateDialog(
            self.translator, options or TranslateOptions(), self.prompts, self._show_error
        )
        qtbot.addWidget(self.dialog)
        self.dialog.show()

    def _show_error(self, parent: QWidget, error: SeparadorError) -> None:
        self.errors.append(error)

    def choose_and_start(self) -> None:
        self.prompts.subtitle = SUBTITLE
        self.dialog.choose_button.click()
        self.dialog.translate_button.click()

    def wait_idle(self) -> None:
        self.qtbot.waitUntil(lambda: not self.dialog.controller.busy, timeout=TIMEOUT_MS)


def test_dialog_translates_the_chosen_file(qtbot: QtBot) -> None:
    rules = SubtitleRules(max_lines=1)
    options = TranslateOptions("ja", True, None, Device.CUDA, rules, Path("C:/videos"))
    screen = DialogScreen(qtbot, options=options)
    dialog = screen.dialog
    assert not dialog.translate_button.isEnabled()
    screen.translator.warnings = ("aviso",)
    screen.choose_and_start()
    assert screen.prompts.subtitle_starts == [Path("C:/videos")]
    assert dialog.file_label.text().replace("\u200b", "") == str(SUBTITLE)
    screen.wait_idle()
    assert screen.translator.jobs == [
        SubtitleTranslationJob(SUBTITLE, "ja", None, NATURAL, Device.CUDA, rules)
    ]
    assert dialog.message.text() == "Legenda gravada: legenda.ja.srt"
    assert dialog.warnings_label.text() == "Aviso: aviso"
    dialog.open_folder_button.click()
    assert screen.prompts.opened == [SUBTITLE.parent]


def test_dialog_source_language(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot)
    screen.dialog.source_combo.setCurrentIndex(screen.dialog.source_combo.findData("ko"))
    screen.choose_and_start()
    screen.wait_idle()
    assert screen.translator.jobs[0].source_language == "ko"


def test_giving_up_on_choosing_keeps_the_button_disabled(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot)
    screen.dialog.choose_button.click()
    assert not screen.dialog.translate_button.isEnabled()


def test_dialog_without_natural_translation(qtbot: QtBot) -> None:
    options = TranslateOptions(natural=True, natural_problem="Sem GPU.")
    screen = DialogScreen(qtbot, options=options)
    natural = screen.dialog.natural
    assert not natural.check.isEnabled()
    assert natural.reason.text() == "Sem GPU."
    screen.choose_and_start()
    screen.wait_idle()
    assert screen.translator.jobs[0].quality is STANDARD


def test_dialog_skipped(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot, "skip")
    screen.choose_and_start()
    screen.wait_idle()
    assert screen.dialog.message.text() == SKIPPED
    assert not screen.dialog.open_folder_button.isVisible()


def test_dialog_failure(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot, "fail")
    screen.choose_and_start()
    screen.wait_idle()
    assert [error.user_message for error in screen.errors] == ["Não foi possível traduzir."]
    assert screen.dialog.translate_button.isEnabled()


def test_dialog_cancel(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot, "wait")
    dialog = screen.dialog
    screen.choose_and_start()
    assert not dialog.translate_button.isEnabled()
    assert not dialog.natural.check.isEnabled()
    assert dialog.progress_bar.isVisible()
    dialog.cancel_button.click()
    screen.wait_idle()
    assert dialog.message.text() == CANCELLED
    assert not dialog.cancel_button.isVisible()


def test_closing_the_dialog_cancels_and_waits(qtbot: QtBot) -> None:
    screen = DialogScreen(qtbot, "wait")
    screen.choose_and_start()
    screen.dialog.close_button.click()
    qtbot.waitUntil(lambda: not screen.dialog.isVisible(), timeout=TIMEOUT_MS)
    assert not screen.dialog.controller.busy
    assert screen.errors == []
