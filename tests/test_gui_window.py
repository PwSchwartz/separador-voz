"""Testes da janela com pytest-qt: Pipeline, hardware, vídeo e diálogos falsos."""

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QUrl
from pytestqt.qtbot import QtBot

from separador import config
from separador.errors import SeparadorError
from separador.gui.app import load_stylesheet, setup_logging
from separador.gui.controller import ALL_TRACKS_LABEL, NO_OUTPUT_MESSAGE, Controller
from separador.gui.dialogs import ErrorDialog, error_details, video_file_filter
from separador.gui.main_window import (
    CHECKING_GPU,
    PROGRESS_STEPS,
    STACK_BELOW_WIDTH,
    MainWindow,
    format_clock,
    format_seconds,
)
from separador.gui.widgets import STEP_ICONS, DropArea, StepState, wrappable_path
from separador.models import Device, Precision, StepName
from tests.gui_fakes import (
    GPU_REASON,
    HARDWARE,
    FakeDialogs,
    FakeMedia,
    FakePipeline,
    fake_choose_device,
    one_track,
)

VIDEO = Path("C:/videos/partida.mkv")
LOG = Path("C:/logs/separador.log")
TIMEOUT_MS = 10_000


@pytest.fixture(autouse=True)
def app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Preferências numa pasta temporária: os testes nunca tocam as do usuário."""
    folder = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: folder)
    return folder


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def media() -> FakeMedia:
    return FakeMedia()


@pytest.fixture
def dialogs() -> FakeDialogs:
    return FakeDialogs()


@pytest.fixture
def controller(pipeline: FakePipeline, media: FakeMedia) -> Iterator[Controller]:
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
def window(controller: Controller, dialogs: FakeDialogs, qtbot: QtBot) -> MainWindow:
    window = MainWindow(controller, dialogs, LOG)
    qtbot.addWidget(window)
    return window


def load_video(window: MainWindow, qtbot: QtBot, path: Path = VIDEO) -> None:
    window.set_video(path)
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)


def states(window: MainWindow) -> list[StepState]:
    """Estados das etapas de sempre (a de baixar modelos está em test_gui_models.py)."""
    others = (StepName.TRANSLATE, StepName.DOWNLOAD_MODELS)
    return [window.step_list.state(step) for step in StepName if step not in others]


def finish_job(controller: Controller, qtbot: QtBot) -> None:
    qtbot.waitUntil(lambda: not controller.busy, timeout=TIMEOUT_MS)


# --- Estado inicial e escolha do vídeo --------------------------------------------------


def test_process_is_disabled_without_video(window: MainWindow) -> None:
    assert not window.process_button.isEnabled()
    assert window.validation_hint.text() == "Escolha um vídeo."
    assert not window.video_details.isVisible()
    assert window.device_reason.text() == CHECKING_GPU
    assert not window.translate_combo.isEnabled()
    assert window.translate_combo.toolTip() == "Disponível numa próxima versão"
    assert window.windowTitle() == config.APP_NAME


def test_choosing_video_fills_the_tracks(
    window: MainWindow, dialogs: FakeDialogs, qtbot: QtBot
) -> None:
    dialogs.video = VIDEO
    window.choose_button.click()
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    combo = window.track_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Faixa 0: Jogo",
        "Faixa 1",
        ALL_TRACKS_LABEL,
    ]
    assert combo.isEnabled()
    assert combo.currentText() == ALL_TRACKS_LABEL
    assert window.video_name.text() == "partida.mkv"
    assert window.video_info.text() == "Duração 0:15 · 2 faixas de áudio"
    assert window.output_dir_label.text() == f"{wrappable_path(VIDEO.parent)} (pasta do vídeo)"
    assert window.current_state().track is None
    combo.setCurrentIndex(1)
    assert window.current_state().track == 1


def test_single_track_disables_the_combo(
    window: MainWindow, media: FakeMedia, qtbot: QtBot
) -> None:
    media.infos[VIDEO] = one_track()
    load_video(window, qtbot)
    assert window.track_combo.count() == 1
    assert not window.track_combo.isEnabled()
    assert window.video_info.text() == "Duração 1:15 · 1 faixa de áudio"


def test_process_waits_for_the_tracks(window: MainWindow, media: FakeMedia) -> None:
    media.held.add(VIDEO)
    window.set_video(VIDEO)
    assert not window.process_button.isEnabled()
    assert window.validation_hint.text() == "Lendo o vídeo…"
    media.release.set()  # o pytest-qt fecha a janela antes do teardown das fixtures


def test_unreadable_video_shows_the_error(
    window: MainWindow, media: FakeMedia, dialogs: FakeDialogs, qtbot: QtBot
) -> None:
    error = SeparadorError("O arquivo não é um vídeo válido.", "ffprobe: invalid data")
    media.errors[VIDEO] = error
    window.set_video(VIDEO)
    qtbot.waitUntil(lambda: bool(dialogs.errors), timeout=TIMEOUT_MS)
    assert dialogs.errors == [(error, LOG)]
    assert not window.process_button.isEnabled()
    assert window.current_state().video is None


def test_dropped_video_is_loaded(window: MainWindow, qtbot: QtBot) -> None:
    window.drop_area.file_dropped.emit(VIDEO)
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    assert window.video_name.text() == "partida.mkv"


def test_drop_area_accepts_only_supported_videos(tmp_path: Path) -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "nota.txt"))])
    assert DropArea.video_from(mime) is None
    mime.setUrls(
        [
            QUrl.fromLocalFile(str(tmp_path / "nota.txt")),
            QUrl.fromLocalFile(str(tmp_path / "a.MP4")),
        ]
    )
    assert DropArea.video_from(mime) == tmp_path / "a.MP4"
    mime.setUrls([QUrl("https://exemplo.com/video.mp4")])
    assert DropArea.video_from(mime) is None


# --- Opções ---------------------------------------------------------------------------


def test_screen_options_reach_the_state(
    window: MainWindow, dialogs: FakeDialogs, qtbot: QtBot
) -> None:
    load_video(window, qtbot)
    dialogs.folder = Path("D:/saida")
    window.change_dir_button.click()
    window.language_combo.setCurrentIndex(window.language_combo.findData("ja"))
    window.precision.button_for(Precision.MAX).click()
    window.max_chars.setValue(30)
    window.max_lines.setValue(1)
    window.background_check.setChecked(False)
    window.device_buttons[Device.CPU].click()
    state = window.current_state()
    assert (state.output_dir, state.language, state.precision) == (
        Path("D:/saida"),
        "ja",
        Precision.MAX,
    )
    assert (state.max_chars, state.max_lines, state.device) == (30, 1, Device.CPU)
    assert (state.voice, state.background, state.subtitles) == (True, False, True)
    assert window.output_dir_label.text() == wrappable_path(Path("D:/saida"))


def test_language_list_starts_with_detection(window: MainWindow) -> None:
    combo = window.language_combo
    assert combo.itemText(0) == "Detectar automaticamente"
    assert combo.itemData(0) is None
    names = [combo.itemText(i) for i in range(1, combo.count())]
    assert names[:4] == ["Português", "Inglês", "Espanhol", "Japonês"]


def test_unchecking_every_output_disables_process(window: MainWindow, qtbot: QtBot) -> None:
    load_video(window, qtbot)
    for check in (window.voice_check, window.background_check, window.subtitles_check):
        check.setChecked(False)
    assert not window.process_button.isEnabled()
    assert window.validation_hint.text() == NO_OUTPUT_MESSAGE


def test_unchecking_subtitles_skips_their_steps(window: MainWindow) -> None:
    window.subtitles_check.setChecked(False)
    assert states(window) == [
        StepState.WAITING,
        StepState.WAITING,
        StepState.SKIPPED,
        StepState.SKIPPED,
        StepState.WAITING,
    ]


def test_hardware_decision_is_shown(
    window: MainWindow, controller: Controller, qtbot: QtBot
) -> None:
    with qtbot.waitSignal(controller.hardware_ready, timeout=TIMEOUT_MS):
        controller.check_hardware()
    assert window.device_reason.text() == f"GPU (CUDA): {GPU_REASON}"
    window.device_buttons[Device.CPU].click()
    assert window.device_reason.text() == "CPU: Escolhido pelo usuário."


# --- Processamento ----------------------------------------------------------------------


def test_progress_updates_icons_and_bar(
    window: MainWindow, controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    load_video(window, qtbot)
    window.process_button.click()
    qtbot.waitUntil(lambda: window.progress_bar.value() == 600, timeout=TIMEOUT_MS)
    assert states(window) == [
        StepState.DONE,
        StepState.DONE,
        StepState.RUNNING,
        StepState.WAITING,
        StepState.WAITING,
    ]
    icon = window.step_list._icons[StepName.TRANSCRIBE]
    assert icon.text() == STEP_ICONS[StepState.RUNNING]
    assert icon.property("state") == "running"
    assert window.step_message.text() == "Transcrevendo a fala…"
    assert window.process_button.text() == "Processando…"
    assert not window.process_button.isEnabled()
    assert window.cancel_button.isEnabled()
    assert not window.choose_button.isEnabled()
    assert not window.voice_check.isEnabled()
    pipeline.release.set()
    finish_job(controller, qtbot)


def test_success_shows_the_summary(
    window: MainWindow, controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.warnings = ("A tradução ainda não está disponível nesta versão.",)
    load_video(window, qtbot)
    window.process_button.click()
    finish_job(controller, qtbot)
    folder = VIDEO.parent / VIDEO.stem
    assert states(window) == [StepState.DONE] * 5
    assert window.progress_bar.value() == PROGRESS_STEPS
    assert window.step_message.text() == "Concluído."
    assert window.process_button.text() == "Processar"
    assert window.process_button.isEnabled()
    assert not window.cancel_button.isEnabled()
    assert window.result_card.isVisibleTo(window)
    assert window.result_folder.text() == wrappable_path(folder)
    assert window.result_files.text() == "voz.wav, fundo.wav, legenda.srt"
    assert window.result_language.text() == "en"
    assert window.result_device.text() == "GPU (CUDA)"
    assert window.result_time.text() == "7,3 s"
    assert window.warnings_label.text() == (
        "Aviso: A tradução ainda não está disponível nesta versão."
    )
    assert window.track_combo.isEnabled()


def test_open_folder_uses_the_result_folder(
    window: MainWindow, controller: Controller, dialogs: FakeDialogs, qtbot: QtBot
) -> None:
    load_video(window, qtbot)
    window.process_button.click()
    finish_job(controller, qtbot)
    window.open_folder_button.click()
    assert dialogs.opened == [VIDEO.parent / VIDEO.stem]


def test_choosing_another_video_hides_the_result(
    window: MainWindow, controller: Controller, qtbot: QtBot
) -> None:
    load_video(window, qtbot)
    window.process_button.click()
    finish_job(controller, qtbot)
    load_video(window, qtbot, Path("C:/videos/outra.mp4"))
    assert not window.result_card.isVisibleTo(window)
    assert window.progress_bar.value() == 0
    assert states(window) == [StepState.WAITING] * 5


def test_error_opens_the_dialog(
    window: MainWindow,
    controller: Controller,
    pipeline: FakePipeline,
    dialogs: FakeDialogs,
    qtbot: QtBot,
) -> None:
    pipeline.mode = "fail"
    load_video(window, qtbot)
    window.process_button.click()
    finish_job(controller, qtbot)
    [(error, log)] = dialogs.errors
    assert (error.user_message, error.detail, log) == (
        "Não foi possível separar a voz.",
        "CUDA error 999",
        LOG,
    )
    assert window.step_list.state(StepName.TRANSCRIBE) is StepState.INTERRUPTED
    assert window.step_message.text() == "O processamento falhou."
    assert not window.result_card.isVisibleTo(window)
    assert window.process_button.isEnabled()


def test_cancel_button_cancels_the_job(
    window: MainWindow, controller: Controller, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    pipeline.mode = "wait"
    load_video(window, qtbot)
    window.process_button.click()
    qtbot.waitUntil(lambda: window.progress_bar.value() == 600, timeout=TIMEOUT_MS)
    window.cancel_button.click()
    assert not window.cancel_button.isEnabled()
    finish_job(controller, qtbot)
    assert window.step_message.text() == "Cancelado."
    assert window.step_list.state(StepName.TRANSCRIBE) is StepState.INTERRUPTED
    assert window.process_button.isEnabled()


# --- Fechar a janela ------------------------------------------------------------------------


def test_closing_while_processing_cancels_then_closes(
    window: MainWindow,
    controller: Controller,
    pipeline: FakePipeline,
    dialogs: FakeDialogs,
    qtbot: QtBot,
) -> None:
    pipeline.mode = "wait"
    window.show()
    load_video(window, qtbot)
    window.process_button.click()
    qtbot.waitUntil(lambda: window.progress_bar.value() == 600, timeout=TIMEOUT_MS)
    window.close()
    assert window.isVisible()  # espera a limpeza antes de fechar
    finish_job(controller, qtbot)
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=TIMEOUT_MS)
    assert dialogs.confirmations == 1
    assert window.step_message.text() == "Cancelado."


def test_closing_can_be_refused(
    window: MainWindow,
    controller: Controller,
    pipeline: FakePipeline,
    dialogs: FakeDialogs,
    qtbot: QtBot,
) -> None:
    pipeline.mode = "wait"
    dialogs.confirm = False
    window.show()
    load_video(window, qtbot)
    window.process_button.click()
    qtbot.waitUntil(lambda: window.progress_bar.value() == 600, timeout=TIMEOUT_MS)
    window.close()
    assert window.isVisible()
    assert controller.busy
    pipeline.release.set()
    finish_job(controller, qtbot)
    assert window.isVisible()
    assert window.result_card.isVisibleTo(window)


def test_closing_when_idle_closes_at_once(
    window: MainWindow, dialogs: FakeDialogs, qtbot: QtBot
) -> None:
    window.show()
    window.close()
    assert not window.isVisible()
    assert dialogs.confirmations == 0


# --- Layout e estilo ----------------------------------------------------------------------


def test_columns_stack_in_a_narrow_window(window: MainWindow, qtbot: QtBot) -> None:
    window.show()
    window.resize(STACK_BELOW_WIDTH - 100, 800)
    qtbot.waitUntil(
        lambda: window.columns.direction() is window.columns.Direction.TopToBottom,
        timeout=TIMEOUT_MS,
    )
    window.resize(STACK_BELOW_WIDTH + 200, 800)
    qtbot.waitUntil(
        lambda: window.columns.direction() is window.columns.Direction.LeftToRight,
        timeout=TIMEOUT_MS,
    )


def test_stylesheet_points_to_the_package_icons() -> None:
    stylesheet = load_stylesheet()
    assert "@ICONS@" not in stylesheet
    assert "#111317" in stylesheet
    for icon in ("check.svg", "chevron-down.svg", "chevron-up.svg"):
        url = stylesheet.split(icon)[0].rsplit("url(", 1)[1] + icon
        assert Path(url).is_file(), url


# --- Diálogos e formatos -----------------------------------------------------------------


def test_error_dialog_shows_details_on_demand(qtbot: QtBot) -> None:
    error = SeparadorError("Não foi possível separar a voz.", "CUDA error 999")
    dialog = ErrorDialog(error, LOG)
    qtbot.addWidget(dialog)
    dialog.show()
    assert not dialog.details.isVisible()
    dialog.details_button.click()
    assert dialog.details.isVisible()
    assert dialog.details.toPlainText() == f"CUDA error 999\n\nArquivo de log: {LOG}"


def test_error_details_without_detail_or_log() -> None:
    assert error_details(SeparadorError("Falhou."), None) == "Sem detalhe técnico."


def test_video_filter_lists_supported_extensions() -> None:
    assert video_file_filter() == "Vídeos (*.mp4 *.mkv *.mov *.avi *.wav *.mp3 *.flac)"


@pytest.mark.parametrize(("seconds", "expected"), [(0, "0:00"), (75.4, "1:15"), (3725, "1:02:05")])
def test_format_clock(seconds: float, expected: str) -> None:
    assert format_clock(seconds) == expected


@pytest.mark.parametrize(("seconds", "expected"), [(7.29, "7,3 s"), (125, "2 min 05 s")])
def test_format_seconds(seconds: float, expected: str) -> None:
    assert format_seconds(seconds) == expected


def test_wrappable_path_only_adds_invisible_breaks() -> None:
    text = wrappable_path(Path("C:/Users/alguem/Videos/partida"))
    assert text.replace("\u200b", "") == str(Path("C:/Users/alguem/Videos/partida"))
    assert text.count("\u200b") == 4


def test_empty_hint_is_hidden(window: MainWindow, qtbot: QtBot) -> None:
    window.show()
    assert window.validation_hint.isVisible()
    load_video(window, qtbot)
    assert not window.validation_hint.isVisible()


# --- Log ------------------------------------------------------------------------------


@pytest.fixture
def restored_root_logger() -> Iterator[logging.Logger]:
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield root
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def test_logging_without_console_uses_a_null_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restored_root_logger: logging.Logger
) -> None:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path)
    monkeypatch.setattr(sys, "stderr", None)
    log_path = setup_logging()
    assert log_path == tmp_path / config.LOG_DIRNAME / config.LOG_FILENAME
    new = [h for h in restored_root_logger.handlers if type(h) is logging.NullHandler]
    assert len(new) == 1
