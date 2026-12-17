"""Testes do diálogo "Modelos…" e da etapa "Baixar modelos" na janela."""

import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from separador import config
from separador.errors import ModelStorageError, SeparadorError
from separador.gui.controller import DISPLAYED_STEPS, Controller
from separador.gui.main_window import MainWindow
from separador.gui.models_dialog import (
    DELETED,
    DOWNLOAD_CANCELLED,
    DOWNLOAD_LABEL,
    PRECISION_READY_LABEL,
    READY_OFFLINE,
    SPEAKERS_READY_OFFLINE,
    TRANSLATION_READY_OFFLINE,
    Extra,
    ModelsDialog,
)
from separador.gui.widgets import StepList, StepState
from separador.model_manager import ModelManager
from separador.models import AiModel, Precision, ProgressEvent, StepName, TranslationQuality
from tests.fakes import (
    CAMPPLUS,
    DEMUCS,
    HY_MT_SMALL,
    LARGE,
    MEDIUM,
    NEMOTRON,
    SMALL,
    FakeModelStore,
)
from tests.gui_fakes import HARDWARE, FakeDialogs, FakeMedia, FakePipeline, fake_choose_device

TIMEOUT_MS = 10_000
BASE_STEPS = DISPLAYED_STEPS[1:]


class HeldStore(FakeModelStore):
    """Para depois da primeira parte até `release` ou o cancelamento liberar."""

    def __init__(self, installed: tuple[AiModel, ...] = ()) -> None:
        super().__init__(installed)
        self.reached = threading.Event()
        self.release = threading.Event()
        self.on_part = self._hold

    def _hold(self) -> None:
        self.reached.set()
        self.release.wait(TIMEOUT_MS / 1000)


class Screen:
    """Diálogo aberto com uma loja falsa, perguntas falsas e registro de erros."""

    def __init__(self, qtbot: QtBot, store: FakeModelStore, speakers: bool = False) -> None:
        self.qtbot = qtbot
        self.store = store
        self.prompts = FakeDialogs()
        self.errors: list[SeparadorError] = []
        self.dialog = ModelsDialog(
            ModelManager(store), self.prompts, self._show_error, speakers=speakers
        )
        qtbot.addWidget(self.dialog)
        self.dialog.show()
        self.wait_idle()

    def _show_error(self, parent: QWidget, error: SeparadorError) -> None:
        self.errors.append(error)

    def wait_idle(self) -> None:
        self.qtbot.waitUntil(lambda: not self.dialog.controller.busy, timeout=TIMEOUT_MS)

    def statuses(self) -> list[str]:
        return [label.text() for label in self.dialog.status_labels.values()]

    def buttons(self) -> list[tuple[str, bool]]:
        buttons = self.dialog.download_buttons.values()
        return [(button.text(), button.isEnabled()) for button in buttons]


@pytest.fixture
def open_screen(qtbot: QtBot) -> Iterator[Callable[[FakeModelStore], Screen]]:
    screens: list[Screen] = []

    def factory(store: FakeModelStore) -> Screen:
        screens.append(Screen(qtbot, store))
        return screens[-1]

    yield factory
    for screen in screens:
        if isinstance(screen.store, HeldStore):
            screen.store.release.set()
        screen.dialog.controller.shutdown()


OpenScreen = Callable[[FakeModelStore], Screen]


# --- Listar --------------------------------------------------------------------------------


def test_lists_models_and_disk_usage(open_screen: OpenScreen) -> None:
    screen = open_screen(FakeModelStore([DEMUCS, SMALL]))
    assert screen.statuses() == [
        "Baixado (84 MB)",
        "Baixado (484 MB)",
        "Não baixado (1,5 GB)",
        "Não baixado (3,1 GB)",
        "Não baixado (1,3 GB)",
        "Não baixado (5,1 GB)",
    ]
    assert screen.dialog.disk_label.text() == "Espaço em disco ocupado: 568 MB"
    assert screen.dialog.folder_label.text().replace("\u200b", "") == str(config.MODELS_DIR)
    assert screen.buttons() == [
        (PRECISION_READY_LABEL, False),
        *[(DOWNLOAD_LABEL, True)] * 4,
    ]
    assert screen.dialog.delete_button.isEnabled()
    assert not screen.dialog.progress_bar.isVisible()
    assert not screen.dialog.cancel_button.isVisible()


def test_nothing_to_delete(open_screen: OpenScreen) -> None:
    screen = open_screen(FakeModelStore())
    assert not screen.dialog.delete_button.isEnabled()


def test_precision_is_ready_only_with_the_separation_model_too(open_screen: OpenScreen) -> None:
    screen = open_screen(FakeModelStore([SMALL]))
    assert screen.buttons()[0] == (DOWNLOAD_LABEL, True)


# --- Baixar e cancelar ---------------------------------------------------------------------


def test_translation_model_is_downloaded_alone(open_screen: OpenScreen) -> None:
    screen = open_screen(FakeModelStore())
    screen.dialog.download_buttons[TranslationQuality.STANDARD].click()
    screen.wait_idle()
    assert screen.store.downloads == [HY_MT_SMALL]
    assert screen.dialog.message.text() == TRANSLATION_READY_OFFLINE
    button = screen.dialog.download_buttons[TranslationQuality.STANDARD]
    assert (button.text(), button.isEnabled()) == (PRECISION_READY_LABEL, False)


def test_speaker_models_appear_only_when_the_option_is_on(qtbot: QtBot) -> None:
    hidden = Screen(qtbot, FakeModelStore([NEMOTRON]))
    assert not {NEMOTRON, CAMPPLUS} & set(hidden.dialog.status_labels)
    assert Extra.SPEAKERS not in hidden.dialog.download_buttons
    # O espaço é o total do disco, e "Apagar" leva tudo: o que está escondido também conta.
    assert hidden.dialog.disk_label.text() == "Espaço em disco ocupado: 400 MB"
    hidden.dialog.controller.shutdown()

    shown = Screen(qtbot, FakeModelStore([NEMOTRON]), speakers=True)
    assert shown.statuses()[-2:] == ["Baixado (400 MB)", "Não baixado (28 MB)"]
    button = shown.dialog.download_buttons[Extra.SPEAKERS]  # um botão para os dois
    assert len(shown.buttons()) == 6
    layout = shown.dialog.layout()
    assert layout is not None

    def fits() -> bool:
        return shown.dialog.height() >= layout.totalHeightForWidth(shown.dialog.width())

    qtbot.waitUntil(fits, timeout=TIMEOUT_MS)  # a lista maior não corta o texto
    button.click()
    shown.wait_idle()
    qtbot.waitUntil(lambda: shown.statuses()[-1] == "Baixado (28 MB)", timeout=TIMEOUT_MS)
    assert shown.store.downloads == [CAMPPLUS]
    assert shown.dialog.message.text() == SPEAKERS_READY_OFFLINE
    assert (button.text(), button.isEnabled()) == (PRECISION_READY_LABEL, False)
    shown.dialog.controller.shutdown()


def test_download_shows_progress_and_updates_the_list(
    open_screen: OpenScreen, qtbot: QtBot
) -> None:
    store = HeldStore((DEMUCS,))
    screen = open_screen(store)
    dialog = screen.dialog
    dialog.download_buttons[Precision.BALANCED].click()
    qtbot.waitUntil(lambda: "25%" in dialog.message.text(), timeout=TIMEOUT_MS)
    assert dialog.message.text() == "Baixando o modelo Whisper medium: 25% (382 MB de 1,5 GB)"
    assert dialog.progress_bar.isVisible()
    assert dialog.progress_bar.value() == 250
    assert dialog.cancel_button.isEnabled()
    assert not dialog.delete_button.isEnabled()
    assert not any(enabled for _, enabled in screen.buttons())

    store.release.set()
    qtbot.waitUntil(lambda: dialog.message.text() == READY_OFFLINE, timeout=TIMEOUT_MS)
    screen.wait_idle()
    qtbot.waitUntil(lambda: screen.statuses()[2] == "Baixado (1,5 GB)", timeout=TIMEOUT_MS)
    assert screen.buttons()[1] == (PRECISION_READY_LABEL, False)
    assert not dialog.progress_bar.isVisible()
    assert screen.errors == []


def test_cancelled_download_keeps_what_arrived_and_can_resume(
    open_screen: OpenScreen, qtbot: QtBot
) -> None:
    store = HeldStore((DEMUCS,))
    screen = open_screen(store)
    dialog = screen.dialog
    dialog.download_buttons[Precision.MAX].click()
    qtbot.waitUntil(store.reached.is_set, timeout=TIMEOUT_MS)
    dialog.cancel_button.click()
    assert dialog.message.text() == "Cancelando…"
    assert not dialog.cancel_button.isEnabled()
    store.release.set()
    qtbot.waitUntil(lambda: dialog.message.text() == DOWNLOAD_CANCELLED, timeout=TIMEOUT_MS)
    qtbot.waitUntil(lambda: "Incompleto" in screen.statuses()[3], timeout=TIMEOUT_MS)
    screen.wait_idle()
    assert screen.errors == []

    dialog.download_buttons[Precision.MAX].click()
    qtbot.waitUntil(lambda: screen.statuses()[3] == "Baixado (3,1 GB)", timeout=TIMEOUT_MS)
    assert store.downloads == [LARGE, LARGE]


def test_offline_download_shows_the_error(open_screen: OpenScreen, qtbot: QtBot) -> None:
    store = FakeModelStore()
    store.offline = True
    screen = open_screen(store)
    screen.dialog.download_buttons[Precision.FAST].click()
    qtbot.waitUntil(lambda: len(screen.errors) == 1, timeout=TIMEOUT_MS)
    assert "Sem conexão" in screen.errors[0].user_message
    screen.wait_idle()
    qtbot.waitUntil(lambda: screen.buttons()[0] == (DOWNLOAD_LABEL, True), timeout=TIMEOUT_MS)


def test_closing_during_a_download_cancels_it_first(open_screen: OpenScreen, qtbot: QtBot) -> None:
    store = HeldStore()
    screen = open_screen(store)
    screen.dialog.download_buttons[Precision.FAST].click()
    qtbot.waitUntil(store.reached.is_set, timeout=TIMEOUT_MS)
    screen.dialog.close_button.click()
    assert screen.dialog.isVisible()  # espera o download parar
    store.release.set()
    qtbot.waitUntil(lambda: not screen.dialog.isVisible(), timeout=TIMEOUT_MS)
    assert not screen.dialog.controller.downloading
    assert store.downloads == [DEMUCS]
    assert store.received[DEMUCS] < 84_000_000


# --- Apagar --------------------------------------------------------------------------------


def test_delete_asks_first(open_screen: OpenScreen, qtbot: QtBot) -> None:
    store = FakeModelStore([DEMUCS, MEDIUM])
    screen = open_screen(store)
    screen.prompts.confirm_delete = False
    screen.dialog.delete_button.click()
    assert screen.prompts.delete_questions == ["1,6 GB"]
    assert store.deletions == 0

    screen.prompts.confirm_delete = True
    screen.dialog.delete_button.click()
    qtbot.waitUntil(lambda: screen.dialog.message.text() == DELETED, timeout=TIMEOUT_MS)
    qtbot.waitUntil(lambda: screen.statuses()[0] == "Não baixado (84 MB)", timeout=TIMEOUT_MS)
    screen.wait_idle()
    assert store.deletions == 1
    assert screen.dialog.disk_label.text() == "Espaço em disco ocupado: 0 MB"
    assert not screen.dialog.delete_button.isEnabled()


def test_delete_failure_shows_the_error(open_screen: OpenScreen, qtbot: QtBot) -> None:
    class LockedStore(FakeModelStore):
        def delete_all(self) -> None:
            raise ModelStorageError("Não foi possível apagar todos os modelos.")

    screen = open_screen(LockedStore([DEMUCS]))
    screen.dialog.delete_button.click()
    qtbot.waitUntil(lambda: len(screen.errors) == 1, timeout=TIMEOUT_MS)
    assert isinstance(screen.errors[0], ModelStorageError)


# --- Janela principal ------------------------------------------------------------------------


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def window(
    qtbot: QtBot, pipeline: FakePipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MainWindow]:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    controller = Controller(
        pipeline_factory=lambda: pipeline,
        hardware_detector=lambda: HARDWARE,
        device_chooser=fake_choose_device,
        media_inspector=FakeMedia(),
    )
    window = MainWindow(controller, FakeDialogs(), models=ModelManager(FakeModelStore()))
    qtbot.addWidget(window)
    yield window
    pipeline.release.set()
    controller.shutdown()


def test_menu_opens_the_dialog_and_is_disabled_during_a_job(
    window: MainWindow, pipeline: FakePipeline, qtbot: QtBot
) -> None:
    dialogs = window._dialogs
    assert isinstance(dialogs, FakeDialogs)
    window.models_action.trigger()
    assert dialogs.models_shown == 1
    pipeline.mode = "wait"
    window.set_video(Path("C:/videos/partida.mkv"))
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    window.process_button.click()
    assert not window.models_action.isEnabled()
    pipeline.release.set()
    qtbot.waitUntil(window.models_action.isEnabled, timeout=TIMEOUT_MS)


def test_download_step_appears_only_when_it_runs(qtbot: QtBot) -> None:
    steps = StepList(DISPLAYED_STEPS)
    qtbot.addWidget(steps)
    steps.reset(BASE_STEPS)
    steps.show()
    title = steps._titles[StepName.DOWNLOAD_MODELS]
    assert not title.isVisible()
    steps.advance_to(StepName.DOWNLOAD_MODELS)
    assert title.isVisible()
    assert title.text() == "Baixar modelos"
    assert steps.state(StepName.DOWNLOAD_MODELS) is StepState.RUNNING
    assert steps.state(StepName.EXTRACT_AUDIO) is StepState.WAITING
    steps.advance_to(StepName.EXTRACT_AUDIO)
    assert steps.state(StepName.DOWNLOAD_MODELS) is StepState.DONE
    steps.finish()
    assert title.isVisible()
    steps.reset(BASE_STEPS)  # trabalho seguinte, com os modelos já no disco
    assert not title.isVisible()
    steps.advance_to(StepName.EXTRACT_AUDIO)
    steps.finish()
    assert not title.isVisible()


def test_window_shows_the_download_message(window: MainWindow) -> None:
    message = "Baixando o modelo Whisper medium: 45% (680 MB de 1,5 GB)"
    window._on_job_started(BASE_STEPS)
    window._on_progress(ProgressEvent(StepName.DOWNLOAD_MODELS, 0.45, 0.2, message))
    assert window.step_message.text() == message
    assert window.step_list.state(StepName.DOWNLOAD_MODELS) is StepState.RUNNING
    assert window.progress_bar.value() == 200
