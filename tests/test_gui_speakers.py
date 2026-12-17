"""Falas por pessoa na interface: a opção da janela, as preferências e os modelos."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from separador import config
from separador.gui.controller import Controller, ScreenState, build_job, steps_to_run
from separador.gui.main_window import MainWindow
from separador.gui.widgets import StepState
from separador.model_manager import ModelManager
from separador.models import StepName
from separador.preferences import load_preferences
from tests.fakes import FakeModelStore
from tests.gui_fakes import HARDWARE, FakeDialogs, FakeMedia, FakePipeline, fake_choose_device

VIDEO = Path("C:/videos/partida.mkv")
TIMEOUT_MS = 10_000


class Screen:
    def __init__(self, qtbot: QtBot) -> None:
        self.pipeline = FakePipeline()
        self.dialogs = FakeDialogs()
        self.controller = Controller(
            pipeline_factory=lambda: self.pipeline,
            hardware_detector=lambda: HARDWARE,
            device_chooser=fake_choose_device,
            media_inspector=FakeMedia(),
        )
        self.window = MainWindow(
            self.controller, self.dialogs, models=ModelManager(FakeModelStore())
        )
        qtbot.addWidget(self.window)

    def step(self) -> StepState:
        return self.window.step_list.state(StepName.DIARIZE)


@pytest.fixture
def screen(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Screen]:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    opened = Screen(qtbot)
    yield opened
    opened.controller.shutdown()


def test_option_is_off_by_default_and_warns_about_the_download(screen: Screen) -> None:
    assert not screen.window.speakers_check.isChecked()
    assert screen.step() is StepState.SKIPPED
    assert "427 MB" in screen.window.speakers_hint.text()


def test_option_goes_to_the_job(screen: Screen, qtbot: QtBot) -> None:
    window = screen.window
    window.speakers_check.click()
    assert screen.step() is StepState.WAITING
    window.set_video(VIDEO)
    qtbot.waitUntil(window.process_button.isEnabled, timeout=TIMEOUT_MS)
    window.process_button.click()
    assert not window.speakers_check.isEnabled()
    qtbot.waitUntil(lambda: not screen.controller.busy, timeout=TIMEOUT_MS)
    assert [job.split_speakers for job in screen.pipeline.jobs] == [True]
    assert window.speakers_check.isEnabled()


def test_option_needs_the_subtitles(screen: Screen) -> None:
    screen.window.speakers_check.setChecked(True)
    screen.window.subtitles_check.setChecked(False)
    assert not screen.window.speakers_check.isEnabled()
    assert screen.step() is StepState.SKIPPED
    state = ScreenState(video=VIDEO, split_speakers=True, subtitles=False)
    assert build_job(state).split_speakers is False
    assert StepName.DIARIZE not in steps_to_run(state)


def test_choice_is_remembered_and_can_be_restored(screen: Screen, qtbot: QtBot) -> None:
    screen.window.speakers_check.setChecked(True)
    screen.window.save_now()
    assert load_preferences().split_speakers is True
    other = Screen(qtbot)
    assert other.window.speakers_check.isChecked()
    other.window.restore_defaults_action.trigger()
    assert not other.window.speakers_check.isChecked()
    other.controller.shutdown()


def test_models_dialog_knows_the_choice(screen: Screen) -> None:
    screen.window.models_action.trigger()
    screen.window.speakers_check.setChecked(True)
    screen.window.models_action.trigger()
    assert screen.dialogs.models_with_speakers == [False, True]
