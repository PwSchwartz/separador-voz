"""Painel de falantes: tabela, juntar, excluir, renomear, ouvir e refazer as legendas."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from pytestqt.qtbot import QtBot

from separador import config
from separador.cancellation import CancelToken
from separador.errors import SeparadorError
from separador.gui.controller import Controller
from separador.gui.main_window import MainWindow
from separador.gui.speakers_panel import NO_CLIPS, NO_PLAYER, SpeakersDialog, SpeakersPanel
from separador.model_manager import ModelManager
from separador.models import (
    Cue,
    JobConfig,
    JobResult,
    ProgressCallback,
    SavedJob,
    SpeakerChoices,
)
from separador.saved_jobs import save_job, saved_job_path, speaker_clip_path
from separador.speaker_edits import merged, split, with_included, with_name
from tests.fakes import FakeModelStore
from tests.gui_fakes import (
    HARDWARE,
    FakeDialogs,
    FakeMedia,
    FakePipeline,
    FakePlayer,
    FakeRebuilder,
    fake_choose_device,
)
from tests.speaker_samples import anonymous, spoken

TIMEOUT_MS = 10_000
FILM = spoken(
    (1, "Look, Celia, we have to follow our passions."),
    (2, "You're a jerk, Tom."),
    (3, "Captain, the robots are coming."),
    (1, "Then we fight."),
)
JOB = SavedJob("tears_of_steel.mov", FILM)


class Panel:
    def __init__(self, qtbot: QtBot, folder: Path, job: SavedJob = JOB, available: bool = True):
        self.player = FakePlayer(available)
        self.rebuilder = FakeRebuilder()
        self.errors: list[SeparadorError] = []
        self.panel = SpeakersPanel(
            folder, job, self.rebuilder, self.player, lambda _, error: self.errors.append(error)
        )
        qtbot.addWidget(self.panel)

    def cell(self, row: int, column: int) -> str:
        item = self.panel.table.item(row, column)
        return item.text() if item is not None else ""

    def rows(self) -> list[list[str]]:
        return [[self.cell(row, column) for column in range(1, 5)] for row in range(self.count)]

    @property
    def count(self) -> int:
        return self.panel.table.rowCount()

    def select(self, *rows: int) -> None:
        table = self.panel.table
        table.clearSelection()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row in rows:
            table.selectionModel().select(table.model().index(row, 1), flags)

    def check(self, row: int, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        item = self.panel.table.item(row, 0)
        assert item is not None
        item.setCheckState(state)

    def rename(self, row: int, name: str) -> None:
        item = self.panel.table.item(row, 2)
        assert item is not None
        item.setText(name)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    save_job(tmp_path, JOB)
    for speaker in (1, 3):
        speaker_clip_path(tmp_path, speaker).write_bytes(b"RIFF")
    return tmp_path


# --- Edições, sem Qt -------------------------------------------------------------------------


def test_merging_keeps_the_smallest_number_and_a_name() -> None:
    choices = SpeakerChoices(names={3: "Thom"}, excluded=frozenset({3, 2}))
    joined = merged(choices, [3, 1])
    assert joined.merged == {3: 1}
    assert joined.names == {1: "Thom"}
    assert joined.excluded == frozenset({2})  # vale a marca da pessoa que fica
    again = merged(joined, [2, 3])
    assert again.merged == {3: 1, 2: 1}
    assert merged(again, [3]) == again


def test_splitting_brings_everyone_back() -> None:
    joined = merged(SpeakerChoices(names={1: "Thom"}), [1, 3, 4])
    assert split(joined, 4) == SpeakerChoices(names={1: "Thom"})


def test_including_and_naming_a_merged_person() -> None:
    joined = merged(SpeakerChoices(), [1, 3])
    assert with_included(joined, 3, False).excluded == frozenset({1})
    assert with_included(with_included(joined, 3, False), 1, True).excluded == frozenset()
    named = with_name(joined, 3, "  Thom   Smith ")
    assert named.names == {1: "Thom Smith"}
    assert with_name(named, 1, " ").names == {}
    assert len(with_name(joined, 1, "x" * 99).names[1]) == config.SPEAKER_NAME_MAX_CHARS


# --- Painel --------------------------------------------------------------------------------


def test_table_shows_each_person(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    assert panel.rows() == [
        ["Pessoa 1", "", "4,4 s", "2"],
        ["Pessoa 2", "", "1,6 s", "1"],
        ["Pessoa 3", "", "2,0 s", "1"],
    ]
    assert [panel.panel.listen_button(row).isEnabled() for row in range(3)] == [True, False, True]
    assert panel.panel.listen_button(1).toolTip() == NO_CLIPS
    assert not panel.panel.merge_button.isEnabled()
    assert not panel.panel.split_button.isEnabled()


def test_listening_plays_the_clips(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    panel.panel.listen_button(0).click()
    assert panel.player.played == [[speaker_clip_path(folder, 1)]]


def test_listening_without_a_player(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder, available=False)
    assert not panel.panel.listen_button(0).isEnabled()
    assert panel.panel.listen_button(0).toolTip() == NO_PLAYER


def test_merge_and_split(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    panel.rename(2, "Thom")
    panel.select(0, 2)
    assert panel.panel.merge_button.isEnabled()
    panel.panel.merge_button.click()
    assert panel.rows() == [["Pessoas 1 + 3", "Thom", "6,4 s", "3"], ["Pessoa 2", "", "1,6 s", "1"]]
    assert panel.panel.choices.merged == {3: 1}
    panel.panel.listen_button(0).click()
    assert panel.player.played == [[speaker_clip_path(folder, 1), speaker_clip_path(folder, 3)]]
    panel.select(0)
    assert panel.panel.split_button.isEnabled()
    panel.panel.split_button.click()
    assert panel.count == 3
    assert panel.panel.choices.merged == {}


def test_choices_go_to_the_rebuild(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    panel.check(1, False)
    panel.rename(0, "  Celia ")
    panel.panel.names_check.click()
    panel.panel.rebuild_button.click()
    qtbot.waitUntil(lambda: not panel.panel.controller.busy, timeout=TIMEOUT_MS)
    expected = SpeakerChoices(excluded=frozenset({2}), names={1: "Celia"}, show_names=True)
    assert panel.rebuilder.calls == [(folder, expected)]
    assert "Legendas refeitas: legenda.srt (4 blocos)." in panel.panel.message.text()
    assert panel.player.stops >= 1


def test_nobody_in_the_subtitles(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    for row in range(3):
        panel.check(row, False)
    assert not panel.panel.rebuild_button.isEnabled()
    panel.check(1, True)
    assert panel.panel.rebuild_button.isEnabled()


def test_saved_choices_come_back(qtbot: QtBot, folder: Path) -> None:
    choices = SpeakerChoices(merged={3: 1}, excluded=frozenset({2}), names={1: "Thom"})
    panel = Panel(qtbot, folder, replace(JOB, choices=choices), True)
    assert panel.rows()[0][:2] == ["Pessoas 1 + 3", "Thom"]
    item = panel.panel.table.item(1, 0)
    assert item is not None and item.checkState() == Qt.CheckState.Unchecked
    assert not panel.panel.names_check.isChecked()


def test_rebuild_failure_and_warnings(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    panel.rebuilder.mode = "fail"
    panel.panel.rebuild_button.click()
    qtbot.waitUntil(lambda: not panel.panel.controller.busy, timeout=TIMEOUT_MS)
    assert [error.user_message for error in panel.errors] == ["Não foi possível gravar a legenda."]
    panel.rebuilder.mode = "ok"
    panel.rebuilder.warnings = ("A legenda traduzida não foi refeita.",)
    panel.panel.rebuild_button.click()
    qtbot.waitUntil(lambda: not panel.panel.controller.busy, timeout=TIMEOUT_MS)
    assert "Aviso: A legenda traduzida" in panel.panel.warnings_label.text()


def test_cancel_while_rebuilding(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder)
    panel.rebuilder.mode = "wait"
    panel.panel.rebuild_button.click()
    assert panel.panel.cancel_button.isVisible() or panel.panel.controller.busy
    assert not panel.panel.table.isEnabled()
    panel.panel.cancel_button.click()
    qtbot.waitUntil(lambda: not panel.panel.controller.busy, timeout=TIMEOUT_MS)
    assert "Cancelado" in panel.panel.message.text()
    assert panel.panel.table.isEnabled()


def test_job_without_speakers_only_rebuilds(qtbot: QtBot, folder: Path) -> None:
    panel = Panel(qtbot, folder, SavedJob("v.mp4", anonymous(FILM)))
    assert panel.count == 0
    assert panel.panel.table.isHidden()
    assert panel.panel.rebuild_button.isEnabled()


def test_closing_the_dialog_while_rebuilding_waits(qtbot: QtBot, folder: Path) -> None:
    rebuilder = FakeRebuilder("wait")
    dialog = SpeakersDialog(folder, JOB, rebuilder, FakePlayer(), lambda _, error: None)
    qtbot.addWidget(dialog)
    dialog.panel.rebuild_button.click()
    dialog.reject()
    assert dialog.panel.controller.busy or rebuilder.calls
    qtbot.waitUntil(lambda: not dialog.panel.controller.busy, timeout=TIMEOUT_MS)
    assert dialog.result() == SpeakersDialog.DialogCode.Rejected


# --- Janela principal ------------------------------------------------------------------------


class SpeakerPipeline(FakePipeline):
    """Termina com a separação por pessoa e o trabalho salvo na pasta de saída."""

    def __init__(self, saves: bool = True) -> None:
        super().__init__()
        self.saves = saves

    def run(self, job: JobConfig, on_progress: ProgressCallback, cancel: CancelToken) -> JobResult:
        result = super().run(job, on_progress, cancel)
        saved = save_job(result.output_folder, JOB) if self.saves else None
        cues = (Cue(1, 1.0, 2.0, ("Look.",), (1,)), Cue(2, 3.0, 4.0, ("Tom.",), (2,)))
        return replace(result, cues=cues, saved_job_path=saved)


class Screen:
    def __init__(self, qtbot: QtBot, pipeline: FakePipeline) -> None:
        self.dialogs = FakeDialogs()
        self.rebuilder = FakeRebuilder()
        self.controller = Controller(
            pipeline_factory=lambda: pipeline,
            hardware_detector=lambda: HARDWARE,
            device_chooser=fake_choose_device,
            media_inspector=FakeMedia(),
        )
        self.window = MainWindow(
            self.controller,
            self.dialogs,
            models=ModelManager(FakeModelStore()),
            rebuilder=self.rebuilder,
            player=FakePlayer(),
        )
        qtbot.addWidget(self.window)

    def process(self, qtbot: QtBot, video: Path) -> None:
        self.window.set_video(video)
        qtbot.waitUntil(self.window.process_button.isEnabled, timeout=TIMEOUT_MS)
        self.window.process_button.click()
        qtbot.waitUntil(lambda: not self.controller.busy, timeout=TIMEOUT_MS)


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    yield tmp_path / "videos" / "partida.mkv"


def test_panel_appears_after_processing_with_speakers(qtbot: QtBot, isolated: Path) -> None:
    screen = Screen(qtbot, SpeakerPipeline())
    screen.process(qtbot, isolated)
    panel = screen.window.speakers_panel
    assert panel is not None and screen.window.speakers_card.isVisibleTo(screen.window)
    assert panel.table.rowCount() == 3
    panel.rebuild_button.click()
    qtbot.waitUntil(lambda: not panel.controller.busy, timeout=TIMEOUT_MS)
    assert screen.rebuilder.calls == [(isolated.parent / "partida", SpeakerChoices())]
    screen.window.set_video(isolated)  # outro vídeo: o painel sai
    assert screen.window.speakers_panel is None
    assert not screen.window.speakers_card.isVisibleTo(screen.window)
    screen.controller.shutdown()


def test_no_panel_without_speakers(qtbot: QtBot, isolated: Path) -> None:
    screen = Screen(qtbot, FakePipeline())
    screen.process(qtbot, isolated)
    assert screen.window.speakers_panel is None
    assert not screen.window.speakers_card.isVisibleTo(screen.window)
    screen.controller.shutdown()


def test_panel_explains_when_the_job_was_not_saved(qtbot: QtBot, isolated: Path) -> None:
    screen = Screen(qtbot, SpeakerPipeline(saves=False))
    screen.process(qtbot, isolated)
    assert screen.window.speakers_panel is None
    assert "não foi guardado" in screen.window.speakers_message.text()
    screen.controller.shutdown()


def test_open_previous_job(qtbot: QtBot, isolated: Path, folder: Path) -> None:
    screen = Screen(qtbot, FakePipeline())
    screen.dialogs.job_folder = saved_job_path(folder).parent  # a pasta oculta também serve
    screen.window.open_job_action.trigger()
    assert screen.dialogs.speakers_shown == [(folder, JOB)]
    screen.dialogs.job_folder = None
    screen.window.open_job_action.trigger()
    assert len(screen.dialogs.speakers_shown) == 1
    screen.controller.shutdown()


def test_open_folder_without_a_job(qtbot: QtBot, isolated: Path, tmp_path: Path) -> None:
    screen = Screen(qtbot, FakePipeline())
    screen.dialogs.job_folder = tmp_path / "vazia"
    screen.window.open_job_action.trigger()
    assert screen.dialogs.speakers_shown == []
    assert "Não há um trabalho salvo" in screen.dialogs.errors[0][0].user_message
    screen.controller.shutdown()
