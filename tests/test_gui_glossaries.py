"""Glossários na interface: a janela de edição e a escolha na tela principal."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit, QWidget
from pytestqt.qtbot import QtBot

from separador import config
from separador.errors import SeparadorError
from separador.glossaries.csv_file import read_csv
from separador.glossaries.store import GlossaryStore
from separador.gui.controller import Controller, ScreenState, build_job
from separador.gui.glossaries_dialog import (
    NO_GLOSSARY,
    ROWS_WITHOUT_TERM,
    TERM,
    TRANSLATION,
    VARIANTS,
    GlossariesDialog,
)
from separador.gui.main_window import MainWindow
from separador.gui.translate_dialog import TranslateDialog, TranslateOptions
from separador.models import Glossary, GlossaryEntry
from separador.preferences import UserPreferences, load_preferences, save_preferences
from tests.gui_fakes import (
    HARDWARE,
    FakeDialogs,
    FakeMedia,
    FakePipeline,
    FakeSubtitleTranslator,
    fake_choose_device,
)

TIMEOUT_MS = 10_000
VIDEO = Path("C:/videos/partida.mkv")
WITCHER = Glossary("The Witcher 3", (GlossaryEntry("Geralt", ("Gerald", "Garret")),))
ZELDA = Glossary("Zelda", (GlossaryEntry("Link"), GlossaryEntry("shrine", (), "santuário")))


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GlossaryStore:
    """Dados numa pasta temporária, com dois glossários: os testes nunca tocam os do usuário."""
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    glossaries = GlossaryStore()
    glossaries.save(ZELDA)
    glossaries.save(WITCHER)
    return glossaries


# --- Janela de edição ------------------------------------------------------------------------


class Editor:
    """Diálogo com perguntas respondidas por FakeDialogs."""

    def __init__(self, qtbot: QtBot, store: GlossaryStore, active: str | None = None) -> None:
        self.qtbot = qtbot
        self.prompts = FakeDialogs()
        self.errors: list[SeparadorError] = []

        def show_error(parent: QWidget, error: SeparadorError) -> None:
            self.errors.append(error)

        self.dialog = GlossariesDialog(store, active, self.prompts, show_error)
        qtbot.addWidget(self.dialog)
        self.dialog.show()

    def names(self) -> list[str]:
        items = self.dialog.list
        return [items.item(row).text() for row in range(items.count())]

    def rows(self) -> list[list[str]]:
        table = self.dialog.table
        found = []
        for row in range(table.rowCount()):
            cells = [table.item(row, column) for column in range(table.columnCount())]
            found.append([cell.text() if cell is not None else "" for cell in cells])
        return found

    def write(self, row: int, column: int, text: str) -> None:
        item = self.dialog.table.item(row, column)
        assert item is not None
        item.setText(text)


def test_shows_the_active_glossary(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, "Zelda")
    assert editor.names() == ["The Witcher 3", "Zelda"]
    assert editor.dialog.selected_name() == "Zelda"
    assert editor.rows() == [["Link", "", ""], ["shrine", "", "santuário"]]
    editor.dialog.list.setCurrentRow(0)
    assert editor.rows() == [["Geralt", "Gerald, Garret", ""]]
    assert editor.dialog.active == "Zelda"  # olhar outro não muda o que está em uso


def test_edits_are_saved_at_once(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, WITCHER.name)
    editor.write(0, VARIANTS, "Gerald; Jeralt")
    editor.write(0, TRANSLATION, "Geraldo")
    assert store.get(WITCHER.name).entries == (
        GlossaryEntry("Geralt", ("Gerald", "Jeralt"), "Geraldo"),
    )
    assert store.get("Zelda") == ZELDA


def test_add_and_remove_terms(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, WITCHER.name)
    editor.dialog.add_button.click()
    editor.write(1, VARIANTS, "Siri")
    assert editor.dialog.message.text() == ROWS_WITHOUT_TERM
    assert len(store.get(WITCHER.name).entries) == 1
    editor.write(1, TERM, " Ciri ")
    assert editor.dialog.message.text() == ""
    assert store.get(WITCHER.name).entries[1] == GlossaryEntry("Ciri", ("Siri",))
    editor.dialog.table.selectRow(0)
    editor.dialog.remove_button.click()
    assert store.get(WITCHER.name).entries == (GlossaryEntry("Ciri", ("Siri",)),)


def test_cell_being_edited_is_saved_on_close(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, WITCHER.name)
    editor.dialog.add_button.click()  # já abre a célula para digitar
    field = editor.dialog.table.findChild(QLineEdit)
    assert field is not None
    QTest.keyClicks(field, "Yennefer")
    editor.dialog.reject()  # o X da janela
    assert store.get(WITCHER.name).terms == ("Geralt", "Yennefer")


def test_enter_confirms_the_cell_without_closing(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, WITCHER.name)
    editor.dialog.add_button.click()
    field = editor.dialog.table.findChild(QLineEdit)
    assert field is not None
    QTest.keyClicks(field, "Triss")
    QTest.keyClick(field, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: store.get(WITCHER.name).terms == ("Geralt", "Triss"))
    assert editor.dialog.isVisible()


def test_create(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store)
    editor.dialog.new_button.click()  # desistiu
    assert len(store.load_all()) == 2
    editor.prompts.glossary_name = " Alan Wake "
    editor.dialog.new_button.click()
    assert editor.names() == ["Alan Wake", "The Witcher 3", "Zelda"]
    assert editor.dialog.selected_name() == editor.dialog.active == "Alan Wake"
    assert editor.rows() == [["", "", ""]]  # pronta para o primeiro termo


def test_invalid_names(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, "Zelda")
    for name in ("", "the witcher 3", "x" * 99):
        editor.prompts.glossary_name = name
        editor.dialog.new_button.click()
        editor.dialog.rename_button.click()
    assert len(editor.errors) == 6
    assert store.load_all() == [WITCHER, ZELDA]


def test_rename_follows_the_active_one(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, "Zelda")
    editor.prompts.glossary_name = "Breath of the Wild"
    editor.dialog.rename_button.click()
    assert editor.dialog.active == "Breath of the Wild"
    assert store.get("Breath of the Wild").entries == ZELDA.entries


def test_delete_asks_first(qtbot: QtBot, store: GlossaryStore) -> None:
    editor = Editor(qtbot, store, "Zelda")
    editor.prompts.confirm_delete = False
    editor.dialog.delete_button.click()
    assert store.load_all() == [WITCHER, ZELDA]
    editor.prompts.confirm_delete = True
    editor.dialog.delete_button.click()
    assert editor.prompts.delete_questions == ["Zelda", "Zelda"]
    assert editor.dialog.active is None
    assert editor.dialog.selected_name() == "The Witcher 3"
    editor.dialog.delete_button.click()
    assert store.load_all() == []
    assert editor.dialog.message.text() == NO_GLOSSARY
    assert not editor.dialog.add_button.isEnabled()
    assert not editor.dialog.export_button.isEnabled()
    assert editor.dialog.import_button.isEnabled()


def test_import_and_export_csv(qtbot: QtBot, store: GlossaryStore, tmp_path: Path) -> None:
    editor = Editor(qtbot, store, "Zelda")
    editor.prompts.csv = tmp_path / "Zelda.csv"
    editor.dialog.export_button.click()
    assert editor.prompts.csv_names == ["Zelda.csv"]
    assert read_csv(tmp_path / "Zelda.csv") == ZELDA
    editor.dialog.import_button.click()  # o nome já existe: ganha um número
    assert editor.dialog.active == editor.dialog.selected_name() == "Zelda (2)"
    assert "com 2 termo(s)" in editor.dialog.message.text()
    assert store.get("Zelda (2)").entries == ZELDA.entries
    editor.prompts.csv = tmp_path / "nada.csv"
    editor.dialog.import_button.click()
    assert "Não foi possível ler" in editor.errors[0].user_message


# --- Tela principal ------------------------------------------------------------------------


class Screen:
    """Janela com pipeline e diálogos falsos."""

    def __init__(self, qtbot: QtBot) -> None:
        self.qtbot = qtbot
        self.pipeline = FakePipeline()
        self.dialogs = FakeDialogs()
        self.controller = Controller(
            pipeline_factory=lambda: self.pipeline,
            hardware_detector=lambda: HARDWARE,
            device_chooser=fake_choose_device,
            media_inspector=FakeMedia(),
        )
        self.window = MainWindow(self.controller, self.dialogs)
        qtbot.addWidget(self.window)
        self.window.show()

    def process(self) -> None:
        self.window.set_video(VIDEO)
        self.qtbot.waitUntil(self.window.process_button.isEnabled, timeout=TIMEOUT_MS)
        self.window.process_button.click()
        self.qtbot.waitUntil(lambda: not self.controller.busy, timeout=TIMEOUT_MS)


@pytest.fixture
def screen(qtbot: QtBot) -> Iterator[Screen]:
    opened = Screen(qtbot)
    yield opened
    opened.controller.shutdown()


def test_choice_goes_to_the_job_and_the_result(screen: Screen) -> None:
    combo = screen.window.glossary_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["Nenhum", "The Witcher 3", "Zelda"]
    screen.process()
    assert screen.pipeline.jobs[-1].glossary is None
    assert not screen.window.result_names.isVisible()
    combo.setCurrentText("The Witcher 3")
    screen.pipeline.names_corrected = 3
    screen.process()
    assert screen.pipeline.jobs[-1].glossary == WITCHER
    assert screen.window.result_names.text() == "3 nomes corrigidos pelo glossário"
    assert screen.window.result_names.isVisible()


def test_glossary_needs_the_subtitles(screen: Screen) -> None:
    screen.window.subtitles_check.setChecked(False)
    assert not screen.window.glossary_combo.isEnabled()
    state = ScreenState(video=VIDEO, glossary=WITCHER, subtitles=False)
    assert build_job(state).glossary is None


def test_choice_is_remembered(screen: Screen, qtbot: QtBot) -> None:
    screen.window.glossary_combo.setCurrentText("Zelda")
    screen.window.save_now()
    assert load_preferences().glossary == "Zelda"
    assert Screen(qtbot).window.glossary_combo.currentText() == "Zelda"


def test_remembered_glossary_that_no_longer_exists(qtbot: QtBot) -> None:
    save_preferences(UserPreferences(glossary="Apagado"))
    window = Screen(qtbot).window
    assert window.glossary_combo.currentText() == "Nenhum"
    assert window.current_preferences().glossary is None


def test_editing_updates_the_choice(screen: Screen) -> None:
    seen: list[str | None] = []

    def edit(store: GlossaryStore, active: str | None) -> str | None:
        seen.append(active)
        store.create(Glossary("Novo", (GlossaryEntry("Aloy"),)))
        return "Novo"

    screen.window.glossary_combo.setCurrentText("Zelda")
    screen.dialogs.on_edit = edit
    screen.window.edit_glossaries_button.click()
    assert seen == ["Zelda"]
    assert screen.window.glossary_combo.glossary() == Glossary("Novo", (GlossaryEntry("Aloy"),))


def test_translate_dialog_starts_with_the_choice(screen: Screen) -> None:
    screen.window.glossary_combo.setCurrentText("Zelda")
    screen.window.translate_action.trigger()
    [options] = screen.dialogs.translate_options
    assert options.glossaries == (WITCHER, ZELDA)
    assert options.glossary == "Zelda"


def test_translate_dialog_uses_the_glossary(qtbot: QtBot) -> None:
    translator = FakeSubtitleTranslator()
    prompts = FakeDialogs()
    prompts.subtitle = Path("C:/videos/legenda.srt")
    options = TranslateOptions(glossaries=(WITCHER, ZELDA), glossary="Zelda")
    dialog = TranslateDialog(translator, options, prompts, lambda parent, error: None)
    qtbot.addWidget(dialog)
    dialog.choose_button.click()
    dialog.translate_button.click()
    qtbot.waitUntil(lambda: not dialog.controller.busy, timeout=TIMEOUT_MS)
    assert translator.jobs[0].glossary == ZELDA
    dialog.glossary_combo.setCurrentText("Nenhum")
    dialog.translate_button.click()
    qtbot.waitUntil(lambda: not dialog.controller.busy, timeout=TIMEOUT_MS)
    assert translator.jobs[1].glossary is None
    dialog.reject()
