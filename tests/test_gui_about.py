"""Testes do diálogo "Sobre" e da ação no menu Configurações."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from separador import config
from separador.gui.controller import Controller
from separador.gui.dialogs import NOTICES_LINK, AboutDialog, about_texts
from separador.gui.main_window import MainWindow
from tests.gui_fakes import HARDWARE, FakeDialogs, FakeMedia, FakePipeline, fake_choose_device


@pytest.fixture(autouse=True)
def app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Preferências numa pasta temporária: os testes nunca tocam as do usuário."""
    folder = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: folder)
    return folder


def test_about_shows_name_version_and_license() -> None:
    texts = about_texts()
    assert texts[0] == config.APP_NAME
    assert f"Versão {config.APP_VERSION}" in texts
    assert any("GNU GPL versão 3 ou posterior (GPL-3.0-or-later)" in text for text in texts)


def test_about_links_to_the_source_code(qtbot: QtBot) -> None:
    dialog = AboutDialog(None, lambda path: None)
    qtbot.addWidget(dialog)
    assert f'href="{config.REPOSITORY_URL}"' in dialog.source_link.text()
    assert dialog.source_link.openExternalLinks()


def test_link_opens_the_third_party_notices(qtbot: QtBot, tmp_path: Path) -> None:
    notices = tmp_path / "LICENCAS-TERCEIROS.txt"
    opened: list[Path] = []
    dialog = AboutDialog(notices, opened.append)
    qtbot.addWidget(dialog)
    assert [label.text() for label in dialog.labels] == about_texts()
    assert f'href="{NOTICES_LINK}"' in dialog.notices_link.text()
    dialog.notices_link.linkActivated.emit("outro-link")
    assert opened == []
    dialog.notices_link.linkActivated.emit(NOTICES_LINK)
    assert opened == [notices]


def test_missing_notices_file_has_no_link(qtbot: QtBot) -> None:
    opened: list[Path] = []
    dialog = AboutDialog(None, opened.append)
    qtbot.addWidget(dialog)
    assert "href" not in dialog.notices_link.text()
    assert "não encontrado" in dialog.notices_link.text()
    dialog.notices_link.linkActivated.emit(NOTICES_LINK)
    assert opened == []


@pytest.fixture
def window(qtbot: QtBot) -> tuple[MainWindow, FakeDialogs]:
    controller = Controller(
        pipeline_factory=FakePipeline,
        hardware_detector=lambda: HARDWARE,
        device_chooser=fake_choose_device,
        media_inspector=FakeMedia(),
    )
    dialogs = FakeDialogs()
    window = MainWindow(controller, dialogs)
    qtbot.addWidget(window)
    return window, dialogs


def test_settings_menu_has_about_last(window: tuple[MainWindow, FakeDialogs]) -> None:
    main, _ = window
    menu = main.settings_button.menu()
    assert menu is not None
    assert menu.actions()[-1] is main.about_action
    assert main.about_action.text() == "Sobre"
    assert main.about_action.isEnabled()


def test_about_action_passes_the_notices_file(
    window: tuple[MainWindow, FakeDialogs], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main, dialogs = window
    notices = tmp_path / "LICENCAS-TERCEIROS.txt"
    monkeypatch.setattr(config, "third_party_notices_path", lambda: notices)
    main.about_action.trigger()
    notices.write_text("licenças", encoding="utf-8")
    main.about_action.trigger()
    assert dialogs.about_notices == [None, notices]
