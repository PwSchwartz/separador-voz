"""Aviso de versão nova na janela, com um verificador falso (nenhum acesso à internet)."""

import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from separador import config
from separador.gui.controller import Controller
from separador.gui.dialogs import PRIVACY_NOTE, about_texts, update_result_text
from separador.gui.main_window import MainWindow
from separador.gui.update_banner import NO_NOTES, ReleaseNotesDialog
from separador.model_manager import ModelManager
from separador.models import UpdateCheck, UpdateStatus
from separador.preferences import UserPreferences, load_preferences, save_preferences
from tests.fakes import FakeModelStore
from tests.gui_fakes import HARDWARE, FakeDialogs, FakeMedia, FakePipeline, fake_choose_device

TIMEOUT_MS = 10_000
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
PAGE = f"{config.REPOSITORY_URL}/releases/tag/v9.1.0"
NEWER = UpdateCheck(UpdateStatus.NEWER, "9.1.0", PAGE, "## Novidades\n\n- Muita coisa.")


class FakeChecker:
    """Verificador falso: devolve `result` e conta as consultas; `hold` segura a resposta."""

    def __init__(self, result: UpdateCheck = NEWER) -> None:
        self.result = result
        self.calls = 0
        self.hold = threading.Event()
        self.hold.set()

    def __call__(self) -> UpdateCheck:
        self.calls += 1
        self.hold.wait(10)
        return self.result


class Screen:
    def __init__(
        self,
        qtbot: QtBot,
        checker: FakeChecker,
        dialogs: FakeDialogs | None = None,
        pipeline: FakePipeline | None = None,
    ) -> None:
        self.checker = checker
        self.dialogs = dialogs or FakeDialogs()
        self.pipeline = pipeline or FakePipeline()
        self.controller = Controller(
            pipeline_factory=lambda: self.pipeline,
            hardware_detector=lambda: HARDWARE,
            device_chooser=fake_choose_device,
            media_inspector=FakeMedia(),
            update_checker=checker,
        )
        self.window = MainWindow(
            self.controller, self.dialogs, models=ModelManager(FakeModelStore()), clock=lambda: NOW
        )
        qtbot.addWidget(self.window)

    def wait_checks(self, qtbot: QtBot, count: int) -> None:
        qtbot.waitUntil(lambda: self.checker.calls == count, timeout=TIMEOUT_MS)
        qtbot.waitUntil(lambda: not self.controller.checking_updates, timeout=TIMEOUT_MS)

    @property
    def banner_visible(self) -> bool:
        return self.window.update_banner.isVisibleTo(self.window)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    folder = tmp_path / "dados"
    monkeypatch.setattr(config, "app_data_dir", lambda: folder)
    yield folder


def screen_with(
    qtbot: QtBot, result: UpdateCheck = NEWER, prefs: UserPreferences | None = None
) -> Screen:
    if prefs is not None:
        save_preferences(prefs)
    return Screen(qtbot, FakeChecker(result))


# --- Verificação automática -------------------------------------------------------------------


def test_newer_version_shows_the_banner_and_records_the_check(qtbot: QtBot, data_dir: Path) -> None:
    screen = screen_with(qtbot)
    assert not screen.banner_visible
    screen.window.start_update_check()
    qtbot.waitUntil(lambda: screen.banner_visible, timeout=TIMEOUT_MS)
    assert screen.window.update_banner.message.text() == "Nova versão 9.1.0 disponível"
    assert screen.dialogs.errors == []  # nada de diálogo sozinho
    screen.window.save_now()
    assert load_preferences().last_update_check == NOW
    screen.controller.shutdown()


def test_automatic_check_waits_a_day(qtbot: QtBot, data_dir: Path) -> None:
    recent = UserPreferences(last_update_check=NOW - timedelta(hours=3))
    screen = screen_with(qtbot, prefs=recent)
    screen.window.start_update_check()
    assert screen.checker.calls == 0
    old = UserPreferences(last_update_check=NOW - timedelta(hours=25))
    screen.window.apply_options(old)
    screen.window.start_update_check()
    screen.wait_checks(qtbot, 1)
    screen.controller.shutdown()


def test_automatic_check_can_be_turned_off(qtbot: QtBot, data_dir: Path) -> None:
    screen = screen_with(qtbot, prefs=UserPreferences(check_updates=False))
    assert not screen.window.auto_updates_action.isChecked()
    screen.window.start_update_check()
    assert screen.checker.calls == 0
    screen.window.auto_updates_action.trigger()  # liga de novo
    screen.window.save_now()
    assert load_preferences().check_updates is True
    screen.controller.shutdown()


@pytest.mark.parametrize(
    "result",
    [UpdateCheck(UpdateStatus.CURRENT, "3.0.0", PAGE), UpdateCheck(UpdateStatus.FAILED)],
    ids=["igual", "falha"],
)
def test_nothing_to_show(qtbot: QtBot, data_dir: Path, result: UpdateCheck) -> None:
    screen = screen_with(qtbot, result)
    screen.window.start_update_check()
    screen.wait_checks(qtbot, 1)
    assert not screen.banner_visible
    assert screen.dialogs.errors == []
    screen.window.save_now()
    checked = result.status is not UpdateStatus.FAILED
    assert (load_preferences().last_update_check == NOW) is checked  # a falha tenta de novo
    screen.controller.shutdown()


def test_ignored_version_is_not_shown_again(qtbot: QtBot, data_dir: Path) -> None:
    screen = screen_with(qtbot)
    screen.window.start_update_check()
    qtbot.waitUntil(lambda: screen.banner_visible, timeout=TIMEOUT_MS)
    screen.window.update_banner.ignore_button.click()
    assert not screen.banner_visible
    screen.window.save_now()
    assert load_preferences().ignored_version == "9.1.0"
    screen.window.apply_options(UserPreferences(ignored_version="9.1.0"))
    screen.window.start_update_check()
    screen.wait_checks(qtbot, 2)
    assert not screen.banner_visible
    screen.controller.shutdown()


def test_newer_than_the_ignored_version_is_shown(qtbot: QtBot, data_dir: Path) -> None:
    screen = screen_with(qtbot, prefs=UserPreferences(ignored_version="9.0.0"))
    screen.window.start_update_check()
    qtbot.waitUntil(lambda: screen.banner_visible, timeout=TIMEOUT_MS)
    screen.controller.shutdown()


def test_restoring_defaults_keeps_the_check_state(qtbot: QtBot, data_dir: Path) -> None:
    prefs = UserPreferences(check_updates=False, last_update_check=NOW, ignored_version="9.1.0")
    screen = screen_with(qtbot, prefs=prefs)
    screen.window.restore_defaults_action.trigger()
    current = screen.window.current_preferences()
    assert current.check_updates is True
    assert (current.last_update_check, current.ignored_version) == (NOW, "9.1.0")
    screen.controller.shutdown()


# --- Faixa ---------------------------------------------------------------------------------


def screen_with_dialogs(qtbot: QtBot, dialogs: FakeDialogs, result: UpdateCheck) -> Screen:
    return Screen(qtbot, FakeChecker(result), dialogs)


@pytest.mark.parametrize("download", [True, False])
def test_banner_buttons(qtbot: QtBot, data_dir: Path, download: bool) -> None:
    dialogs = FakeDialogs()
    dialogs.download_from_notes = download
    screen = screen_with_dialogs(qtbot, dialogs, NEWER)
    screen.window.start_update_check()
    qtbot.waitUntil(lambda: screen.banner_visible, timeout=TIMEOUT_MS)
    banner = screen.window.update_banner
    banner.notes_button.click()
    assert dialogs.release_notes == [("9.1.0", NEWER.notes)]
    assert dialogs.urls == ([PAGE] if download else [])
    banner.download_button.click()
    assert dialogs.urls[-1] == PAGE
    banner.close_button.click()
    assert not screen.banner_visible
    screen.window.save_now()
    assert load_preferences().ignored_version is None  # fechar não é ignorar
    screen.controller.shutdown()


@pytest.mark.parametrize(
    "result",
    [NEWER, UpdateCheck(UpdateStatus.CURRENT, "3.0.0", PAGE), UpdateCheck(UpdateStatus.FAILED)],
    ids=["nova", "igual", "falha"],
)
def test_manual_check_shows_the_result(qtbot: QtBot, data_dir: Path, result: UpdateCheck) -> None:
    dialogs = FakeDialogs()
    save_preferences(UserPreferences(ignored_version="9.1.0", last_update_check=NOW))
    screen = screen_with_dialogs(qtbot, dialogs, result)
    screen.window.check_updates_action.trigger()
    qtbot.waitUntil(lambda: dialogs.update_results == [result], timeout=TIMEOUT_MS)
    # Pedida pelo usuário, a versão nova aparece mesmo se tinha sido ignorada.
    assert screen.banner_visible is (result.status is UpdateStatus.NEWER)
    screen.controller.shutdown()


def test_one_check_at_a_time(qtbot: QtBot, data_dir: Path) -> None:
    screen = screen_with(qtbot)
    screen.checker.hold.clear()
    screen.window.check_updates_action.trigger()
    screen.window.check_updates_action.trigger()
    screen.checker.hold.set()
    screen.wait_checks(qtbot, 1)
    screen.controller.shutdown()


def test_check_does_not_stop_the_processing(qtbot: QtBot, data_dir: Path) -> None:
    pipeline = FakePipeline("wait")
    screen = Screen(qtbot, FakeChecker(), pipeline=pipeline)
    video = data_dir.parent / "videos" / "partida.mkv"
    screen.window.set_video(video)
    qtbot.waitUntil(screen.window.process_button.isEnabled, timeout=TIMEOUT_MS)
    screen.window.process_button.click()
    screen.window.start_update_check()
    qtbot.waitUntil(lambda: screen.banner_visible, timeout=TIMEOUT_MS)
    assert screen.controller.busy
    pipeline.release.set()
    qtbot.waitUntil(lambda: not screen.controller.busy, timeout=TIMEOUT_MS)
    assert pipeline.jobs and screen.dialogs.errors == []
    screen.controller.shutdown()


# --- Textos e diálogo ----------------------------------------------------------------------


def test_result_texts() -> None:
    assert update_result_text(NEWER).startswith("Nova versão 9.1.0 disponível")
    current = UpdateCheck(UpdateStatus.CURRENT, config.APP_VERSION, PAGE)
    assert update_result_text(current) == (
        f"Você está na versão mais recente ({config.APP_VERSION})."
    )
    assert update_result_text(UpdateCheck(UpdateStatus.FAILED)).startswith(
        "Não foi possível verificar"
    )


def test_about_explains_what_is_sent() -> None:
    assert PRIVACY_NOTE in about_texts()
    assert "só consulta a página de versões do GitHub" in PRIVACY_NOTE


def test_release_notes_dialog(qtbot: QtBot) -> None:
    dialog = ReleaseNotesDialog("9.1.0", "## Novidades\n\n- **Painel** de falantes.")
    qtbot.addWidget(dialog)
    assert dialog.windowTitle() == "Novidades da versão 9.1.0"
    assert "Painel de falantes." in dialog.notes.toPlainText()
    assert "**" not in dialog.notes.toPlainText()  # Markdown formatado
    empty = ReleaseNotesDialog("9.1.0", "")
    qtbot.addWidget(empty)
    assert empty.notes.toPlainText() == NO_NOTES
