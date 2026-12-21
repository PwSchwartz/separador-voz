"""Comando `separador atualizacoes`, com um verificador falso (nenhum acesso à internet)."""

import pytest

from separador import cli, config
from separador.models import UpdateCheck, UpdateStatus
from tests.test_cli import invoke, isolated_cli  # noqa: F401 - fixture automática

PAGE = f"{config.REPOSITORY_URL}/releases/tag/v9.1.0"


@pytest.mark.parametrize(
    ("result", "code", "message"),
    [
        (
            UpdateCheck(UpdateStatus.NEWER, "9.1.0", PAGE, "notas"),
            config.EXIT_OK,
            f"Nova versão 9.1.0 disponível (esta é a {config.APP_VERSION}).",
        ),
        (
            UpdateCheck(UpdateStatus.CURRENT, config.APP_VERSION, PAGE),
            config.EXIT_OK,
            f"Você está na versão mais recente ({config.APP_VERSION}).",
        ),
        (UpdateCheck(UpdateStatus.FAILED), config.EXIT_ERROR, "Não foi possível verificar."),
    ],
    ids=["nova", "igual", "falha"],
)
def test_updates_command(
    monkeypatch: pytest.MonkeyPatch, result: UpdateCheck, code: int, message: str
) -> None:
    calls: list[int] = []

    def checker() -> UpdateCheck:
        calls.append(1)
        return result

    monkeypatch.setattr(cli, "update_checker", checker)
    output = invoke("atualizacoes")
    assert output.exit_code == code
    text = " ".join(output.output.split())
    assert message in text
    assert (PAGE in text) is (result.status is UpdateStatus.NEWER)
    assert calls == [1]


def test_other_commands_never_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run() -> UpdateCheck:
        raise AssertionError("a CLI não verifica sozinha")

    monkeypatch.setattr(cli, "update_checker", must_not_run)
    assert invoke("--version").exit_code == config.EXIT_OK
    assert invoke("hardware").exit_code == config.EXIT_OK
