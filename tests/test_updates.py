"""Aviso de versão nova, com respostas simuladas do GitHub (nenhum acesso à internet)."""

import io
import json
import logging
import urllib.error
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from email.message import Message

import pytest

from separador import config
from separador.models import UpdateCheck, UpdateStatus
from separador.updates import check_for_update, is_check_due, is_newer, parse_version

PAGE = f"{config.REPOSITORY_URL}/releases/tag/v3.10.0"


def release(tag: str = "v3.10.0", **changes: object) -> bytes:
    data = {
        "tag_name": tag,
        "html_url": f"{config.REPOSITORY_URL}/releases/tag/{tag}",
        "body": "## Novidades\n\n- Painel de falantes.\n",
        "draft": False,
        "prerelease": False,
        **changes,
    }
    return json.dumps(data).encode("utf-8")


class FakeFetch:
    """Responde `body` ou lança `error`, e guarda o que foi pedido."""

    def __init__(self, body: bytes = b"", error: BaseException | None = None) -> None:
        self.body = body
        self.error = error
        self.requests: list[tuple[str, float, dict[str, str]]] = []

    def __call__(self, url: str, timeout: float, headers: Mapping[str, str]) -> bytes:
        self.requests.append((url, timeout, dict(headers)))
        if self.error is not None:
            raise self.error
        return self.body


# --- Versões -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3.4.0", (3, 4)),
        ("v3.10.0", (3, 10)),
        (" v3.4 ", (3, 4)),
        ("4", (4,)),
        ("0.0.0", (0,)),
        ("3.4.0-rc1", None),
        ("três", None),
        ("", None),
        ("vv3", None),
    ],
)
def test_parse_version(text: str, expected: tuple[int, ...] | None) -> None:
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    ("candidate", "current", "newer"),
    [
        ("3.10.0", "3.9.0", True),
        ("v3.4.0", "3.3.0", True),
        ("4.0.0", "3.99.99", True),
        ("3.4.1", "3.4", True),
        ("3.4.0", "3.4", False),
        ("v3.4.0", "3.4.0", False),
        ("3.9.0", "3.10.0", False),
        ("lixo", "3.0.0", False),
        ("3.5.0", "lixo", False),
    ],
)
def test_is_newer(candidate: str, current: str, newer: bool) -> None:
    assert is_newer(candidate, current) is newer


# --- Consulta ------------------------------------------------------------------------------


def test_newer_release() -> None:
    fetch = FakeFetch(release("v3.10.0"))
    result = check_for_update("3.9.0", fetch)
    assert result == UpdateCheck(
        UpdateStatus.NEWER, "3.10.0", PAGE, "## Novidades\n\n- Painel de falantes."
    )
    [(url, timeout, headers)] = fetch.requests
    assert url == "https://api.github.com/repos/PwSchwartz/separador-voz/releases/latest"
    assert timeout == config.UPDATE_TIMEOUT_SECONDS
    assert (
        headers["User-Agent"]
        == f"SeparadordeVozeLegendas/{config.APP_VERSION} (+{config.REPOSITORY_URL})"
    )
    assert headers["User-Agent"].isascii()


@pytest.mark.parametrize("current", ["3.10.0", "3.10.1", "4.0.0"])
def test_same_or_older_release(current: str) -> None:
    result = check_for_update(current, FakeFetch(release("v3.10.0")))
    assert result.status is UpdateStatus.CURRENT
    assert result.version == "3.10.0"


def test_release_without_notes() -> None:
    result = check_for_update("3.0.0", FakeFetch(release(body=None)))
    assert (result.status, result.notes) == (UpdateStatus.NEWER, "")


def http_error(code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(config.UPDATE_API_URL, code, reason, Message(), io.BytesIO(b"{}"))


FAILURES = [
    pytest.param(FakeFetch(b"{ isto nao e json"), "resposta inesperada", id="json"),
    pytest.param(FakeFetch(b"\xff\xfe"), "resposta inesperada", id="binario"),
    pytest.param(FakeFetch(b"[1, 2]"), "resposta inesperada", id="lista"),
    pytest.param(FakeFetch(release(tag="ultima")), "versão inválida", id="tag"),
    pytest.param(FakeFetch(release(tag_name=None)), "versão inválida", id="sem-tag"),
    pytest.param(FakeFetch(json.dumps({"x": 1}).encode()), "resposta inesperada", id="campos"),
    pytest.param(FakeFetch(release(draft=True)), "rascunho", id="rascunho"),
    pytest.param(FakeFetch(release(prerelease=True)), "pré-versão", id="pre"),
    pytest.param(
        FakeFetch(release(html_url="https://exemplo.com/baixe")), "endereço", id="link-estranho"
    ),
    pytest.param(FakeFetch(error=TimeoutError("timed out")), "sem acesso", id="timeout"),
    pytest.param(
        FakeFetch(error=urllib.error.URLError("getaddrinfo failed")), "sem acesso", id="offline"
    ),
    pytest.param(FakeFetch(error=http_error(403, "rate limit exceeded")), "403", id="limite"),
    pytest.param(FakeFetch(error=http_error(404, "Not Found")), "404", id="sem-release"),
]


@pytest.mark.parametrize(("fetch", "logged"), FAILURES)
def test_any_failure_is_only_logged(
    fetch: FakeFetch, logged: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        result = check_for_update("3.0.0", fetch)
    assert result == UpdateCheck(UpdateStatus.FAILED)
    assert logged in caplog.text


# --- Frequência ----------------------------------------------------------------------------

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("last", "due"),
    [
        (None, True),
        (NOW - timedelta(hours=23, minutes=59), False),
        (NOW - timedelta(hours=24), True),
        (NOW - timedelta(days=30), True),
        (NOW + timedelta(hours=2), True),  # relógio que voltou
    ],
)
def test_automatic_check_at_most_once_a_day(last: datetime | None, due: bool) -> None:
    assert is_check_due(last, NOW) is due
