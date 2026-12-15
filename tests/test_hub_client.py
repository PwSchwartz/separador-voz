"""Testes do cliente do Hub contra um servidor HTTP local (sem internet)."""

import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import HfApi, constants

from separador import config
from separador.engines.hub_client import HuggingFaceClient, RemoteFile
from tests.hub_cache import COMMIT
from tests.hub_server import HubServer, remote_file, running_server

CONTENT = bytes(range(256)) * 40  # 10.240 bytes
FILE = remote_file("model.bin", CONTENT)


class StopHereError(Exception):
    """Interrupção pedida pelo teste no meio do download."""


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[HubServer]:
    with running_server() as server:
        server.files[f"/org/modelo/resolve/{COMMIT}/model.bin"] = CONTENT
        monkeypatch.setattr(constants, "ENDPOINT", server.url)
        template = server.url + "/{repo_id}/resolve/{revision}/{filename}"
        monkeypatch.setattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", template)
        monkeypatch.setattr(config, "MODEL_DOWNLOAD_CHUNK_BYTES", 1024)
        monkeypatch.setattr(constants, "DOWNLOAD_CHUNK_SIZE", constants.DOWNLOAD_CHUNK_SIZE)
        yield server


def fetch(target: Path, received: list[int], stop_at: int | None = None) -> None:
    def on_bytes(count: int) -> None:
        received.append(count)
        if stop_at is not None and count >= stop_at:
            raise StopHereError

    HuggingFaceClient().fetch("org/modelo", COMMIT, FILE, target, on_bytes)


def test_interrupted_download_resumes_from_the_same_point(
    server: HubServer, tmp_path: Path
) -> None:
    target = tmp_path / "parcial"
    received: list[int] = []
    with pytest.raises(StopHereError):
        fetch(target, received, stop_at=5000)
    partial = target.stat().st_size
    assert 0 < partial < len(CONTENT)

    received.clear()
    fetch(target, received)
    assert server.starts == [0, partial]
    assert target.read_bytes() == CONTENT
    assert received[0] > partial
    assert received == sorted(received)
    assert received[-1] == len(CONTENT)


def test_server_without_resume_support_restarts_the_file(server: HubServer, tmp_path: Path) -> None:
    server.ranges = False
    target = tmp_path / "parcial"
    target.write_bytes(b"lixo" * 100)
    received: list[int] = []
    fetch(target, received)
    assert target.read_bytes() == CONTENT
    assert received[0] <= 1024  # contagem recomeçou junto com o arquivo
    assert received[-1] == len(CONTENT)


def test_connection_check(server: HubServer, monkeypatch: pytest.MonkeyPatch) -> None:
    HuggingFaceClient().check_connection(5.0)
    monkeypatch.setattr(constants, "ENDPOINT", "http://127.0.0.1:9")  # ninguém atende
    started = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017 - qualquer falha vale como "sem conexão"
        HuggingFaceClient().check_connection(1.0)
    assert time.monotonic() - started < 4


def test_listing_converts_the_hub_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    info = SimpleNamespace(
        sha=COMMIT,
        siblings=[
            SimpleNamespace(rfilename="config.json", size=12, lfs=None),
            SimpleNamespace(rfilename="model.bin", size=99, lfs=SimpleNamespace(sha256="abc")),
        ],
    )
    monkeypatch.setattr(HfApi, "model_info", lambda *args, **kwargs: info)
    listing = HuggingFaceClient().list_files("org/modelo")
    assert listing.commit == COMMIT
    assert listing.files == (
        RemoteFile("config.json", 12, None),
        RemoteFile("model.bin", 99, "abc"),
    )
    info.sha = None
    with pytest.raises(ValueError, match="versão"):
        HuggingFaceClient().list_files("org/modelo")
