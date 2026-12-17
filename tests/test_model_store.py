"""Testes da loja de modelos com um Hub falso e MODELS_DIR temporário."""

import errno
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from separador import config
from separador.cancellation import CancelToken
from separador.engines.model_cache import is_complete, require_model_dir
from separador.engines.model_catalog import ModelSource
from separador.engines.model_store import HubModelStore
from separador.errors import ModelDownloadError, ModelStorageError, ProcessingCancelled
from separador.models import AiModel
from tests.hub_cache import COMMIT, add_to_hub_cache, pin, use_temporary_models_dir
from tests.hub_server import FakeHubClient

MODEL = AiModel("Modelo X", "motor", 1)
OTHER = AiModel("Modelo Y", "motor", 1)
REPO = "org/modelo-x"
FILES = {
    "model.bin": b"0123456789" * 10,
    "config.json": b"{}",
    "vocabulary.txt": b"a b c",
}
SIZE = 100 + 2 + 5


PIN = pin(REPO, FILES)
CATALOG = (ModelSource(MODEL, PIN), ModelSource(OTHER, pin("org/modelo-y", FILES)))


@pytest.fixture(autouse=True)
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(constants, "HF_HUB_CACHE", constants.HF_HUB_CACHE)  # restaura no fim
    return use_temporary_models_dir(monkeypatch, tmp_path)


@pytest.fixture
def client() -> FakeHubClient:
    return FakeHubClient(dict(FILES))


@pytest.fixture
def store(client: FakeHubClient) -> HubModelStore:
    return HubModelStore(client, CATALOG, retry_seconds=0.0, connection_timeout=0.3)


def download(store: HubModelStore, cancel: CancelToken | None = None) -> list[tuple[int, int]]:
    progress: list[tuple[int, int]] = []
    store.download(MODEL, lambda *values: progress.append(values), cancel or CancelToken())
    return progress


def cancel_at(store: HubModelStore, limit: int) -> None:
    """Baixa e cancela quando chegarem `limit` bytes."""
    cancel = CancelToken()

    def on_progress(received: int, total: int) -> None:
        if received >= limit:
            cancel.cancel()

    with pytest.raises(ProcessingCancelled):
        store.download(MODEL, on_progress, cancel)


def installed(store: HubModelStore) -> list[bool]:
    return [status.installed for status in store.status()]


# --- Consulta ----------------------------------------------------------------------------


def test_nothing_downloaded_yet(store: HubModelStore) -> None:
    assert store.models() == (MODEL, OTHER)
    assert installed(store) == [False, False]
    assert [status.disk_bytes for status in store.status()] == [0, 0]
    assert store.disk_usage() == 0


def test_model_downloaded_by_the_library_is_recognized(store: HubModelStore) -> None:
    small = {name: content for name, content in FILES.items() if name != "model.bin"}
    add_to_hub_cache(PIN, small)
    assert installed(store) == [False, False]  # faltam os pesos
    add_to_hub_cache(PIN, {"model.bin": FILES["model.bin"]})
    assert installed(store) == [True, False]
    assert store.status()[0].disk_bytes == SIZE


def test_other_revision_on_disk_is_replaced_by_the_pinned_one(
    store: HubModelStore, client: FakeHubClient
) -> None:
    add_to_hub_cache(pin(REPO, FILES, revision="f" * 40), FILES)
    assert installed(store) == [False, False]
    download(store)
    assert client.revisions == {(REPO, COMMIT)}
    assert installed(store) == [True, False]


def test_links_to_the_same_content_count_once(store: HubModelStore, cache: Path) -> None:
    snapshot = add_to_hub_cache(PIN, {**FILES, "model.bin": b""})
    (snapshot / "model.bin").unlink()
    blob = cache / "blobs" / "abc"  # armazém comum do huggingface_hub, fora do repositório
    blob.parent.mkdir()
    blob.write_bytes(FILES["model.bin"])
    try:
        (snapshot / "model.bin").symlink_to(blob)
    except OSError:
        pytest.xfail("este Windows não permite criar links simbólicos")
    assert installed(store)[0]
    assert store.status()[0].disk_bytes == SIZE
    assert store.disk_usage() == SIZE


# --- Download ----------------------------------------------------------------------------


def test_download_puts_the_model_where_the_libraries_look(
    store: HubModelStore, cache: Path
) -> None:
    progress = download(store)
    assert installed(store) == [True, False]
    folder = Path(snapshot_download(REPO, cache_dir=str(cache), local_files_only=True))
    assert {path.name for path in folder.iterdir()} == {
        "config.json",
        "model.bin",
        "vocabulary.txt",
    }
    assert (folder / "model.bin").read_bytes() == FILES["model.bin"]
    assert not list((config.MODELS_DIR / config.PARTIAL_DOWNLOADS_DIRNAME).iterdir())
    received = [done for done, _ in progress]
    assert {total for _, total in progress} == {SIZE}
    assert received == sorted(received)
    assert received[0] == 0
    assert received[-1] == SIZE


def test_files_in_a_subfolder_stay_together(client: FakeHubClient) -> None:
    """O Nemotron guarda o modelo e os pesos dele na pasta onnx/."""
    files = {"onnx/model.onnx": b"grafo", "onnx/model.onnx_data": b"pesos" * 10}
    client.files = files
    source = ModelSource(MODEL, pin(REPO, files))
    store = HubModelStore(client, (source,), retry_seconds=0.0)
    download(store)
    assert installed(store) == [True]
    folder = require_model_dir(MODEL.name, source.pin)
    assert {name: (folder / name).read_bytes() for name in files} == files
    assert not list((config.MODELS_DIR / config.PARTIAL_DOWNLOADS_DIRNAME).iterdir())
    store.delete_all()
    assert installed(store) == [False]


def test_weights_are_the_last_file(store: HubModelStore, client: FakeHubClient) -> None:
    download(store)
    assert [name for name, _ in client.fetches] == ["config.json", "vocabulary.txt", "model.bin"]


def test_cancelled_download_resumes_where_it_stopped(
    store: HubModelStore, client: FakeHubClient
) -> None:
    cancel_at(store, 50)
    assert installed(store) == [False, False]
    partial = store.status()[0].disk_bytes - 7  # sem os dois arquivos pequenos
    assert 0 < partial < 100

    client.fetches.clear()
    progress = download(store)
    assert client.fetches == [("model.bin", partial)]  # nada foi baixado duas vezes
    assert progress[0] == (7 + partial, SIZE)
    assert installed(store) == [True, False]


def test_new_version_of_the_model_does_not_continue_the_old_download(
    store: HubModelStore, client: FakeHubClient
) -> None:
    cancel_at(store, 50)
    client.files["model.bin"] = b"9876543210" * 10
    newer = ModelSource(MODEL, pin(REPO, client.files, revision="a" * 40))
    client.fetches.clear()
    download(HubModelStore(client, [newer], retry_seconds=0.0))
    assert ("model.bin", 0) in client.fetches
    assert is_complete(newer.pin)


def test_short_network_failures_are_retried(store: HubModelStore, client: FakeHubClient) -> None:
    # Mais falhas do que tentativas permitidas, mas cada uma depois de receber algo novo.
    failures = config.MODEL_DOWNLOAD_ATTEMPTS + 2
    client.fetch_errors = [ConnectionResetError(errno.ECONNRESET, "caiu")] * failures
    download(store)
    assert installed(store)[0]


def test_gives_up_after_attempts_without_progress(
    store: HubModelStore, client: FakeHubClient
) -> None:
    cancel_at(store, 50)
    client.fetches.clear()
    client.fail_before_data = True
    client.fetch_errors = [ConnectionResetError(errno.ECONNRESET, "caiu")] * 100
    before = store.status()[0].disk_bytes
    with pytest.raises(ModelDownloadError, match="continua de onde parou"):
        download(store)
    assert len(client.fetches) == config.MODEL_DOWNLOAD_ATTEMPTS
    assert store.status()[0].disk_bytes == before  # o que já tinha chegado continua lá


def test_cancel_while_waiting_to_retry(client: FakeHubClient) -> None:
    store = HubModelStore(client, CATALOG, retry_seconds=60.0)
    client.fail_before_data = True
    client.fetch_errors = [ConnectionResetError("caiu")] * 100
    cancel = CancelToken()
    timer = threading.Timer(0.2, cancel.cancel)
    timer.start()
    started = time.monotonic()
    with pytest.raises(ProcessingCancelled):
        download(store, cancel)
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("name", ["model.bin", "config.json"])
def test_file_different_from_the_pinned_one_is_discarded(
    store: HubModelStore, client: FakeHubClient, name: str
) -> None:
    good = client.files[name]
    client.files[name] = good[:-1] + b"X"  # mesmo tamanho, outro conteúdo
    with pytest.raises(ModelDownloadError, match="chegou com defeito"):
        download(store)
    assert installed(store) == [False, False]
    client.files[name] = good
    client.fetches.clear()
    download(store)
    assert client.fetches[0] == (name, 0)  # recomeça do zero
    assert installed(store)[0]


def test_not_enough_disk_space(
    store: HubModelStore, client: FakeHubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = shutil.disk_usage(config.MODELS_DIR.anchor)._replace(free=0)
    monkeypatch.setattr(shutil, "disk_usage", lambda folder: usage)
    with pytest.raises(ModelDownloadError, match="Não há espaço em disco para o modelo Modelo X"):
        download(store)
    assert client.fetches == []


def test_disk_error_is_not_retried(store: HubModelStore, client: FakeHubClient) -> None:
    client.fetch_errors = [OSError(errno.ENOSPC, "disco cheio")]
    with pytest.raises(ModelDownloadError, match="Não foi possível gravar"):
        download(store)
    assert len(client.fetches) == 1


class NotFoundError(HfHubHTTPError):
    """Resposta de erro do servidor, sem precisar montar a resposta HTTP."""

    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)


def test_revision_gone_from_the_server(store: HubModelStore, client: FakeHubClient) -> None:
    client.fail_before_data = True
    client.fetch_errors = [NotFoundError("404 Client Error")] * config.MODEL_DOWNLOAD_ATTEMPTS
    with pytest.raises(ModelDownloadError, match="O servidor não entregou o modelo Modelo X"):
        download(store)


def waiting_for(event: threading.Event) -> Callable[[], None]:
    """Consulta que não responde até o evento (como um DNS sem resposta)."""

    def wait() -> None:
        event.wait(30)

    return wait


# --- Conexão -----------------------------------------------------------------------------


def test_connection_available(store: HubModelStore) -> None:
    store.check_connection(MODEL, CancelToken())


def test_connection_refused(store: HubModelStore, client: FakeHubClient) -> None:
    def refuse() -> None:
        raise ConnectionRefusedError("recusada")

    client.connection = refuse
    with pytest.raises(ModelDownloadError, match="Sem conexão para baixar o modelo Modelo X"):
        store.check_connection(MODEL, CancelToken())


def test_slow_connection_check_has_a_deadline(store: HubModelStore, client: FakeHubClient) -> None:
    released = threading.Event()
    client.connection = waiting_for(released)
    started = time.monotonic()
    with pytest.raises(ModelDownloadError, match="Sem conexão"):
        store.check_connection(MODEL, CancelToken())
    assert time.monotonic() - started < 5
    released.set()


def test_connection_check_can_be_cancelled(client: FakeHubClient) -> None:
    released = threading.Event()
    client.connection = waiting_for(released)
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(ProcessingCancelled):
        HubModelStore(client, CATALOG).check_connection(MODEL, cancel)
    released.set()


def test_connection_deadline_is_a_few_seconds() -> None:
    assert config.MODEL_CONNECTION_TIMEOUT_SECONDS <= 5


# --- Exclusão ----------------------------------------------------------------------------


def test_delete_all_empties_the_folder_but_keeps_it(store: HubModelStore) -> None:
    download(store)
    (config.MODELS_DIR / "solto.txt").write_text("x", encoding="utf-8")
    store.delete_all()
    assert config.MODELS_DIR.is_dir()
    assert not list(config.MODELS_DIR.iterdir())
    assert installed(store) == [False, False]
    store.delete_all()  # de novo, sem nada


def test_delete_all_without_the_folder(store: HubModelStore) -> None:
    assert not config.MODELS_DIR.exists()
    store.delete_all()


def test_delete_failure_is_a_clear_error(
    store: HubModelStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    download(store)

    def in_use(path: Path) -> None:
        raise PermissionError(errno.EACCES, "em uso")

    monkeypatch.setattr(shutil, "rmtree", in_use)
    with pytest.raises(ModelStorageError, match="Não foi possível apagar"):
        store.delete_all()
