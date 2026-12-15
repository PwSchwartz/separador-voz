"""Modelos de IA no disco: o que já foi baixado, download com retomada e exclusão.

Os arquivos vão para o cache do Hugging Face Hub em MODELS_DIR, na estrutura de pastas
que o demucs e o faster-whisper procuram (models--<repo>/snapshots/<commit>/<arquivo>,
com a versão em refs/main). Cada um é baixado antes para uma pasta de downloads pela
metade e só muda para o cache depois de conferido; os pesos são os últimos. Assim, um
download interrompido nunca parece completo e continua de onde parou.
"""

import errno
import hashlib
import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.engines.hub_client import HubClient, HuggingFaceClient, RemoteFile, RepoListing
from separador.engines.model_cache import (
    are_cached,
    huggingface_cache_dir,
    is_connection_error,
    offline_error,
    use_models_dir,
)
from separador.engines.model_catalog import CATALOG, ModelSource
from separador.errors import ModelDownloadError, ModelStorageError, ProcessingCancelled
from separador.formatting import format_bytes
from separador.models import AiModel, BytesCallback, ModelStatus

logger = logging.getLogger(__name__)

INTERRUPTED_MESSAGE = (
    "O download do modelo {model} foi interrompido. Verifique a conexão e tente de novo: "
    "ele continua de onde parou."
)
SERVER_MESSAGE = "O servidor não entregou o modelo {model}. Espere alguns minutos e tente de novo."
CORRUPTED_MESSAGE = "O modelo {model} chegou com defeito e foi descartado. Tente baixar de novo."
NO_SPACE_MESSAGE = "Não há espaço em disco para o modelo {model}: faltam {missing}."
WRITE_MESSAGE = "Não foi possível gravar o modelo {model} no disco."
DELETE_MESSAGE = (
    "Não foi possível apagar todos os modelos. Feche outros programas que possam estar "
    "usando esses arquivos e tente de novo."
)

_HASH_BLOCK_BYTES = 8 * 1024 * 1024
_POLL_SECONDS = 0.1
# Erros do disco: tentar de novo não resolve (os de rede têm outros códigos).
_DISK_ERRNOS = frozenset({errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS, errno.EIO})


class HubModelStore:
    """Modelos do catálogo no cache em MODELS_DIR; implementa o Protocol ModelStore."""

    def __init__(
        self,
        client: HubClient | None = None,
        catalog: Sequence[ModelSource] = CATALOG,
        retry_seconds: float = config.MODEL_DOWNLOAD_RETRY_SECONDS,
        connection_timeout: float = config.MODEL_CONNECTION_TIMEOUT_SECONDS,
    ) -> None:
        self._client = client or HuggingFaceClient()
        self._catalog = tuple(catalog)
        self._retry_seconds = retry_seconds
        self._connection_timeout = connection_timeout

    # --- Consulta ----------------------------------------------------------------------

    def models(self) -> tuple[AiModel, ...]:
        return tuple(source.model for source in self._catalog)

    def status(self) -> tuple[ModelStatus, ...]:
        return tuple(
            ModelStatus(source.model, is_installed(source), _size_of(_source_files(source)))
            for source in self._catalog
        )

    def disk_usage(self) -> int:
        return _size_of(_real_files(config.MODELS_DIR))

    # --- Download ----------------------------------------------------------------------

    def check_connection(self, model: AiModel, cancel: CancelToken) -> None:
        """O prazo vale para tudo, inclusive o DNS, que sozinho pode levar mais de 10 s."""
        timeout = self._connection_timeout
        error = _run_with_deadline(lambda: self._client.check_connection(timeout), timeout, cancel)
        if error is not None:
            raise offline_error(model.name, error) from error

    def download(self, model: AiModel, on_progress: BytesCallback, cancel: CancelToken) -> None:
        source = next(source for source in self._catalog if source.model == model)
        cancel.raise_if_cancelled()
        use_models_dir()
        listing = self._list_files(source)
        logger.info("Baixando o modelo %s (%s)", model.name, source.repo_id)
        try:
            self._download_files(source, listing, on_progress, cancel)
        except OSError as exc:
            raise ModelDownloadError(
                WRITE_MESSAGE.format(model=model.name), f"{type(exc).__name__}: {exc}"
            ) from exc
        logger.info("Modelo %s baixado.", model.name)

    def _list_files(self, source: ModelSource) -> RepoListing:
        """Arquivos do modelo, do menor para o maior: os pesos ficam por último."""
        name = source.model.name
        try:
            listing = self._client.list_files(source.repo_id)
        except Exception as exc:
            if is_connection_error(exc):
                raise offline_error(name, exc) from exc
            detail = f"{type(exc).__name__}: {exc}"
            raise ModelDownloadError(SERVER_MESSAGE.format(model=name), detail) from exc
        files = sorted(
            (file for file in listing.files if source.uses(file.name)), key=lambda file: file.size
        )
        missing = set(source.required) - {file.name for file in files}
        if missing:
            detail = f"Faltam arquivos em {source.repo_id}: {', '.join(sorted(missing))}"
            raise ModelDownloadError(SERVER_MESSAGE.format(model=name), detail)
        return RepoListing(listing.commit, tuple(files))

    def _download_files(
        self,
        source: ModelSource,
        listing: RepoListing,
        on_progress: BytesCallback,
        cancel: CancelToken,
    ) -> None:
        snapshot = _repo_dir(source) / "snapshots" / listing.commit
        partial_dir = _partial_dir(source)
        for folder in (snapshot, partial_dir):
            folder.mkdir(parents=True, exist_ok=True)
        pending = [f for f in listing.files if _file_size(snapshot / f.name) != f.size]
        _require_disk_space(source, pending, partial_dir)
        total = sum(file.size for file in listing.files)
        done = total - sum(file.size for file in pending)
        for file in pending:
            partial = partial_dir / _partial_name(file, listing.commit)

            def on_bytes(received: int, done: int = done) -> None:
                cancel.raise_if_cancelled()
                on_progress(min(done + received, total), total)

            self._fetch(source, listing.commit, file, partial, on_bytes, cancel)
            _verify(source, file, partial, cancel)
            partial.replace(snapshot / file.name)
            done += file.size
        _write_reference(source, listing.commit)
        shutil.rmtree(partial_dir, ignore_errors=True)
        on_progress(total, total)

    def _fetch(
        self,
        source: ModelSource,
        commit: str,
        file: RemoteFile,
        partial: Path,
        on_bytes: Callable[[int], None],
        cancel: CancelToken,
    ) -> None:
        """Baixa um arquivo inteiro; numa falha, continua do ponto em que parou.

        Desiste depois de MODEL_DOWNLOAD_ATTEMPTS tentativas seguidas sem nada novo.
        """
        _prepare_partial(file, partial)
        on_bytes(partial.stat().st_size)
        attempts = 0
        while (size := partial.stat().st_size) != file.size:
            cancel.raise_if_cancelled()
            try:
                self._client.fetch(source.repo_id, commit, file, partial, on_bytes)
            except ProcessingCancelled:
                raise
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno in _DISK_ERRNOS:
                    raise
                attempts = 1 if partial.stat().st_size > size else attempts + 1
                logger.warning("Download de %s interrompido: %s", file.name, exc)
                if attempts >= config.MODEL_DOWNLOAD_ATTEMPTS:
                    raise ModelDownloadError(
                        INTERRUPTED_MESSAGE.format(model=source.model.name),
                        f"{type(exc).__name__}: {exc}",
                    ) from exc
                _prepare_partial(file, partial)
                _wait(self._retry_seconds, cancel)

    # --- Exclusão ----------------------------------------------------------------------

    def delete_all(self) -> None:
        if not config.MODELS_DIR.is_dir():
            return
        try:
            # A pasta em si fica: o usuário pode tê-la ligado a outro disco.
            for item in config.MODELS_DIR.iterdir():
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        except OSError as exc:
            raise ModelStorageError(DELETE_MESSAGE, f"{type(exc).__name__}: {exc}") from exc
        logger.info("Modelos apagados de %s", config.MODELS_DIR)


def is_installed(source: ModelSource) -> bool:
    """True se todos os arquivos obrigatórios do modelo estão no cache (consulta só o disco)."""
    return are_cached(source.repo_id, source.required)


# --- Arquivos ----------------------------------------------------------------------------


def _repo_dir(source: ModelSource) -> Path:
    return huggingface_cache_dir() / f"models--{source.repo_id.replace('/', '--')}"


def _partial_dir(source: ModelSource) -> Path:
    return config.MODELS_DIR / config.PARTIAL_DOWNLOADS_DIRNAME / _repo_dir(source).name


def _partial_name(file: RemoteFile, commit: str) -> str:
    """Nome ligado ao conteúdo: uma versão nova do modelo não continua o download da antiga."""
    return f"{(file.sha256 or commit)[:16]}-{file.name}"


def _write_reference(source: ModelSource, commit: str) -> None:
    """Diz às bibliotecas qual versão usar; só com todos os arquivos no lugar."""
    refs = _repo_dir(source) / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(commit, encoding="ascii")


def _prepare_partial(file: RemoteFile, partial: Path) -> None:
    """Garante um arquivo de onde dá para continuar.

    Maior que o esperado, ou sem SHA-256 para conferir depois (são os pequenos), ele
    recomeça do zero.
    """
    if file.sha256 is None or _file_size(partial) > file.size:
        partial.unlink(missing_ok=True)
    partial.touch()


def _file_size(path: Path) -> int:
    """Tamanho do arquivo, ou -1 se ele não existe."""
    return path.stat().st_size if path.is_file() else -1


def _require_disk_space(source: ModelSource, files: Sequence[RemoteFile], folder: Path) -> None:
    have = _size_of(_real_files(folder))
    missing = sum(file.size for file in files) - have - shutil.disk_usage(folder).free
    if missing > 0:
        message = NO_SPACE_MESSAGE.format(model=source.model.name, missing=format_bytes(missing))
        raise ModelDownloadError(message, f"Pasta: {folder}")


def _verify(source: ModelSource, file: RemoteFile, partial: Path, cancel: CancelToken) -> None:
    """Confere o SHA-256; com defeito, descarta o arquivo para a próxima vez recomeçar."""
    if file.sha256 is None:
        return
    digest = hashlib.sha256()
    with partial.open("rb") as content:
        while block := content.read(_HASH_BLOCK_BYTES):
            cancel.raise_if_cancelled()
            digest.update(block)
    if digest.hexdigest() != file.sha256:
        partial.unlink()
        detail = f"{file.name}: SHA-256 {digest.hexdigest()}, esperado {file.sha256}"
        raise ModelDownloadError(CORRUPTED_MESSAGE.format(model=source.model.name), detail)


def _real_files(folder: Path) -> set[Path]:
    """Arquivos da pasta com os links resolvidos: o mesmo conteúdo não conta duas vezes."""
    return {path.resolve() for path in folder.rglob("*") if path.is_file()}


def _source_files(source: ModelSource) -> set[Path]:
    return _real_files(_repo_dir(source)) | _real_files(_partial_dir(source))


def _size_of(files: Iterable[Path]) -> int:
    return sum(path.stat().st_size for path in files)


# --- Espera ------------------------------------------------------------------------------


def _run_with_deadline(
    action: Callable[[], None], timeout: float, cancel: CancelToken
) -> Exception | None:
    """Roda `action` por no máximo `timeout` segundos; devolve o erro dela ou TimeoutError.

    A consulta ao DNS não aceita prazo nem cancelamento, por isso vai numa thread que,
    se demorar, é abandonada.
    """
    errors: list[Exception] = []

    def target() -> None:
        try:
            action()
        except Exception as exc:  # devolvida a quem chamou
            errors.append(exc)

    worker = threading.Thread(target=target, name="verificar-conexao", daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout
    while worker.is_alive():
        cancel.raise_if_cancelled()
        if time.monotonic() >= deadline:
            return TimeoutError(f"sem resposta em {timeout:g} s")
        worker.join(_POLL_SECONDS)
    cancel.raise_if_cancelled()
    return errors[0] if errors else None


def _wait(seconds: float, cancel: CancelToken) -> None:
    """Espera atendendo ao cancelamento."""
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        cancel.raise_if_cancelled()
        time.sleep(min(remaining, _POLL_SECONDS))
