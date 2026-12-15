"""Acesso ao Hugging Face Hub: conexão, lista de arquivos e download com retomada.

O hf_hub_download do huggingface_hub descarta o que baixou quando é interrompido. Aqui
se usa a função http_get dele, que aceita continuar a partir de um ponto do arquivo.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from separador import config


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """Arquivo de um repositório; o SHA-256 só existe para os arquivos grandes (LFS)."""

    name: str
    size: int
    sha256: str | None


@dataclass(frozen=True, slots=True)
class RepoListing:
    """Arquivos de um repositório numa versão (commit)."""

    commit: str
    files: tuple[RemoteFile, ...]


class HubClient(Protocol):
    """O que a loja de modelos usa do Hub (os testes injetam uma versão falsa)."""

    def check_connection(self, timeout: float) -> None:
        """Lança alguma exceção se o Hub não puder ser alcançado."""
        ...

    def list_files(self, repo_id: str) -> RepoListing:
        """Versão atual do repositório e os arquivos dela."""
        ...

    def fetch(
        self,
        repo_id: str,
        commit: str,
        file: RemoteFile,
        target: Path,
        on_bytes: Callable[[int], None],
    ) -> None:
        """Baixa `file` para `target`, continuando do tamanho que `target` já tem.

        `on_bytes` recebe quantos bytes do arquivo já chegaram (contando os de antes) e
        pode lançar uma exceção para interromper; o que já foi gravado fica em `target`.
        """
        ...


class HuggingFaceClient:
    """HubClient de verdade. Os modelos são públicos: nenhuma credencial é enviada."""

    def check_connection(self, timeout: float) -> None:
        from huggingface_hub import constants, get_session

        # Qualquer resposta serve, mesmo de erro: o servidor foi alcançado.
        get_session().head(constants.ENDPOINT, timeout=timeout)

    def list_files(self, repo_id: str) -> RepoListing:
        from huggingface_hub import HfApi

        info = HfApi(token=False).model_info(
            repo_id, files_metadata=True, timeout=config.MODEL_LISTING_TIMEOUT_SECONDS
        )
        if info.sha is None:
            raise ValueError(f"O Hub não informou a versão de {repo_id}.")
        files = tuple(
            RemoteFile(item.rfilename, item.size or 0, item.lfs.sha256 if item.lfs else None)
            for item in info.siblings or ()
        )
        return RepoListing(info.sha, files)

    def fetch(
        self,
        repo_id: str,
        commit: str,
        file: RemoteFile,
        target: Path,
        on_bytes: Callable[[int], None],
    ) -> None:
        from huggingface_hub import constants, hf_hub_url
        from huggingface_hub.file_download import http_get

        # Lida pela biblioteca a cada download; o padrão (10 MB) atrasaria o
        # cancelamento e o progresso em conexões lentas.
        constants.DOWNLOAD_CHUNK_SIZE = config.MODEL_DOWNLOAD_CHUNK_BYTES
        resume_size = target.stat().st_size if target.exists() else 0
        with target.open("ab") as output:
            http_get(
                hf_hub_url(repo_id, file.name, revision=commit),
                output,
                resume_size=resume_size,
                expected_size=file.size,
                tqdm_class=_byte_counter(on_bytes),
                _nb_retries=0,  # quem tenta de novo é a loja, que verifica o cancelamento
            )


def _byte_counter(on_bytes: Callable[[int], None]) -> Any:
    """Classe no lugar da barra do tqdm: em vez de desenhar, informa os bytes recebidos."""

    class ByteCounter:
        def __init__(self, *args: object, initial: int = 0, **kwargs: object) -> None:
            # `initial` é 0 se o servidor recusou a retomada e o arquivo recomeçou.
            self._received = initial

        def update(self, count: int = 1) -> None:
            self._received += count
            on_bytes(self._received)

        def close(self) -> None: ...

        def __enter__(self) -> "ByteCounter":
            return self

        def __exit__(self, *exc_info: object) -> None: ...

    return ByteCounter
