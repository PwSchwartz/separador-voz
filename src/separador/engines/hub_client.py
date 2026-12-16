"""Acesso ao Hugging Face Hub: conexão e download com retomada.

O hf_hub_download do huggingface_hub descarta o que baixou quando é interrompido. Aqui
se usa a função http_get dele, que aceita continuar a partir de um ponto do arquivo.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from separador import config
from separador.models import ModelFile


class HubClient(Protocol):
    """O que a loja de modelos usa do Hub (os testes injetam uma versão falsa)."""

    def check_connection(self, timeout: float) -> None:
        """Lança alguma exceção se o Hub não puder ser alcançado."""
        ...

    def fetch(
        self,
        repo_id: str,
        revision: str,
        file: ModelFile,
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

    def fetch(
        self,
        repo_id: str,
        revision: str,
        file: ModelFile,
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
                hf_hub_url(repo_id, file.name, revision=revision),
                output,
                resume_size=resume_size,
                expected_size=file.size,
                tqdm_class=_byte_counter(on_bytes),
                _nb_retries=0,  # quem tenta de novo é a loja, que verifica o cancelamento
            )


def is_server_refusal(exc: BaseException) -> bool:
    """True se o servidor respondeu com erro (ex.: 404): a conexão não é o problema."""
    from huggingface_hub.errors import HfHubHTTPError

    return isinstance(exc, HfHubHTTPError)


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
