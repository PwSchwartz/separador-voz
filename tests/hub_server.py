"""Hub falso: um cliente em memória e um servidor HTTP local que aceita retomada."""

import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from separador.models import ModelFile


class FakeHubClient:
    """HubClient em memória; grava em blocos de `chunk` bytes.

    `fetch_errors` são lançados, um por tentativa, depois do primeiro bloco recebido
    (ou antes dele, com `fail_before_data`).
    """

    def __init__(self, files: dict[str, bytes], chunk: int = 10) -> None:
        self.files = files
        self.chunk = chunk
        self.connection: Callable[[], None] = lambda: None
        self.fetch_errors: list[Exception] = []
        self.fail_before_data = False
        self.fetches: list[tuple[str, int]] = []  # arquivo e ponto de partida
        self.revisions: set[tuple[str, str]] = set()  # repositório e revisão pedidos

    def check_connection(self, timeout: float) -> None:
        self.connection()

    def fetch(
        self,
        repo_id: str,
        revision: str,
        file: ModelFile,
        target: Path,
        on_bytes: Callable[[int], None],
    ) -> None:
        received = target.stat().st_size
        self.fetches.append((file.name, received))
        self.revisions.add((repo_id, revision))
        error = self.fetch_errors.pop(0) if self.fetch_errors else None
        if error is not None and self.fail_before_data:
            raise error
        content = self.files[file.name]
        with target.open("ab") as output:
            while received < len(content):
                block = content[received : received + self.chunk]
                on_bytes(received + len(block))  # como o http_get: avisa antes de gravar
                output.write(block)
                received += len(block)
                if error is not None:
                    raise error


class _Handler(BaseHTTPRequestHandler):
    server: "HubServer"

    def do_HEAD(self) -> None:  # noqa: N802 - nome definido pelo http.server
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802 - nome definido pelo http.server
        content = self.server.files.get(self.path)
        if content is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        header = self.headers.get("Range")
        match = re.fullmatch(r"bytes=(\d+)-", header or "") if self.server.ranges else None
        start = int(match.group(1)) if match else 0
        self.server.starts.append(start)
        self.send_response(206 if match else 200)
        if match:
            self.send_header("Content-Range", f"bytes {start}-{len(content) - 1}/{len(content)}")
        self.send_header("Content-Length", str(len(content) - start))
        self.end_headers()
        self.wfile.write(content[start:])

    def log_message(self, format: str, *args: object) -> None:
        """Sem registro no console dos testes."""


class HubServer(ThreadingHTTPServer):
    """Serve `files` (caminho → conteúdo); `starts` guarda o ponto de partida de cada GET."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files: dict[str, bytes] = {}
        self.ranges = True
        self.starts: list[int] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


@contextmanager
def running_server() -> Iterator[HubServer]:
    server = HubServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
