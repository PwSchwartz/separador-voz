"""Executa um modelo GGUF com o llama-server do llama.cpp.

O programa roda escondido, só em 127.0.0.1, numa porta livre e com uma chave de acesso
sorteada, enquanto houver tradução a fazer. Encerrar o processo é o que cancela um pedido
em andamento e o que devolve a memória da GPU.

Na GPU é usada a versão Vulkan, só em placas NVIDIA (as de outras marcas não foram testadas;
nelas a tradução roda na CPU).
"""

import http.client
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final

from separador import config
from separador.cancellation import CancelToken
from separador.errors import TranslationError
from separador.models import Device
from separador.processes import creation_flags, end_with_app

logger = logging.getLogger(__name__)

_LOAD_ERROR: Final = "Não foi possível carregar o modelo de tradução."
_REQUEST_ERROR: Final = "O programa de tradução parou de responder."
# Por exemplo: "  Vulkan1: NVIDIA GeForce RTX 4060 Laptop GPU (7956 MiB, 7188 MiB free)".
_DEVICE_LINE = re.compile(r"^\s*(?P<id>\w+): (?P<name>.+) \((?P<total>\d+) MiB, \d+ MiB free\)")


# --- Localização --------------------------------------------------------------------


def find_llama_server() -> Path:
    """Caminho do llama-server; lança TranslationError se não for encontrado."""
    for folder in _candidate_dirs():
        path = folder / _executable_name()
        if path.is_file():
            return path
    raise TranslationError(
        "O programa de tradução (llama.cpp) não foi encontrado. Reinstale o aplicativo.",
        detail="No código-fonte, baixe-o com: uv run python packaging/llama_cpp.py",
    )


def _candidate_dirs() -> list[Path]:
    """Variável de ambiente; depois a pasta ao lado do .exe ou, no código-fonte, a do build.

    Não procura no PATH: a versão é fixada, e outra poderia se comportar de outro jeito.
    """
    folders: list[Path] = []
    if env_dir := os.environ.get(config.LLAMA_DIR_ENV_VAR):
        folders.append(Path(env_dir))
    if getattr(sys, "frozen", False):
        folders.append(Path(sys.executable).parent / config.LLAMA_BUNDLED_DIRNAME)
    else:
        folders.append(config.development_llama_dir())
    return folders


def _executable_name() -> str:
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    suffix = ".exe" if platform == "win32" else ""
    return config.LLAMA_SERVER_NAME + suffix


# --- Placa de vídeo -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LlamaDevice:
    """Placa vista pelo llama.cpp; `id` é o nome usado em --device ("Vulkan1")."""

    id: str
    name: str
    total_mib: int


def parse_devices(text: str) -> list[LlamaDevice]:
    """Placas da saída de `llama-server --list-devices`."""
    matches = filter(None, map(_DEVICE_LINE.match, text.splitlines()))
    return [LlamaDevice(match["id"], match["name"], int(match["total"])) for match in matches]


def choose_nvidia(devices: Sequence[LlamaDevice]) -> LlamaDevice | None:
    """A placa NVIDIA com mais memória: em notebooks, a integrada costuma vir primeiro."""
    nvidia = [device for device in devices if "nvidia" in device.name.lower()]
    return max(nvidia, key=lambda device: device.total_mib, default=None)


def find_gpu(server: Path) -> LlamaDevice:
    """Placa NVIDIA que o llama.cpp consegue usar; lança TranslationError se não houver."""
    try:
        result = subprocess.run(
            [str(server), "--list-devices"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            env=_environment(),
            cwd=server.parent,
            timeout=config.LLAMA_START_TIMEOUT_SECONDS,
            creationflags=creation_flags(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TranslationError(_LOAD_ERROR, f"{type(exc).__name__}: {exc}") from exc
    device = choose_nvidia(parse_devices(result.stdout))
    if device is None:
        raise TranslationError(
            "O driver de vídeo não oferece a GPU ao programa de tradução.",
            detail=f"--list-devices: {result.stdout.strip()[-500:]}",
        )
    return device


def _environment(api_key: str = "") -> dict[str, str]:
    """Ambiente do processo, sem as variáveis que mudariam as opções do llama.cpp."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("LLAMA_")
    }
    return environment | ({"LLAMA_API_KEY": api_key} if api_key else {})


# --- Servidor -----------------------------------------------------------------------


def build_server_args(server: Path, model: Path, port: int, gpu: LlamaDevice | None) -> list[str]:
    """Argumentos do llama-server; `gpu` None roda tudo na CPU."""
    slots = config.HY_MT_PARALLEL_REQUESTS
    # -fit off: ou o modelo cabe inteiro na GPU, ou falha e a tradução vai para a CPU. Pela
    # metade na GPU, ele fica mais lento do que se quer e sem aviso.
    device = [gpu.id, "-ngl", "999"] if gpu is not None else ["none", "-ngl", "0"]
    return [
        *(str(server), "--model", str(model)),
        *("--host", config.LLAMA_HOST, "--port", str(port)),
        *("--device", *device, "-fit", "off"),
        *("--ctx-size", str(slots * config.HY_MT_CONTEXT_TOKENS), "--parallel", str(slots)),
        *("--jinja", "--no-ui", "--offline"),
        *("--cache-ram", "0"),  # o padrão guarda até 8 GB de pedidos anteriores na memória
    ]


class LlamaServer:
    """llama-server em execução com um modelo carregado."""

    def __init__(self, server: Path, model: Path, device: Device, cancel: CancelToken) -> None:
        """Abre o programa e espera o modelo carregar; o cancelamento interrompe a espera."""
        self._key = secrets.token_urlsafe(24)
        self._port = _free_port()
        gpu = find_gpu(server) if device is Device.CUDA else None
        args = build_server_args(server, model, self._port, gpu)
        logger.info("Abrindo o llama-server (%s): %s", gpu.name if gpu else "CPU", model.name)
        try:
            self._process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                env=_environment(self._key),
                cwd=server.parent,
                creationflags=creation_flags(),
            )
        except OSError as exc:
            raise TranslationError(_LOAD_ERROR, f"{type(exc).__name__}: {exc}") from exc
        self._unlink = end_with_app(self._process)
        self._tail: deque[str] = deque(maxlen=config.LLAMA_OUTPUT_TAIL_LINES)
        assert self._process.stdout is not None
        self._reader = threading.Thread(
            target=self._drain, args=(self._process.stdout,), name="llama-server", daemon=True
        )
        self._reader.start()
        try:
            self._wait_until_ready(cancel)
        except BaseException:
            self.close()
            raise

    def complete(self, prompt: str) -> str:
        """Resposta do modelo, ou "" se ela não couber no limite de tokens.

        Lança TranslationError se o programa falhar ou for encerrado no meio do pedido.
        """
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.HY_MT_TEMPERATURE,
            "repeat_penalty": config.HY_MT_REPEAT_PENALTY,
            "max_tokens": config.HY_MT_MAX_OUTPUT_TOKENS,
        }
        status, data = self._request(
            "POST", "/v1/chat/completions", body, config.LLAMA_REQUEST_TIMEOUT_SECONDS
        )
        if status == http.client.BAD_REQUEST:  # texto maior que o contexto
            logger.warning("O modelo de tradução recusou um texto: %s", data[:500])
            return ""
        if status != http.client.OK:
            raise TranslationError(_REQUEST_ERROR, f"HTTP {status}: {data[:500]}")
        return parse_completion(data)

    def close(self) -> None:
        """Encerra o programa, o que devolve a memória; pode ser chamado de novo."""
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._reader.join(timeout=5)
        self._unlink()
        self._unlink = lambda: None

    def _wait_until_ready(self, cancel: CancelToken) -> None:
        deadline = time.monotonic() + config.LLAMA_START_TIMEOUT_SECONDS
        while True:
            cancel.raise_if_cancelled()
            if self._process.poll() is not None:
                self._reader.join(timeout=5)
                code = self._process.returncode
                raise TranslationError(_LOAD_ERROR, f"código {code}: {self._output()}")
            if self._is_healthy():
                return
            if time.monotonic() > deadline:
                raise TranslationError(_LOAD_ERROR, f"tempo esgotado: {self._output()}")
            time.sleep(config.LLAMA_POLL_SECONDS)

    def _is_healthy(self) -> bool:
        """O servidor responde 503 enquanto o modelo carrega."""
        try:
            return self._request("GET", "/health", None, 5.0)[0] == http.client.OK
        except TranslationError:
            return False

    def _request(
        self, method: str, path: str, body: Mapping[str, Any] | None, timeout: float
    ) -> tuple[int, str]:
        # http.client, ao contrário do urllib, não passa por um proxy configurado no Windows.
        connection = http.client.HTTPConnection(config.LLAMA_HOST, self._port, timeout=timeout)
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        data = None if body is None else json.dumps(body).encode()
        try:
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as exc:
            detail = f"{type(exc).__name__}: {exc}; {self._output()}"
            raise TranslationError(_REQUEST_ERROR, detail) from exc
        finally:
            connection.close()

    def _drain(self, output: IO[str]) -> None:
        """Lê a saída do programa, que pararia com o cano cheio, e guarda o fim dela."""
        with output:
            for line in output:
                self._tail.append(line.rstrip())

    def _output(self) -> str:
        return "\n".join(list(self._tail))


def parse_completion(data: str) -> str:
    """Texto da resposta de /v1/chat/completions; "" se ela veio cortada."""
    try:
        choice = json.loads(data)["choices"][0]
        text, reason = choice["message"]["content"], choice["finish_reason"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise TranslationError(_REQUEST_ERROR, f"resposta inesperada: {data[:500]}") from exc
    if reason != "stop" or not isinstance(text, str):
        logger.warning("Tradução descartada (%s): %r", reason, str(text)[:200])
        return ""
    return text.strip()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((config.LLAMA_HOST, 0))
        port: int = probe.getsockname()[1]
        return port
