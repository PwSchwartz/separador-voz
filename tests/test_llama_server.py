"""llama-server: localização, escolha da placa, argumentos e respostas."""

import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.translators import llama_server
from separador.engines.translators.llama_server import (
    LlamaDevice,
    LlamaServer,
    build_server_args,
    choose_nvidia,
    find_llama_server,
    parse_completion,
    parse_devices,
)
from separador.errors import ProcessingCancelled, TranslationError
from separador.models import Device
from separador.processes import creation_flags, end_with_app

DEVICES_OUTPUT = """load_backend: loaded Vulkan backend
Available devices:
  Vulkan0: Intel(R) UHD Graphics 770 (16251 MiB, 15483 MiB free)
  Vulkan1: NVIDIA GeForce RTX 4060 Laptop GPU (7956 MiB, 7188 MiB free)
"""
NVIDIA = LlamaDevice("Vulkan1", "NVIDIA GeForce RTX 4060 Laptop GPU", 7956)


def make_executable(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / llama_server._executable_name()
    path.write_bytes(b"")
    return path


# --- Localização -------------------------------------------------------------------------


def test_environment_variable_comes_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(config.LLAMA_DIR_ENV_VAR, str(tmp_path))
    expected = make_executable(tmp_path)
    assert find_llama_server() == expected


def test_packaged_app_uses_the_folder_next_to_the_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.LLAMA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "separador.exe"))
    with pytest.raises(TranslationError, match="Reinstale o aplicativo"):
        find_llama_server()
    expected = make_executable(tmp_path / config.LLAMA_BUNDLED_DIRNAME)
    assert find_llama_server() == expected


def test_path_is_not_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_executable(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv(config.LLAMA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "development_llama_dir", lambda: tmp_path / "vazia")
    with pytest.raises(TranslationError):
        find_llama_server()


# --- Placa e argumentos --------------------------------------------------------------------


def test_parse_devices_and_choose_the_nvidia_one() -> None:
    devices = parse_devices(DEVICES_OUTPUT)
    assert [device.id for device in devices] == ["Vulkan0", "Vulkan1"]
    assert choose_nvidia(devices) == NVIDIA


def test_without_nvidia_there_is_no_choice() -> None:
    assert choose_nvidia(parse_devices(DEVICES_OUTPUT.replace("NVIDIA", "AMD"))) is None
    assert parse_devices("Available devices:\n  (none)") == []


def test_nvidia_with_more_memory_wins() -> None:
    larger = LlamaDevice("Vulkan2", "NVIDIA RTX 5090", 32000)
    assert choose_nvidia([NVIDIA, larger]) == larger


@pytest.mark.parametrize(
    ("gpu", "device", "layers"), [(NVIDIA, "Vulkan1", "999"), (None, "none", "0")]
)
def test_server_args(gpu: LlamaDevice | None, device: str, layers: str) -> None:
    args = build_server_args(Path("llama-server.exe"), Path("modelo.gguf"), 5000, gpu)
    options = dict(zip(args, args[1:], strict=False))
    assert options["--device"] == device
    assert options["-ngl"] == layers
    assert options["--host"] == "127.0.0.1"
    assert options["--port"] == "5000"
    assert (
        int(options["--ctx-size"]) == config.HY_MT_PARALLEL_REQUESTS * config.HY_MT_CONTEXT_TOKENS
    )
    assert "--offline" in args


def test_environment_drops_llama_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "1")
    environment = llama_server._environment("chave")
    assert "LLAMA_ARG_N_GPU_LAYERS" not in environment
    assert environment["LLAMA_API_KEY"] == "chave"


# --- Respostas -----------------------------------------------------------------------------


def completion(content: object, reason: str = "stop") -> str:
    return json.dumps({"choices": [{"message": {"content": content}, "finish_reason": reason}]})


def test_parse_completion() -> None:
    assert parse_completion(completion(" Olá. \n")) == "Olá."


def test_truncated_answer_is_discarded() -> None:
    assert parse_completion(completion("Olá olá olá", "length")) == ""


@pytest.mark.parametrize("data", ["", "{}", '{"choices": []}', "não é json"])
def test_unexpected_answer(data: str) -> None:
    with pytest.raises(TranslationError):
        parse_completion(data)


# --- Processo ------------------------------------------------------------------------------


def fake_server_args(code: str) -> list[str]:
    """Programa Python no lugar do llama-server."""
    return [sys.executable, "-c", code]


def open_fake(
    monkeypatch: pytest.MonkeyPatch, code: str, cancel: CancelToken | None = None
) -> LlamaServer:
    monkeypatch.setattr(llama_server, "build_server_args", lambda *args: fake_server_args(code))
    server = Path(sys.executable)
    return LlamaServer(server, Path("modelo.gguf"), Device.CPU, cancel or CancelToken())


def test_program_that_ends_while_loading_reports_its_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = "print('failed to load model'); raise SystemExit(3)"
    with pytest.raises(TranslationError) as caught:
        open_fake(monkeypatch, code)
    assert caught.value.detail is not None
    assert "código 3" in caught.value.detail
    assert "failed to load model" in caught.value.detail


def test_cancel_while_loading_ends_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    cancel = CancelToken()
    processes: list[subprocess.Popen[str]] = []

    def opened(process: subprocess.Popen[str]) -> Callable[[], None]:
        processes.append(process)
        cancel.cancel()
        return lambda: None

    monkeypatch.setattr(llama_server, "end_with_app", opened)
    with pytest.raises(ProcessingCancelled):
        open_fake(monkeypatch, "import time; time.sleep(60)", cancel)
    assert processes[0].poll() is not None


def test_load_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "LLAMA_START_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(TranslationError) as caught:
        open_fake(monkeypatch, "import time; time.sleep(60)")
    assert "tempo esgotado" in str(caught.value.detail)


@pytest.mark.skipif(sys.platform != "win32", reason="Job Object só existe no Windows")
def test_process_ends_when_the_link_is_closed() -> None:
    """É o que o Windows faz quando o aplicativo termina de qualquer jeito."""
    process = subprocess.Popen(
        fake_server_args("import time; time.sleep(60)"), creationflags=creation_flags()
    )
    unlink = end_with_app(process)
    time.sleep(0.2)
    assert process.poll() is None
    unlink()
    process.wait(timeout=10)
