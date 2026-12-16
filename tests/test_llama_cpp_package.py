"""Testes do packaging/llama_cpp.py (zip conferido e só os arquivos necessários), sem rede."""

import hashlib
import importlib.util
import io
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "llama_cpp.py"
OTHERS = ("llama-cli.exe", "ggml-rpc.dll", "LICENSE-LLVM-OpenMP")


@pytest.fixture
def llama_cpp() -> ModuleType:
    spec = importlib.util.spec_from_file_location("llama_cpp", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_zip(path: Path, names: tuple[str, ...]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, name)
    return path


def needed_files(module: ModuleType) -> tuple[str, ...]:
    return tuple(name.replace("*", "haswell") for name in module.FILES)


def test_extracts_only_what_the_app_uses(llama_cpp: ModuleType, tmp_path: Path) -> None:
    needed = needed_files(llama_cpp)
    archive = write_zip(tmp_path / "llama.zip", (*needed, *OTHERS))
    folder = tmp_path / "llama"
    folder.mkdir()
    (folder / "versao-antiga.dll").write_bytes(b"")
    llama_cpp.extract(archive, folder)
    assert {path.name for path in folder.iterdir()} == set(needed)


def test_missing_file_stops_the_build(llama_cpp: ModuleType, tmp_path: Path) -> None:
    archive = write_zip(tmp_path / "llama.zip", needed_files(llama_cpp)[1:])
    with pytest.raises(SystemExit, match="llama-server.exe"):
        llama_cpp.extract(archive, tmp_path / "llama")


def test_zip_is_checked_and_reused(
    llama_cpp: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        downloads.append(url)
        return io.BytesIO(b"conteudo")

    monkeypatch.setattr(llama_cpp.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit, match="SHA-256"):
        llama_cpp.downloaded_zip(tmp_path)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(llama_cpp, "SHA256", hashlib.sha256(b"conteudo").hexdigest())
    assert llama_cpp.downloaded_zip(tmp_path).read_bytes() == b"conteudo"
    llama_cpp.downloaded_zip(tmp_path)
    assert downloads == [llama_cpp.URL] * 2
