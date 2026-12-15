"""Testes do carregamento das DLLs do CUDA 12 (com o carregamento simulado)."""

import ctypes
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from separador import config, cuda_libs
from separador.errors import HardwareError


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    cuda_libs.preload_cuda12_libraries.cache_clear()
    yield
    cuda_libs.preload_cuda12_libraries.cache_clear()


@pytest.fixture
def fake_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pasta bin falsa e add_dll_directory neutralizado."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cuda_libs, "package_bin_dir", lambda package: tmp_path)
    monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
    return tmp_path


def test_does_nothing_outside_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    def fail(package: str) -> Path | None:
        raise AssertionError("não deveria procurar as DLLs fora do Windows")

    monkeypatch.setattr(cuda_libs, "package_bin_dir", fail)
    cuda_libs.preload_cuda12_libraries()


def test_loads_dlls_by_full_path_in_order(fake_bin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(ctypes, "WinDLL", lambda path: loaded.append(path), raising=False)
    cuda_libs.preload_cuda12_libraries()
    cuda_libs.preload_cuda12_libraries()  # em cache: não carrega de novo
    assert loaded == [str(fake_bin / name) for name in config.CUBLAS12_DLLS]


def test_missing_package_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cuda_libs, "package_bin_dir", lambda package: None)
    with pytest.raises(HardwareError) as info:
        cuda_libs.preload_cuda12_libraries()
    assert "Reinstale" in info.value.user_message


def test_dll_that_fails_to_load_raises(fake_bin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: str) -> None:
        raise OSError("módulo não encontrado")

    monkeypatch.setattr(ctypes, "WinDLL", fail, raising=False)
    with pytest.raises(HardwareError) as info:
        cuda_libs.preload_cuda12_libraries()
    assert info.value.detail is not None
    assert config.CUBLAS12_DLLS[0] in info.value.detail


def test_package_bin_dir_for_missing_package() -> None:
    assert cuda_libs.package_bin_dir("pacote_que_nao_existe.sub") is None


@pytest.mark.skipif(sys.platform != "win32", reason="as wheels nvidia-* com DLLs são do Windows")
def test_package_bin_dir_finds_installed_cublas() -> None:
    bin_dir = cuda_libs.package_bin_dir(config.CUBLAS12_PACKAGE)
    assert bin_dir is not None
    assert all((bin_dir / name).is_file() for name in config.CUBLAS12_DLLS)


# --- App empacotado (PyInstaller) --------------------------------------------------------------


@pytest.fixture
def frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Simula o .exe: sys.frozen e a pasta de bibliotecas em sys._MEIPASS."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    return tmp_path


def make_bundled_bin(base: Path) -> Path:
    bin_dir = base / "nvidia" / "cublas" / "bin"
    bin_dir.mkdir(parents=True)
    for name in config.CUBLAS12_DLLS:
        (bin_dir / name).write_bytes(b"")
    return bin_dir


def test_frozen_app_finds_bundled_dlls(frozen: Path) -> None:
    bin_dir = make_bundled_bin(frozen)
    assert cuda_libs.package_bin_dir(config.CUBLAS12_PACKAGE) == bin_dir


def test_frozen_app_ignores_the_installed_package(frozen: Path) -> None:
    """Empacotado, só vale a pasta do app (o Python de desenvolvimento pode nem existir)."""
    assert cuda_libs.package_bin_dir(config.CUBLAS12_PACKAGE) is None


def test_frozen_app_preloads_bundled_dlls(frozen: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = make_bundled_bin(frozen)
    monkeypatch.setattr(sys, "platform", "win32")
    directories: list[str] = []
    loaded: list[str] = []
    monkeypatch.setattr(os, "add_dll_directory", directories.append, raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", loaded.append, raising=False)
    cuda_libs.preload_cuda12_libraries()
    assert directories == [str(bin_dir)]
    assert loaded == [str(bin_dir / name) for name in config.CUBLAS12_DLLS]


def test_frozen_app_without_dlls_raises(frozen: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(HardwareError):
        cuda_libs.preload_cuda12_libraries()


def test_frozen_without_meipass_finds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert cuda_libs.package_bin_dir(config.CUBLAS12_PACKAGE) is None
