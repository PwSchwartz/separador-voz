"""Testes das pastas de um trabalho (saída do vídeo e pasta de trabalho)."""

import ctypes
import logging
import shutil
import sys
from pathlib import Path

import pytest

from separador import config, workspace
from separador.errors import InvalidInputError


def test_output_folder_is_named_after_the_video(tmp_path: Path) -> None:
    folder = workspace.output_folder_for(tmp_path / "saida", Path("D:/jogos/Chefe final.mp4"))
    assert folder == tmp_path / "saida" / "Chefe final"


def test_prepare_output_folder_creates_parents_and_reports_creation(tmp_path: Path) -> None:
    folder = tmp_path / "saida" / "video"
    assert workspace.prepare_output_folder(folder) is True
    assert folder.is_dir()
    assert workspace.prepare_output_folder(folder) is False
    assert list(folder.iterdir()) == []  # o teste de gravação não deixa arquivo


def test_prepare_output_folder_inside_a_file_fails(tmp_path: Path) -> None:
    (tmp_path / "arquivo").write_text("x", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        workspace.prepare_output_folder(tmp_path / "arquivo" / "video")


def test_work_dir_is_created_hidden_and_fresh(tmp_path: Path) -> None:
    old = tmp_path / config.WORK_DIRNAME
    old.mkdir()
    (old / "resto.wav").write_bytes(b"x")
    work_dir = workspace.create_work_dir(tmp_path)
    assert work_dir == old
    assert list(work_dir.iterdir()) == []
    if sys.platform == "win32":
        attributes = ctypes.windll.kernel32.GetFileAttributesW(str(work_dir))
        assert attributes & 0x02, "a pasta de trabalho deveria estar oculta"


def test_cleanup_work_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work_dir = workspace.create_work_dir(tmp_path)
    (work_dir / "audio.wav").write_bytes(b"x")
    monkeypatch.setattr(config, "KEEP_WORK_FILES", True)
    workspace.cleanup_work_dir(work_dir)
    assert work_dir.exists()
    monkeypatch.setattr(config, "KEEP_WORK_FILES", False)
    workspace.cleanup_work_dir(work_dir)
    assert not work_dir.exists()
    workspace.cleanup_work_dir(work_dir)  # já apagada: sem erro


def test_cleanup_work_dir_keep_argument(tmp_path: Path) -> None:
    work_dir = workspace.create_work_dir(tmp_path)
    workspace.cleanup_work_dir(work_dir, keep=True)
    assert work_dir.exists()


def test_remove_tree_failure_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def locked(path: object) -> None:
        raise PermissionError("em uso")

    monkeypatch.setattr(shutil, "rmtree", locked)
    with caplog.at_level(logging.WARNING, logger="separador.workspace"):
        workspace.remove_tree(tmp_path)
    assert "Não foi possível apagar" in caplog.text


def test_remove_if_empty(tmp_path: Path) -> None:
    full = tmp_path / "cheia"
    full.mkdir()
    (full / "a.txt").write_text("x", encoding="utf-8")
    workspace.remove_if_empty(full)
    assert full.exists()
    empty = tmp_path / "vazia"
    empty.mkdir()
    workspace.remove_if_empty(empty)
    assert not empty.exists()
    workspace.remove_if_empty(empty)  # já removida: sem erro
