"""Testes do packaging/publicacao.py (conferência da tag e notas da versão)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from separador import config

SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "publicacao.py"


@pytest.fixture(scope="module")
def publicacao() -> ModuleType:
    spec = importlib.util.spec_from_file_location("publicacao", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_installer(folder: Path, version: str, parts: list[int]) -> None:
    (folder / f"App-{version}-instalador.exe").write_bytes(b"exe")
    for number in parts:
        (folder / f"App-{version}-instalador-{number}.bin").write_bytes(b"parte")


def test_tag_must_match_the_app_version(publicacao: ModuleType) -> None:
    assert publicacao.tag_problem(f"v{config.APP_VERSION}") is None
    assert publicacao.main(["conferir-tag", f"v{config.APP_VERSION}"]) == 0


@pytest.mark.parametrize("tag", ["v0.0.1", config.APP_VERSION, f"v{config.APP_VERSION}-beta", "v"])
def test_wrong_tag_fails_with_a_clear_message(
    publicacao: ModuleType, tag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert publicacao.main(["conferir-tag", tag]) == 1
    message = capsys.readouterr().out
    assert tag in message
    assert f"esperado: v{config.APP_VERSION}" in message


def test_installer_files_are_ordered_by_part_number(publicacao: ModuleType, tmp_path: Path) -> None:
    make_installer(tmp_path, "2.0.1", list(range(1, 12)))
    make_installer(tmp_path, "2.0.0", [1, 2])  # outra versão na mesma pasta é ignorada
    names = [path.name for path in publicacao.installer_files(tmp_path, "2.0.1")]
    assert names[0] == "App-2.0.1-instalador.exe"
    assert names[1:] == [f"App-2.0.1-instalador-{n}.bin" for n in range(1, 12)]


@pytest.mark.parametrize("parts", [[], [2], [1, 3]])
def test_missing_parts_are_refused(
    publicacao: ModuleType, tmp_path: Path, parts: list[int]
) -> None:
    make_installer(tmp_path, "2.0.1", parts)
    with pytest.raises(RuntimeError, match="incompletas"):
        publicacao.installer_files(tmp_path, "2.0.1")


def test_missing_installer_is_refused(publicacao: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="instalador"):
        publicacao.installer_files(tmp_path, "2.0.1")


def test_release_notes_have_changes_warnings_and_checksums(publicacao: ModuleType) -> None:
    files = [("App.exe", 2_097_152, "aa11"), ("App-1.bin", 1_992_294_400, "bb22")]
    notes = publicacao.release_notes("v2.0.1", "v2.0.0", ["2.5: CI", "2.0.1: ajuste"], files)
    assert "## Mudanças desde a v2.0.0\n\n- 2.5: CI\n- 2.0.1: ajuste\n" in notes
    assert "mesma pasta" in notes
    assert "Executar assim mesmo" in notes
    assert "| App.exe | 2,0 MB | `aa11` |" in notes
    assert "| App-1.bin | 1,86 GB | `bb22` |" in notes
    assert f"{config.REPOSITORY_URL}/compare/v2.0.0...v2.0.1" in notes


def test_first_release_has_no_comparison(publicacao: ModuleType) -> None:
    notes = publicacao.release_notes("v1.0.0", None, ["início"], [("App.exe", 1, "aa")])
    assert "## Mudanças\n\n- início\n" in notes
    assert "/compare/" not in notes


def test_notes_command_writes_both_files(
    publicacao: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_installer(tmp_path, config.APP_VERSION, [1])
    monkeypatch.setattr(publicacao, "previous_tag", lambda tag: None)
    monkeypatch.setattr(publicacao, "changes_since", lambda previous, tag: ["mudança"])
    output = tmp_path / "saida"
    tag = f"v{config.APP_VERSION}"
    assert publicacao.main(["notas", tag, str(tmp_path), str(output)]) == 0
    sums = (output / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert len(sums) == 2
    assert sums[0].endswith(f"  App-{config.APP_VERSION}-instalador.exe")
    assert "- mudança" in (output / "notas.md").read_text(encoding="utf-8")
