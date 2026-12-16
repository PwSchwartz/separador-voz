"""Testes do glossário em CSV: o que o Excel grava e o que ele abre."""

from pathlib import Path

import pytest

from separador.errors import GlossaryError
from separador.glossaries.csv_file import read_csv, split_variants, write_csv
from separador.models import Glossary, GlossaryEntry

ENTRIES = (
    GlossaryEntry("Geralt", ("Gerald", "Garret")),
    GlossaryEntry("save point", (), "ponto de gravação"),
    GlossaryEntry("Roche, o Azul", ("Roach; Blue",), 'O "Azul", capitão'),
    GlossaryEntry("ゲラルト", (), "Géralt de Rív"),
)


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def test_round_trip_with_accents_commas_and_quotes(tmp_path: Path) -> None:
    path = tmp_path / "jogo.csv"
    write_csv(Glossary("The Witcher 3", ENTRIES), path)
    read = read_csv(path)
    assert read.name == "jogo"
    # Um separador dentro de uma variação vira duas variações; o resto volta igual.
    assert read.entries[2] == GlossaryEntry("Roche, o Azul", ("Roach", "Blue"), 'O "Azul", capitão')
    assert [e for i, e in enumerate(read.entries) if i != 2] == [
        e for i, e in enumerate(ENTRIES) if i != 2
    ]


def test_written_file_opens_in_excel_in_portuguese(tmp_path: Path) -> None:
    path = tmp_path / "nova" / "jogo.csv"
    write_csv(Glossary("x", ENTRIES), path)
    data = path.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    lines = data.decode("utf-8-sig").splitlines()
    assert lines[:3] == [
        "termo;variacoes;traducao",
        "Geralt;Gerald, Garret;",
        "save point;;ponto de gravação",
    ]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
@pytest.mark.parametrize("delimiter", [";", ",", "\t"])
def test_encodings_and_delimiters(tmp_path: Path, encoding: str, delimiter: str) -> None:
    rows = [["Termo", "Variações", "Tradução"], ["Última", '"Ultimo, Ultmo"', "A última"]]
    text = "\r\n".join(delimiter.join(row) for row in rows)
    glossary = read_csv(write(tmp_path / "a.csv", text, encoding), "Nome dado")
    assert glossary == Glossary(
        "Nome dado", (GlossaryEntry("Última", ("Ultimo", "Ultmo"), "A última"),)
    )


def test_without_header_blank_lines_and_missing_columns(tmp_path: Path) -> None:
    text = "Geralt\n\nCiri;Siri\n;sem termo;x\nGeralt;Gerald;\nTriss;;;coluna a mais\n"
    assert read_csv(write(tmp_path / "a.csv", text)).entries == (
        GlossaryEntry("Geralt", ("Gerald",)),
        GlossaryEntry("Ciri", ("Siri",)),
        GlossaryEntry("Triss"),
    )


def test_separator_line_of_excel(tmp_path: Path) -> None:
    path = write(tmp_path / "a.csv", "sep=|\nCiri|Siri|\n")
    assert read_csv(path).entries == (GlossaryEntry("Ciri", ("Siri",)),)


def test_line_break_inside_quotes(tmp_path: Path) -> None:
    path = write(tmp_path / "a.csv", 'termo;variacoes\nCiri;"Siri\nSeery"\n')
    assert read_csv(path).entries == (GlossaryEntry("Ciri", ("Siri", "Seery")),)


@pytest.mark.parametrize("text", ["", "termo;variacoes;traducao\n", "\n;;\n"])
def test_file_without_terms(tmp_path: Path, text: str) -> None:
    with pytest.raises(GlossaryError, match="não tem nenhum termo"):
        read_csv(write(tmp_path / "a.csv", text))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(GlossaryError, match="Não foi possível ler “nada.csv”"):
        read_csv(tmp_path / "nada.csv")


def test_write_failure(tmp_path: Path) -> None:
    (tmp_path / "pasta.csv").mkdir()
    with pytest.raises(GlossaryError, match="Não foi possível gravar"):
        write_csv(Glossary("x"), tmp_path / "pasta.csv")


def test_split_variants() -> None:
    assert split_variants(" Siri, Seery ;Cirie|,") == ("Siri", "Seery", "Cirie")
