"""Testes da loja de glossários: ida e volta, nomes e arquivos com problemas."""

import json
import logging
from pathlib import Path

import pytest

from separador import config
from separador.errors import GlossaryError, InvalidDataError
from separador.glossaries.store import GlossaryStore, filename_for, unused_name
from separador.models import Glossary, GlossaryEntry

WITCHER = Glossary(
    "The Witcher 3: Wild Hunt",
    (
        GlossaryEntry("Geralt", ("Gerald", "Garret")),
        GlossaryEntry("save point", (), "ponto de gravação"),
        GlossaryEntry("ゲラルト", (), "Geralt"),
    ),
)


@pytest.fixture
def store(tmp_path: Path) -> GlossaryStore:
    return GlossaryStore(tmp_path / "glossarios")


def files(store: GlossaryStore) -> set[str]:
    return {path.name for path in store.folder.iterdir()}


def test_round_trip(store: GlossaryStore) -> None:
    store.save(WITCHER)
    assert store.load_all() == [WITCHER]
    assert files(store) == {"The Witcher 3 Wild Hunt.json"}  # sem ":" e sem temporários


def test_file_is_readable_json(store: GlossaryStore) -> None:
    store.save(WITCHER)
    text = (store.folder / "The Witcher 3 Wild Hunt.json").read_text(encoding="utf-8")
    assert json.loads(text) == {
        "versao": config.GLOSSARY_SCHEMA_VERSION,
        "nome": "The Witcher 3: Wild Hunt",
        "termos": [
            {"termo": "Geralt", "variacoes": ["Gerald", "Garret"], "traducao": None},
            {"termo": "save point", "variacoes": [], "traducao": "ponto de gravação"},
            {"termo": "ゲラルト", "variacoes": [], "traducao": "Geralt"},
        ],
    }
    assert "gravação" in text  # acentos como texto, e não como ç


def test_default_folder_is_in_the_app_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "app_data_dir", lambda: tmp_path / "dados")
    assert GlossaryStore().load_all() == []
    GlossaryStore().save(Glossary("Jogo"))
    assert (tmp_path / "dados" / "glossarios" / "Jogo.json").is_file()


def test_names_are_compared_without_case_and_listed_in_order(store: GlossaryStore) -> None:
    for name in ("Zelda", "alan Wake", "Última"):
        store.create(Glossary(name))
    assert [item.name for item in store.load_all()] == ["alan Wake", "Zelda", "Última"]
    assert store.get("ZELDA ").name == "Zelda"
    with pytest.raises(GlossaryError, match="Já existe um glossário chamado “zelda”"):
        store.create(Glossary("zelda"))


def test_save_replaces_the_glossary_with_the_same_name(store: GlossaryStore) -> None:
    store.save(Glossary("Jogo", (GlossaryEntry("A"),)))
    store.save(Glossary("jogo", (GlossaryEntry("B"),)))
    assert store.load_all() == [Glossary("jogo", (GlossaryEntry("B"),))]


def test_unknown_glossary_lists_the_existing_ones(store: GlossaryStore) -> None:
    with pytest.raises(GlossaryError, match="“X” não encontrado. Existentes: nenhum"):
        store.get("X")
    store.save(Glossary("Zelda"))
    with pytest.raises(GlossaryError, match="Existentes: “Zelda”"):
        store.get("X")


def test_rename(store: GlossaryStore) -> None:
    store.save(WITCHER)
    store.save(Glossary("Zelda"))
    assert store.rename(WITCHER.name, " Witcher ").entries == WITCHER.entries
    assert [item.name for item in store.load_all()] == ["Witcher", "Zelda"]
    assert store.rename("witcher", "WITCHER").name == "WITCHER"  # só as maiúsculas
    with pytest.raises(GlossaryError, match="Já existe"):
        store.rename("WITCHER", "zelda")
    with pytest.raises(InvalidDataError):
        store.rename("WITCHER", "  ")


def test_delete(store: GlossaryStore) -> None:
    store.save(WITCHER)
    store.delete(WITCHER.name)
    store.delete(WITCHER.name)  # já apagado: nada a fazer
    assert store.load_all() == []


def test_different_names_with_the_same_file_name(store: GlossaryStore) -> None:
    store.save(Glossary("Jogo: 1"))
    store.save(Glossary("Jogo? 1"))
    assert {item.name for item in store.load_all()} == {"Jogo: 1", "Jogo? 1"}
    assert files(store) == {"Jogo 1.json", "Jogo 1 (2).json"}


@pytest.mark.parametrize(
    ("name", "expected"),
    [("CON", "glossario CON"), ("???", "glossario"), ("Jogo.", "Jogo"), ("a/b\\c", "a b c")],
)
def test_filename_for(name: str, expected: str) -> None:
    assert filename_for(name) == expected


def test_name_too_long(store: GlossaryStore) -> None:
    with pytest.raises(GlossaryError, match="60 caracteres"):
        store.save(Glossary("x" * (config.GLOSSARY_NAME_MAX_CHARS + 1)))


def test_unused_name() -> None:
    assert unused_name("Jogo", ["Outro"]) == "Jogo"
    assert unused_name("Jogo", ["jogo", "Jogo (2)"]) == "Jogo (3)"
    long = "x" * config.GLOSSARY_NAME_MAX_CHARS
    assert len(unused_name(long, [long])) == config.GLOSSARY_NAME_MAX_CHARS


# --- Arquivos com problemas ------------------------------------------------------------


@pytest.mark.parametrize("content", [b"{", b"[]", b'{"nome": "x"}', b"\xff\xfe\x00", b""])
def test_corrupted_file_is_backed_up_and_the_others_are_read(
    store: GlossaryStore, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    store.save(WITCHER)
    (store.folder / "ruim.json").write_bytes(content)
    with caplog.at_level(logging.WARNING):
        assert store.load_all() == [WITCHER]
    assert (store.folder / "ruim.json.bak").read_bytes() == content
    assert "corrompido" in caplog.text


def test_invalid_entries_are_ignored_one_by_one(store: GlossaryStore) -> None:
    store.folder.mkdir()
    entries = [
        {"termo": " Geralt ", "variacoes": ["Gerald", " ", "Geralt", "Gerald"], "traducao": " "},
        {"termo": ""},
        {"termo": 5},
        "texto",
        {"termo": "Ciri", "variacoes": "Siri"},
        {"termo": "Triss"},
        {"termo": "Geralt", "variacoes": ["Garret"], "traducao": "Geraldo"},
    ]
    data = {"nome": "Jogo", "termos": entries}
    (store.folder / "a.json").write_text(json.dumps(data), encoding="utf-8-sig")
    assert store.get("Jogo").entries == (
        GlossaryEntry("Geralt", ("Gerald", "Garret"), "Geraldo"),
        GlossaryEntry("Triss"),
    )


def test_file_without_a_name_uses_the_file_name(store: GlossaryStore) -> None:
    store.folder.mkdir()
    for file in ("a.json", "Jogo.json"):
        data: dict[str, object] = {"nome": "Jogo" if file == "a.json" else None, "termos": []}
        (store.folder / file).write_text(json.dumps(data), encoding="utf-8")
    assert [item.name for item in store.load_all()] == ["Jogo", "Jogo (2)"]


def test_disk_failure_becomes_a_project_error(
    store: GlossaryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path: Path, data: bytes) -> None:
        raise OSError("disco cheio")

    monkeypatch.setattr("separador.glossaries.store.write_atomically", fail)
    with pytest.raises(GlossaryError, match="Não foi possível salvar") as error:
        store.save(WITCHER)
    assert "disco cheio" in str(error.value.detail)
