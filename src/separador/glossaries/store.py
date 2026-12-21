"""Glossários do usuário, um arquivo JSON para cada um, em app_data_dir()/glossarios/.

Como nas preferências, a leitura nunca impede o app de abrir: um arquivo corrompido vira
.bak e some da lista, e um termo inválido é ignorado sozinho, com aviso no log. O nome do
glossário fica dentro do arquivo, porque pode ter caracteres que o Windows não aceita em
nomes de arquivo ("The Witcher 3: Wild Hunt").
"""

import json
import logging
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from separador import config
from separador.errors import GlossaryError, InvalidDataError
from separador.models import Glossary, GlossaryEntry
from separador.safe_files import back_up_corrupted, write_atomically

logger = logging.getLogger(__name__)

_FILE_SUFFIX = ".json"
_FORBIDDEN_IN_FILENAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RESERVED_FILENAMES = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)", re.IGNORECASE)


def name_key(name: str) -> str:
    """Forma de comparar nomes: sem diferenciar maiúsculas nem como o acento foi gravado."""
    return unicodedata.normalize("NFC", name).strip().casefold()


class GlossaryStore:
    """Lê e grava os glossários; `folder` None usa a pasta de dados do aplicativo."""

    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder

    @property
    def folder(self) -> Path:
        return self._folder or config.app_data_dir() / config.GLOSSARIES_DIRNAME

    def load_all(self) -> list[Glossary]:
        """Todos os glossários, em ordem alfabética."""
        return sorted(self._read_all().values(), key=lambda glossary: name_key(glossary.name))

    def find(self, name: str) -> Glossary | None:
        """O glossário com este nome, ou None."""
        for glossary in self._read_all().values():
            if name_key(glossary.name) == name_key(name):
                return glossary
        return None

    def get(self, name: str) -> Glossary:
        """O glossário com este nome; lança GlossaryError, com os que existem, se não houver."""
        glossary = self.find(name)
        if glossary is None:
            names = ", ".join(f"“{item.name}”" for item in self.load_all()) or "nenhum"
            raise GlossaryError(f"Glossário “{name}” não encontrado. Existentes: {names}.")
        return glossary

    def save(self, glossary: Glossary) -> None:
        """Grava; um glossário com o mesmo nome é substituído."""
        self._write(self._path_of(glossary.name) or self._free_path(glossary.name), glossary)

    def create(self, glossary: Glossary) -> None:
        """Grava um glossário novo; lança GlossaryError se o nome já existir."""
        self._require_free(glossary.name)
        self.save(glossary)

    def rename(self, name: str, new_name: str) -> Glossary:
        """Muda o nome; lança GlossaryError se outro glossário já tiver o nome novo."""
        glossary = self.get(name)
        path = self._path_of(name)
        renamed = Glossary(new_name.strip(), glossary.entries)
        if name_key(name) != name_key(new_name):
            self._require_free(new_name)
        # O arquivo continua o mesmo: o nome que vale é o de dentro.
        self._write(path or self._free_path(new_name), renamed)
        return renamed

    def delete(self, name: str) -> None:
        path = self._path_of(name)
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            raise GlossaryError(
                f"Não foi possível apagar o glossário “{name}”.", _describe(error)
            ) from error

    # --- Arquivos ----------------------------------------------------------------------

    def _read_all(self) -> dict[Path, Glossary]:
        try:
            paths = sorted(self.folder.glob(f"*{_FILE_SUFFIX}"))
        except OSError as error:
            logger.warning("Não foi possível listar os glossários: %s", error)
            return {}
        found: dict[Path, Glossary] = {}
        for path in paths:
            glossary = read_glossary(path)
            if glossary is not None:
                taken = [item.name for item in found.values()]
                found[path] = Glossary(unused_name(glossary.name, taken), glossary.entries)
        return found

    def _path_of(self, name: str) -> Path | None:
        for path, glossary in self._read_all().items():
            if name_key(glossary.name) == name_key(name):
                return path
        return None

    def _free_path(self, name: str) -> Path:
        stem = filename_for(name)
        path = self.folder / f"{stem}{_FILE_SUFFIX}"
        number = 2
        while path.exists():
            path = self.folder / f"{stem} ({number}){_FILE_SUFFIX}"
            number += 1
        return path

    def _require_free(self, name: str) -> None:
        if self.find(name) is not None:
            raise GlossaryError(f"Já existe um glossário chamado “{name.strip()}”.")

    def _write(self, path: Path, glossary: Glossary) -> None:
        if len(glossary.name) > config.GLOSSARY_NAME_MAX_CHARS:
            limit = config.GLOSSARY_NAME_MAX_CHARS
            raise GlossaryError(f"O nome do glossário passa de {limit} caracteres.")
        text = json.dumps(glossary_to_dict(glossary), ensure_ascii=False, indent=2) + "\n"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomically(path, text.encode("utf-8"))
        except OSError as error:
            raise GlossaryError(
                f"Não foi possível salvar o glossário “{glossary.name}”.", _describe(error)
            ) from error


def filename_for(name: str) -> str:
    """Nome de arquivo aceito pelo Windows, sem a extensão."""
    stem = _FORBIDDEN_IN_FILENAMES.sub(" ", name)
    stem = " ".join(stem.split())[: config.GLOSSARY_NAME_MAX_CHARS].strip(" .")
    if not stem or _RESERVED_FILENAMES.fullmatch(stem.split(".")[0]):
        return f"glossario {stem}".strip()
    return stem


def unused_name(name: str, taken: Iterable[str]) -> str:
    """O nome ou, se já estiver em uso, ele com um número: "Jogo (2)"."""
    keys = {name_key(item) for item in taken}
    candidate, number = name, 2
    while name_key(candidate) in keys:
        ending = f" ({number})"
        candidate = name[: config.GLOSSARY_NAME_MAX_CHARS - len(ending)].rstrip() + ending
        number += 1
    return candidate


def _describe(error: OSError) -> str:
    return f"{type(error).__name__}: {error}"


# --- Leitura de um arquivo -----------------------------------------------------------------


def read_glossary(path: Path) -> Glossary | None:
    """Lê um arquivo; None (com aviso no log) se não der para aproveitar."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        logger.warning("Não foi possível ler o glossário %s: %s", path, error)
        return None
    try:  # UnicodeDecodeError e JSONDecodeError são ValueError
        data = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("termos"), list):
            raise ValueError("o conteúdo não é um glossário")
    except ValueError as error:
        logger.warning("Glossário corrompido em %s (%s).", path, error)
        back_up_corrupted(path)
        return None
    return glossary_from_dict(data, path.stem, path.name)


def glossary_from_dict(data: dict[str, Any], fallback_name: str, source: str) -> Glossary | None:
    """O glossário de um objeto JSON já lido; termos inválidos ficam de fora, com aviso.

    `source` diz no log de onde ele veio.
    """
    entries = merged_entries(_entries_from(data["termos"], source))
    for name in (data.get("nome"), fallback_name):
        try:
            return Glossary(_text(name), entries)
        except (TypeError, InvalidDataError) as error:
            logger.warning("Glossário %s: nome inválido (%s); usando o do arquivo.", source, error)
    return None


def _entries_from(items: Sequence[object], source: str) -> list[GlossaryEntry]:
    entries: list[GlossaryEntry] = []
    for item in items:
        try:
            entries.append(_entry_from(item))
        except (TypeError, InvalidDataError) as error:
            logger.warning("Glossário %s: termo ignorado (%r: %s).", source, item, error)
    return entries


def _entry_from(item: object) -> GlossaryEntry:
    if not isinstance(item, dict):
        raise TypeError("esperava um objeto com termo, variacoes e traducao")
    variants = item.get("variacoes") or []
    if not isinstance(variants, list):
        raise TypeError("esperava uma lista de variações")
    translation = item.get("traducao")
    return GlossaryEntry(
        _text(item.get("termo")),
        tuple(_text(variant) for variant in variants),
        None if translation is None else _text(translation),
    )


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("esperava um texto")
    return value


def merged_entries(entries: Iterable[GlossaryEntry]) -> tuple[GlossaryEntry, ...]:
    """Junta os termos repetidos: todas as variações e a primeira tradução preenchida."""
    merged: dict[str, GlossaryEntry] = {}
    for entry in entries:
        previous = merged.get(entry.term)
        if previous is not None:
            entry = GlossaryEntry(
                entry.term,
                (*previous.variants, *entry.variants),
                previous.translation or entry.translation,
            )
        merged[entry.term] = entry
    return tuple(merged.values())


def glossary_to_dict(glossary: Glossary) -> dict[str, Any]:
    """Objeto JSON do glossário."""
    return {
        "versao": config.GLOSSARY_SCHEMA_VERSION,
        "nome": glossary.name,
        "termos": [
            {
                "termo": entry.term,
                "variacoes": list(entry.variants),
                "traducao": entry.translation,
            }
            for entry in glossary.entries
        ],
    }
