"""Glossário em CSV, para montar a lista no Excel ou trocar com outras pessoas.

Três colunas: termo, variações (separadas por vírgula) e tradução. Na gravação, o separador
é o ponto e vírgula e o arquivo começa com a marca do UTF-8, que é como o Excel em português
abre as colunas e os acentos certos. Na leitura, vale também vírgula ou tabulação, e o
arquivo pode ser UTF-8, UTF-16 ("Texto Unicode" do Excel) ou o ANSI do Windows.
"""

import codecs
import csv
import io
import logging
import re
from pathlib import Path

from separador import config
from separador.errors import GlossaryError, InvalidDataError
from separador.glossaries.store import merged_entries
from separador.models import Glossary, GlossaryEntry
from separador.safe_files import write_atomically

logger = logging.getLogger(__name__)

_VARIANT_SEPARATORS = re.compile(r"[,;|\n]")
_DELIMITERS = ";,\t"
_SEPARATOR_HINT = re.compile(r"sep=(.)\r?\n?", re.IGNORECASE)  # linha que o Excel entende


def split_variants(text: str) -> tuple[str, ...]:
    """Variações escritas num campo só, separadas por vírgula."""
    return tuple(part.strip() for part in _VARIANT_SEPARATORS.split(text) if part.strip())


def join_variants(variants: tuple[str, ...]) -> str:
    return ", ".join(variants)


def read_csv(path: Path, name: str | None = None) -> Glossary:
    """Lê o arquivo; sem `name`, o glossário tem o nome dele. Lança GlossaryError."""
    try:
        text = _decode(path.read_bytes())
    except OSError as error:
        raise GlossaryError(
            f"Não foi possível ler “{path.name}”.", f"{type(error).__name__}: {error}"
        ) from error
    try:
        entries = merged_entries(_parse(text))
    except csv.Error as error:
        raise GlossaryError(f"“{path.name}” não é um CSV válido.", str(error)) from error
    if not entries:
        raise GlossaryError(
            f"“{path.name}” não tem nenhum termo. As colunas são: termo, variações e tradução."
        )
    return Glossary(name or path.stem[: config.GLOSSARY_NAME_MAX_CHARS], entries)


def write_csv(glossary: Glossary, path: Path) -> None:
    """Grava o glossário; lança GlossaryError se falhar."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(config.GLOSSARY_CSV_HEADER)
    for entry in glossary.entries:
        writer.writerow([entry.term, join_variants(entry.variants), entry.translation or ""])
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, buffer.getvalue().encode("utf-8-sig"))
    except OSError as error:
        raise GlossaryError(
            f"Não foi possível gravar “{path.name}”.", f"{type(error).__name__}: {error}"
        ) from error


def _decode(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _parse(text: str) -> list[GlossaryEntry]:
    hint = _SEPARATOR_HINT.match(text)
    if hint is not None:
        text = text[hint.end() :]
    delimiter = hint.group(1) if hint is not None else _delimiter_of(text)
    entries: list[GlossaryEntry] = []
    for number, row in enumerate(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)):
        cells = [cell.strip() for cell in row] + ["", "", ""]
        term, variants, translation = cells[:3]
        if number == 0 and term.casefold() in config.GLOSSARY_CSV_HEADER_NAMES:
            continue
        if not term:
            if any(cells):
                logger.warning("CSV: linha %d sem termo, ignorada.", number + 1)
            continue
        try:
            entries.append(GlossaryEntry(term, split_variants(variants), translation or None))
        except InvalidDataError as error:
            logger.warning("CSV: linha %d ignorada (%s).", number + 1, error)
    return entries


def _delimiter_of(text: str) -> str:
    """O separador que aparece mais, fora das aspas, na primeira linha preenchida."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    unquoted = re.sub(r'"[^"]*"', "", first)
    return max(_DELIMITERS, key=unquoted.count)
