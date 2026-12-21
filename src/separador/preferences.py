"""Preferências do usuário da interface gráfica, gravadas em JSON (sem Qt).

O arquivo fica em app_data_dir()/preferencias.json. A leitura nunca impede o app
de abrir: arquivo ausente, corrompido ou com valores inválidos volta aos padrões,
com aviso no log. O vídeo escolhido e a faixa de áudio não são salvos, porque
dependem de cada vídeo. A CLI não usa as preferências.
"""

import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

from separador import config
from separador.errors import InvalidDataError, PreferencesError
from separador.models import (
    Device,
    OutputSelection,
    Precision,
    SubtitleRules,
    TranslationQuality,
)
from separador.safe_files import back_up_corrupted, write_atomically

logger = logging.getLogger(__name__)

T = TypeVar("T")
E = TypeVar("E", bound=StrEnum)
RawPreferences = dict[str, Any]  # o objeto JSON lido do arquivo, antes da validação
Migration = Callable[[RawPreferences], RawPreferences]

_DEFAULT_RULES = SubtitleRules()


class OutputMode(StrEnum):
    """Onde gravar os arquivos: na pasta de cada vídeo ou numa pasta fixa."""

    VIDEO_FOLDER = "pasta_do_video"
    FIXED_FOLDER = "pasta_fixa"


@dataclass(frozen=True, slots=True)
class UserPreferences:
    """Escolhas da tela que valem para os próximos vídeos."""

    precision: Precision = Precision.BALANCED
    device: Device = Device.AUTO
    source_language: str | None = None  # None = detectar automaticamente
    target_language: str | None = None  # None = não traduzir
    translation_quality: TranslationQuality = TranslationQuality.STANDARD
    glossary: str | None = None  # nome do glossário; None = nenhum
    split_speakers: bool = False  # separar as falas da legenda por pessoa
    outputs: OutputSelection = field(default_factory=OutputSelection)
    max_chars_per_line: int = _DEFAULT_RULES.max_chars_per_line
    max_lines: int = _DEFAULT_RULES.max_lines
    output_mode: OutputMode = OutputMode.VIDEO_FOLDER
    fixed_output_dir: Path | None = None
    last_open_dir: Path | None = None  # pasta do último "Escolher arquivo"
    window_geometry: str | None = None  # texto opaco: só a interface sabe interpretar
    check_updates: bool = True  # procurar versão nova ao abrir (no máximo uma vez por dia)
    last_update_check: datetime | None = None  # com fuso horário
    ignored_version: str | None = None  # versão nova que o usuário pediu para não avisar
    schema_version: int = config.PREFERENCES_SCHEMA_VERSION


def preferences_path() -> Path:
    return config.app_data_dir() / config.PREFERENCES_FILENAME


# --- Leitura ------------------------------------------------------------------------------


def load_preferences(path: Path | None = None) -> UserPreferences:
    """Lê as preferências; qualquer problema volta aos padrões (com aviso no log)."""
    path = path or preferences_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return UserPreferences()
    except OSError as error:
        logger.warning("Não foi possível ler as preferências em %s: %s", path, error)
        return UserPreferences()
    try:  # UnicodeDecodeError e JSONDecodeError são ValueError
        data = json.loads(raw.decode(config.PREFERENCES_READ_ENCODING))
        if not isinstance(data, dict):
            raise ValueError("o conteúdo não é um objeto JSON")
    except ValueError as error:
        logger.warning("Preferências corrompidas em %s (%s); usando os padrões.", path, error)
        back_up_corrupted(path)
        return UserPreferences()
    return preferences_from_dict(migrate(data))


def migrate(
    data: RawPreferences,
    migrations: Mapping[int, Migration] | None = None,
    target: int = config.PREFERENCES_SCHEMA_VERSION,
) -> RawPreferences:
    """Atualiza um arquivo de versão antiga, aplicando as migrações em sequência.

    `migrations[n]` converte da versão n para n+1. Sem schema_version (ou com valor
    inválido), o arquivo é tratado como versão 1. Uma versão mais nova que a deste
    programa é lida como está: os campos conhecidos são aproveitados.
    """
    steps = MIGRATIONS if migrations is None else migrations
    version = _schema_version(data)
    if version > target:
        logger.warning(
            "Preferências da versão %s, mais nova que a deste programa (%s).", version, target
        )
        return data
    while version < target:
        if version not in steps:
            logger.warning("Preferências da versão %s sem migração; usando os padrões.", version)
            return {}
        data = steps[version](data)
        version += 1
    return {**data, "schema_version": target}


def _schema_version(data: RawPreferences) -> int:
    version = data.get("schema_version")
    return (
        version
        if isinstance(version, int) and not isinstance(version, bool) and version >= 1
        else 1
    )


def _from_v1(data: RawPreferences) -> RawPreferences:
    """Versão 1 → 2 (passo 3.4): o aviso de versão nova, ligado e sem verificação feita."""
    return {"check_updates": True, "last_update_check": None, "ignored_version": None, **data}


# Migrações do formato: versão n → n+1. Ao mudar o formato, acrescente a da versão atual e
# aumente PREFERENCES_SCHEMA_VERSION.
MIGRATIONS: dict[int, Migration] = {1: _from_v1}


def preferences_from_dict(data: Mapping[str, Any]) -> UserPreferences:
    """Monta as preferências campo a campo; um campo inválido volta ao padrão sozinho.

    Chaves desconhecidas são ignoradas.
    """
    defaults = UserPreferences()
    reader = _FieldReader(data)
    output_mode = reader.read("output_mode", _enum(OutputMode), defaults.output_mode)
    fixed_output_dir = reader.read("fixed_output_dir", _optional(_path), None)
    if output_mode is OutputMode.FIXED_FOLDER and fixed_output_dir is None:
        logger.warning("Preferências: pasta fixa sem caminho; usando a pasta do vídeo.")
        output_mode = OutputMode.VIDEO_FOLDER
    return UserPreferences(
        precision=reader.read("precision", _enum(Precision), defaults.precision),
        device=reader.read("device", _enum(Device), defaults.device),
        source_language=reader.read("source_language", _optional(_language), None),
        target_language=reader.read("target_language", _optional(_language), None),
        translation_quality=reader.read(
            "translation_quality", _enum(TranslationQuality), defaults.translation_quality
        ),
        glossary=reader.read("glossary", _optional(_text), None),
        split_speakers=reader.read("split_speakers", _bool, defaults.split_speakers),
        outputs=reader.read("outputs", _outputs, defaults.outputs),
        max_chars_per_line=reader.read(
            "max_chars_per_line", _max_chars_per_line, defaults.max_chars_per_line
        ),
        max_lines=reader.read("max_lines", _max_lines, defaults.max_lines),
        output_mode=output_mode,
        fixed_output_dir=fixed_output_dir,
        last_open_dir=reader.read("last_open_dir", _optional(_path), None),
        window_geometry=reader.read("window_geometry", _optional(_text), None),
        check_updates=reader.read("check_updates", _bool, defaults.check_updates),
        last_update_check=reader.read("last_update_check", _optional(_moment), None),
        ignored_version=reader.read("ignored_version", _optional(_version), None),
    )


class _FieldReader:
    """Lê um campo com seu conversor; se o valor for inválido, avisa e devolve o padrão."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = data

    def read(self, name: str, parse: Callable[[object], T], default: T) -> T:
        if name not in self._data:
            return default
        value = self._data[name]
        try:
            return parse(value)
        except (TypeError, ValueError, InvalidDataError) as error:
            logger.warning(
                "Preferências: valor inválido em %s (%r: %s); usando o padrão.", name, value, error
            )
            return default


# --- Conversores de campo (lançam TypeError ou ValueError com valor inválido) -------------


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _enum(kind: type[E]) -> Callable[[object], E]:
    def parse(value: object) -> E:
        if not isinstance(value, str):
            raise TypeError("esperava um texto")
        return kind(value)  # ValueError se o valor não existir

    return parse


def _optional(parse: Callable[[object], T]) -> Callable[[object], T | None]:
    def parse_optional(value: object) -> T | None:
        return None if value is None else parse(value)

    return parse_optional


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("esperava um texto")
    return value


def _path(value: object) -> Path:
    if not _text(value).strip():
        raise ValueError("caminho vazio")
    return Path(_text(value))


def _language(value: object) -> str:
    if _text(value) not in config.SPOKEN_LANGUAGES:
        raise ValueError("idioma não oferecido na interface")
    return _text(value)


def _moment(value: object) -> datetime:
    moment = datetime.fromisoformat(_text(value))
    if moment.tzinfo is None:
        raise ValueError("data sem fuso horário")
    return moment


def _version(value: object) -> str:
    if not re.fullmatch(r"\d+(\.\d+)*", _text(value)):
        raise ValueError("número de versão inválido")
    return _text(value)


def _bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("esperava true ou false")
    return value


def _outputs(value: object) -> OutputSelection:
    if not isinstance(value, dict):
        raise TypeError("esperava um objeto com voice, background e subtitles")
    defaults = OutputSelection()
    return OutputSelection(  # InvalidDataError se nenhuma saída estiver marcada
        voice=_bool(value.get("voice", defaults.voice)),
        background=_bool(value.get("background", defaults.background)),
        subtitles=_bool(value.get("subtitles", defaults.subtitles)),
    )


def _int_in_range(value: object, limits: tuple[int, int]) -> int:
    if not _is_int(value):
        raise TypeError("esperava um número inteiro")
    assert isinstance(value, int)
    low, high = limits
    if not low <= value <= high:
        raise ValueError(f"fora do intervalo de {low} a {high}")
    return value


def _max_chars_per_line(value: object) -> int:
    number = _int_in_range(value, config.GUI_MAX_CHARS_RANGE)
    SubtitleRules(max_chars_per_line=number)  # as mesmas validações das regras
    return number


def _max_lines(value: object) -> int:
    number = _int_in_range(value, config.GUI_MAX_LINES_RANGE)
    SubtitleRules(max_lines=number)
    return number


# --- Gravação -----------------------------------------------------------------------------


def preferences_to_dict(prefs: UserPreferences) -> RawPreferences:
    """Objeto JSON das preferências (caminhos como texto, enums pelo valor)."""
    return {
        "schema_version": prefs.schema_version,
        "precision": prefs.precision.value,
        "device": prefs.device.value,
        "source_language": prefs.source_language,
        "target_language": prefs.target_language,
        "translation_quality": prefs.translation_quality.value,
        "glossary": prefs.glossary,
        "split_speakers": prefs.split_speakers,
        "outputs": {
            "voice": prefs.outputs.voice,
            "background": prefs.outputs.background,
            "subtitles": prefs.outputs.subtitles,
        },
        "max_chars_per_line": prefs.max_chars_per_line,
        "max_lines": prefs.max_lines,
        "output_mode": prefs.output_mode.value,
        "fixed_output_dir": _path_text(prefs.fixed_output_dir),
        "last_open_dir": _path_text(prefs.last_open_dir),
        "window_geometry": prefs.window_geometry,
        "check_updates": prefs.check_updates,
        "last_update_check": (
            None if prefs.last_update_check is None else prefs.last_update_check.isoformat()
        ),
        "ignored_version": prefs.ignored_version,
    }


def _path_text(path: Path | None) -> str | None:
    return None if path is None else str(path)


def save_preferences(prefs: UserPreferences, path: Path | None = None) -> None:
    """Grava as preferências de forma atômica; lança PreferencesError se falhar."""
    path = path or preferences_path()
    text = json.dumps(preferences_to_dict(prefs), ensure_ascii=False, indent=2) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, text.encode(config.PREFERENCES_ENCODING))
    except OSError as error:
        raise PreferencesError(
            "Não foi possível salvar as preferências.", f"{type(error).__name__}: {error}"
        ) from error
