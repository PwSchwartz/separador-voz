"""Trabalho salvo: o que basta para refazer as legendas sem processar o áudio de novo.

Fica em `<pasta de saída>/.separador/trabalho.json`, pasta oculta que guarda também alguns
trechos da voz de cada pessoa (speaker_clips). A gravação é atômica. Na leitura, só a
transcrição é indispensável: uma opção inválida volta ao padrão, com aviso no log, e as
escolhas do painel de falantes que não servirem são esquecidas.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any, TypeVar

from separador import config
from separador.errors import InvalidDataError, SavedJobError
from separador.glossaries.store import glossary_from_dict, glossary_to_dict
from separador.models import (
    Device,
    Glossary,
    SavedJob,
    Segment,
    SpeakerChoices,
    SubtitleRules,
    Transcript,
    TranslationQuality,
    Word,
)
from separador.safe_files import write_atomically
from separador.workspace import hide

logger = logging.getLogger(__name__)

T = TypeVar("T")
RawJob = dict[str, Any]  # o objeto JSON lido do arquivo, antes da validação
Migration = Callable[[RawJob], RawJob]

# Conversões de um formato para o seguinte: MIGRATIONS[n] leva da versão n para n + 1.
MIGRATIONS: dict[int, Migration] = {}
OLDEST_VERSION = 1  # anterior a esta, não há como converter

MISSING = (
    "Não há um trabalho salvo em “{folder}”. Ele é gravado ao processar um vídeo com legenda; "
    "processe o vídeo de novo."
)
DAMAGED = "O trabalho salvo em “{folder}” está danificado. Processe o vídeo de novo."
TOO_OLD = (
    "O trabalho salvo em “{folder}” é de uma versão antiga do aplicativo e não pode ser "
    "aberto. Processe o vídeo de novo."
)
TOO_NEW = (
    "O trabalho salvo em “{folder}” foi gravado por uma versão mais nova do aplicativo. "
    "Atualize o aplicativo para abri-lo."
)
NOT_SAVED = "Não foi possível guardar o trabalho em “{folder}”."

_RULE_FIELDS = tuple(item.name for item in fields(SubtitleRules) if item.name != "language")


# --- Caminhos ------------------------------------------------------------------------------


def saved_job_dir(output_folder: Path) -> Path:
    """A pasta oculta do trabalho salvo dentro da pasta de saída do vídeo."""
    return output_folder / config.SAVED_JOB_DIRNAME


def saved_job_path(output_folder: Path) -> Path:
    return saved_job_dir(output_folder) / config.SAVED_JOB_FILENAME


def speaker_clip_path(output_folder: Path, speaker: int) -> Path:
    """Os trechos da voz de uma pessoa, para ouvir no painel."""
    return saved_job_dir(output_folder) / config.SPEAKER_CLIP_FILENAME.format(speaker)


def output_folder_of(path: Path) -> Path:
    """A pasta de saída a partir dela mesma, da pasta oculta ou do próprio trabalho.json."""
    if path.name == config.SAVED_JOB_FILENAME and path.is_file():
        path = path.parent
    return path.parent if path.name == config.SAVED_JOB_DIRNAME else path


def has_saved_job(output_folder: Path) -> bool:
    return saved_job_path(output_folder).is_file()


# --- Gravação ------------------------------------------------------------------------------


def save_job(output_folder: Path, job: SavedJob) -> Path:
    """Grava o trabalho (substituindo o anterior); lança SavedJobError se não der."""
    folder = saved_job_dir(output_folder)
    path = saved_job_path(output_folder)
    data = json.dumps(job_to_dict(job), ensure_ascii=False, separators=(",", ":"))
    try:
        created = not folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        if created:
            hide(folder)
        write_atomically(path, data.encode("utf-8"))
    except OSError as error:
        raise SavedJobError(
            NOT_SAVED.format(folder=output_folder), f"{type(error).__name__}: {error}"
        ) from error
    logger.info("Trabalho salvo em %s.", path)
    return path


def job_to_dict(job: SavedJob) -> RawJob:
    """Objeto JSON do trabalho."""
    rules = job.rules
    return {
        "versao": config.SAVED_JOB_FORMAT_VERSION,
        "aplicativo": config.APP_VERSION,
        "video": job.video_name,
        "idioma": job.transcript.language,
        "regras": {name: getattr(rules, name) for name in _RULE_FIELDS},
        "traducao": _translation_to_dict(job),
        "dispositivo": job.device.value,
        "glossario": None if job.glossary is None else glossary_to_dict(job.glossary),
        "falantes": choices_to_dict(job.choices),
        "segmentos": [_segment_to_dict(segment) for segment in job.transcript.segments],
    }


def _translation_to_dict(job: SavedJob) -> dict[str, str] | None:
    if job.target_language is None:
        return None
    return {"idioma": job.target_language, "qualidade": job.translation_quality.value}


def choices_to_dict(choices: SpeakerChoices) -> RawJob:
    return {
        "juntadas": {str(speaker): kept for speaker, kept in sorted(choices.merged.items())},
        "excluidas": sorted(choices.excluded),
        "nomes": {str(speaker): name for speaker, name in sorted(choices.names.items())},
        "mostrar_nomes": choices.show_names,
    }


def _segment_to_dict(segment: Segment) -> RawJob:
    # Cada palavra numa lista curta, para o arquivo de um vídeo longo não ficar enorme.
    words = [
        [word.text, word.start, word.end, word.probability, word.speaker] for word in segment.words
    ]
    return {"texto": segment.text, "inicio": segment.start, "fim": segment.end, "palavras": words}


# --- Leitura -------------------------------------------------------------------------------


def load_job(output_folder: Path) -> SavedJob:
    """Lê o trabalho salvo da pasta de saída; lança SavedJobError, explicando, se não der."""
    path = saved_job_path(output_folder)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise SavedJobError(MISSING.format(folder=output_folder), str(path)) from error
    except OSError as error:
        raise SavedJobError(
            DAMAGED.format(folder=output_folder), f"{type(error).__name__}: {error}"
        ) from error
    try:  # UnicodeDecodeError e JSONDecodeError são ValueError
        data = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("o conteúdo não é um objeto JSON")
    except ValueError as error:
        raise SavedJobError(DAMAGED.format(folder=output_folder), f"{path}: {error}") from error
    return job_from_dict(data, output_folder)


def job_from_dict(data: RawJob, output_folder: Path) -> SavedJob:
    """O trabalho de um objeto JSON já lido; `output_folder` só aparece nas mensagens."""
    data = _migrated(data, output_folder)
    try:
        transcript = _transcript_from(data)
    except (KeyError, TypeError, ValueError, InvalidDataError) as error:
        raise SavedJobError(
            DAMAGED.format(folder=output_folder), f"{type(error).__name__}: {error}"
        ) from error
    target, quality = _translation_from(data.get("traducao"))
    return SavedJob(
        video_name=_optional(lambda: _text(data["video"]), "", "vídeo"),
        transcript=transcript,
        rules=_optional(lambda: _rules_from(data["regras"]), SubtitleRules(), "regras"),
        target_language=target,
        translation_quality=quality,
        device=_optional(lambda: Device(data["dispositivo"]), Device.AUTO, "dispositivo"),
        glossary=_optional(lambda: _glossary_from(data["glossario"]), None, "glossário"),
        choices=_optional(lambda: choices_from(data["falantes"]), SpeakerChoices(), "falantes"),
    )


def _migrated(data: RawJob, output_folder: Path) -> RawJob:
    version = data.get("versao")
    if not isinstance(version, int) or isinstance(version, bool) or version < OLDEST_VERSION:
        raise SavedJobError(TOO_OLD.format(folder=output_folder), f"versão {version!r}")
    if version > config.SAVED_JOB_FORMAT_VERSION:
        raise SavedJobError(TOO_NEW.format(folder=output_folder), f"versão {version}")
    while version < config.SAVED_JOB_FORMAT_VERSION:
        data = {**MIGRATIONS[version](data), "versao": version + 1}
        version += 1
    return data


def _optional(read: Callable[[], T], default: T, what: str) -> T:
    """O valor lido ou, se ele faltar ou for inválido, o padrão, com aviso no log."""
    try:
        return read()
    except (KeyError, TypeError, ValueError, InvalidDataError) as error:
        logger.warning("Trabalho salvo: %s inválido (%s); usando o padrão.", what, error)
        return default


def _transcript_from(data: RawJob) -> Transcript:
    segments = data["segmentos"]
    if not isinstance(segments, list):
        raise TypeError("esperava a lista de segmentos")
    return Transcript(_text(data["idioma"]), tuple(_segment_from(item) for item in segments))


def _segment_from(item: Mapping[str, Any]) -> Segment:
    words = tuple(_word_from(word) for word in item["palavras"])
    return Segment(_text(item["texto"]), _number(item["inicio"]), _number(item["fim"]), words)


def _word_from(item: Any) -> Word:
    text, start, end, probability, speaker = item
    if speaker is not None and (not isinstance(speaker, int) or isinstance(speaker, bool)):
        raise TypeError(f"pessoa inválida: {speaker!r}")
    return Word(_text(text), _number(start), _number(end), _number(probability), speaker)


def _rules_from(item: Mapping[str, Any]) -> SubtitleRules:
    defaults = SubtitleRules()
    values = {name: item.get(name, getattr(defaults, name)) for name in _RULE_FIELDS}
    for name, value in values.items():
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise TypeError(f"{name} deveria ser um número")
    return SubtitleRules(**values)


def _translation_from(item: Any) -> tuple[str | None, TranslationQuality]:
    if item is None:
        return None, TranslationQuality.STANDARD
    language = item.get("idioma") if isinstance(item, dict) else None
    if language not in config.SPOKEN_LANGUAGES:
        logger.warning(
            "Trabalho salvo: tradução inválida (%r); a legenda não será traduzida.", item
        )
        return None, TranslationQuality.STANDARD
    quality = _optional(
        lambda: TranslationQuality(item["qualidade"]), TranslationQuality.STANDARD, "qualidade"
    )
    return language, quality


def _glossary_from(item: Any) -> Glossary | None:
    if item is None:
        return None
    if not isinstance(item, dict) or not isinstance(item.get("termos"), list):
        raise TypeError("esperava um glossário")
    return glossary_from_dict(item, "glossário", config.SAVED_JOB_FILENAME)


def choices_from(item: Mapping[str, Any]) -> SpeakerChoices:
    """As escolhas do painel de falantes de um objeto JSON."""
    merged = {_speaker(key): _speaker(value) for key, value in item.get("juntadas", {}).items()}
    excluded = frozenset(_speaker(value) for value in item.get("excluidas", []))
    names = {_speaker(key): _text(value) for key, value in item.get("nomes", {}).items()}
    show = item.get("mostrar_nomes", False)
    if not isinstance(show, bool):
        raise TypeError("mostrar_nomes deveria ser verdadeiro ou falso")
    return SpeakerChoices(merged, excluded, names, show)


def _speaker(value: Any) -> int:
    number = int(value)  # as chaves de um objeto JSON são sempre textos
    if str(number) != str(value).strip():
        raise ValueError(f"pessoa inválida: {value!r}")
    return number


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("esperava um texto")
    return value


def _number(value: Any) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError("esperava um número")
    return float(value)
