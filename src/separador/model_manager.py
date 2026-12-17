"""Modelos de IA fora de um trabalho: listar, baixar antes da hora e apagar.

Usado pela interface gráfica ("Modelos…") e pela CLI (`separador modelos`). Fica no nível
do pipeline, com o qual divide a escolha dos modelos de cada trabalho.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from separador import config
from separador.cancellation import CancelToken
from separador.engines.base import ModelStore
from separador.engines.defaults import create_model_store
from separador.formatting import BYTES_PER_MB, format_bytes
from separador.models import (
    AiModel,
    DownloadCallback,
    ModelStatus,
    Precision,
    TranslationQuality,
)
from separador.steps.download_models import run_download_models


@dataclass(frozen=True, slots=True)
class ModelsOverview:
    """Situação de todos os modelos, o espaço que ocupam e a pasta deles."""

    statuses: tuple[ModelStatus, ...]
    disk_bytes: int
    folder: Path

    def missing_for(
        self,
        precision: Precision | None,
        translation: TranslationQuality | None = None,
        speakers: bool = False,
    ) -> tuple[AiModel, ...]:
        """O que falta baixar para processar nesta precisão (o Demucs serve a todas).

        `translation` acrescenta o modelo de tradução, e `speakers`, os das falas por pessoa;
        `precision` None olha só para eles.
        """
        engines = model_engines(precision, translation, speakers)
        return missing_models(self.statuses, engines, precision, translation)


def required_engines(
    separator: str = config.DEFAULT_SEPARATOR,
    transcriber: str = config.DEFAULT_TRANSCRIBER,
    subtitles: bool = True,
    translator: str | None = None,
    diarizer: str | None = None,
) -> tuple[str, ...]:
    """Motores que vão rodar: a separação sempre, a transcrição só com legenda.

    `translator` é o motor de tradução, ou None se a legenda não será traduzida; `diarizer`, o
    das falas por pessoa, ou None se elas não serão separadas.
    """
    optional = (transcriber if subtitles else None, translator, diarizer)
    return (separator, *(engine for engine in optional if engine is not None))


def model_engines(
    precision: Precision | None, translation: TranslationQuality | None, speakers: bool = False
) -> tuple[str, ...]:
    """Motores padrão de um trabalho nesta precisão; sem precisão, só os opcionais pedidos."""
    translator = config.DEFAULT_TRANSLATOR if translation is not None else None
    diarizer = config.DEFAULT_DIARIZER if speakers else None
    if precision is not None:
        return required_engines(translator=translator, diarizer=diarizer)
    return tuple(engine for engine in (translator, diarizer) if engine is not None)


def missing_models(
    statuses: Iterable[ModelStatus],
    engines: Sequence[str],
    precision: Precision | None,
    translation: TranslationQuality | None = None,
) -> tuple[AiModel, ...]:
    """Modelos que estes motores usam com estas escolhas e ainda não estão no disco."""
    return tuple(
        status.model
        for status in statuses
        if not status.installed
        and status.model.engine in engines
        and status.model.precision in (None, precision)
        and status.model.translation in (None, translation)
    )


def speaker_models_bytes() -> int:
    """Tamanho do download das falas por pessoa."""
    return config.NEMOTRON_PIN.size + config.CAMPPLUS_PIN.size


def model_usage(model: AiModel) -> str:
    """Para que o modelo serve, em português."""
    if model.translation is not None:
        required = config.TRANSLATION_MIN_VRAM_GB[model.translation]
        natural = model.translation is TranslationQuality.NATURAL
        usage = f"Tradução {config.TRANSLATION_QUALITY_LABELS[model.translation]} das legendas"
        return f"{usage} (exige GPU com ≥ {required:.0f} GB)" if natural else usage
    if model.engine == config.DEFAULT_DIARIZER:
        return "Falas separadas por pessoa"
    if model.precision is None:
        return "Separação da voz (todas as precisões)"
    return f"Transcrição na precisão {config.PRECISION_LABELS[model.precision]}"


def status_text(status: ModelStatus) -> str:
    """Situação do modelo, em português."""
    if status.installed:
        return f"Baixado ({format_bytes(status.disk_bytes)})"
    size = format_bytes(status.model.size_mb * BYTES_PER_MB)
    if status.disk_bytes >= BYTES_PER_MB:
        return f"Incompleto ({format_bytes(status.disk_bytes)} de {size})"
    return f"Não baixado ({size})"


class ModelManager:
    """Lista, baixa e apaga os modelos; as chamadas demoram, use fora da thread da janela."""

    def __init__(self, store: ModelStore | None = None) -> None:
        self._store = store or create_model_store()

    def overview(self) -> ModelsOverview:
        return ModelsOverview(self._store.status(), self._store.disk_usage(), config.MODELS_DIR)

    def download(
        self,
        precision: Precision | None,
        on_progress: DownloadCallback,
        cancel: CancelToken,
        translation: TranslationQuality | None = None,
        speakers: bool = False,
    ) -> tuple[AiModel, ...]:
        """Baixa o que falta para processar nesta precisão; devolve o que foi baixado.

        `translation` acrescenta o modelo de tradução, e `speakers`, os das falas por pessoa;
        `precision` None baixa só eles.
        """
        missing = self.overview().missing_for(precision, translation, speakers)
        run_download_models(self._store, missing, on_progress, cancel)
        return missing

    def delete_all(self) -> None:
        self._store.delete_all()
