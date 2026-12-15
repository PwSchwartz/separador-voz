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
from separador.models import AiModel, DownloadCallback, ModelStatus, Precision
from separador.steps.download_models import run_download_models


@dataclass(frozen=True, slots=True)
class ModelsOverview:
    """Situação de todos os modelos, o espaço que ocupam e a pasta deles."""

    statuses: tuple[ModelStatus, ...]
    disk_bytes: int
    folder: Path

    def missing_for(self, precision: Precision) -> tuple[AiModel, ...]:
        """O que falta baixar para processar nesta precisão (o Demucs serve a todas)."""
        return missing_models(self.statuses, required_engines(), precision)


def required_engines(
    separator: str = config.DEFAULT_SEPARATOR,
    transcriber: str = config.DEFAULT_TRANSCRIBER,
    subtitles: bool = True,
) -> tuple[str, ...]:
    """Motores que vão rodar: a separação sempre, a transcrição só com legenda."""
    return (separator, transcriber) if subtitles else (separator,)


def missing_models(
    statuses: Iterable[ModelStatus], engines: Sequence[str], precision: Precision
) -> tuple[AiModel, ...]:
    """Modelos que estes motores usam nesta precisão e ainda não estão no disco."""
    return tuple(
        status.model
        for status in statuses
        if not status.installed
        and status.model.engine in engines
        and status.model.precision in (None, precision)
    )


def model_usage(model: AiModel) -> str:
    """Para que o modelo serve, em português."""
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
        self, precision: Precision, on_progress: DownloadCallback, cancel: CancelToken
    ) -> tuple[AiModel, ...]:
        """Baixa o que falta para processar nesta precisão; devolve o que foi baixado."""
        missing = missing_models(self._store.status(), required_engines(), precision)
        run_download_models(self._store, missing, on_progress, cancel)
        return missing

    def delete_all(self) -> None:
        self._store.delete_all()
