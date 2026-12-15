"""Etapa de download: traz da internet os modelos de IA que faltam no disco."""

from collections.abc import Sequence

from separador.cancellation import CancelToken
from separador.engines.base import ModelStore
from separador.formatting import format_bytes
from separador.models import AiModel, DownloadCallback, DownloadProgress


def run_download_models(
    store: ModelStore,
    models: Sequence[AiModel],
    on_progress: DownloadCallback,
    cancel: CancelToken,
) -> None:
    """Verifica a conexão (em poucos segundos) e baixa os modelos, um de cada vez.

    Cada modelo pesa no progresso conforme o tamanho aproximado dele.
    """
    if not models:
        return
    cancel.raise_if_cancelled()
    store.check_connection(models[0], cancel)
    all_mb = sum(model.size_mb for model in models)
    done_mb = 0
    for model in models:

        def report(received: int, total: int, model: AiModel = model, done: int = done_mb) -> None:
            fraction = min((done + model.size_mb * received / total) / all_mb, 1.0)
            on_progress(DownloadProgress(model, received, total, fraction))

        store.download(model, report, cancel)
        done_mb += model.size_mb


def download_message(progress: DownloadProgress) -> str:
    """Por exemplo: "Baixando o modelo Whisper medium: 45% (680 MB de 1,5 GB)"."""
    percent = progress.received_bytes * 100 // progress.total_bytes
    received = format_bytes(progress.received_bytes)
    total = format_bytes(progress.total_bytes)
    return f"Baixando o modelo {progress.model.name}: {percent}% ({received} de {total})"
