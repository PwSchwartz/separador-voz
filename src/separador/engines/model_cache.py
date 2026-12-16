"""Pasta onde os motores guardam os modelos baixados do Hugging Face Hub."""

import logging
from pathlib import Path

from separador import config
from separador.errors import ModelDownloadError
from separador.models import ModelPin

logger = logging.getLogger(__name__)

OFFLINE_MESSAGE = (
    "Sem conexão para baixar o modelo {model}. "
    "Conecte-se à internet uma vez para concluir a instalação."
)

MISSING_MESSAGE = (
    "O modelo {model} não está completo no disco. Baixe-o de novo em Configurações → Modelos… "
    "ou com o comando: separador modelos baixar."
)


def huggingface_cache_dir() -> Path:
    """Cache do Hugging Face Hub dentro de MODELS_DIR."""
    return config.MODELS_DIR / "huggingface"


def use_models_dir() -> None:
    """Faz o Hugging Face Hub baixar e procurar os modelos em MODELS_DIR.

    O huggingface_hub lê constants.HF_HUB_CACHE a cada download, então basta
    ajustá-la antes de carregar um modelo. Vale para o processo inteiro.
    """
    import huggingface_hub.constants

    cache = huggingface_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    huggingface_hub.constants.HF_HUB_CACHE = str(cache)
    route_huggingface_logs()


def route_huggingface_logs() -> None:
    """Faz os avisos do huggingface_hub passarem só pelo logging do aplicativo.

    A biblioteca instala um handler próprio que escreve direto no stderr; sem ele, os
    registros seguem para o logger raiz (arquivo de log e console, conforme a interface).
    """
    # O handler é instalado quando este módulo é importado: importá-lo antes garante
    # que ele já exista aqui e não apareça depois.
    import huggingface_hub.utils.logging  # noqa: F401

    hf_logger = logging.getLogger(config.HUGGINGFACE_LOGGER)
    for handler in list(hf_logger.handlers):
        if type(handler) is logging.StreamHandler:
            hf_logger.removeHandler(handler)


def repo_dir(pin: ModelPin) -> Path:
    """Pasta do repositório no cache, com todas as revisões já baixadas."""
    return huggingface_cache_dir() / f"models--{pin.repo_id.replace('/', '--')}"


def revision_dir(pin: ModelPin) -> Path:
    """Pasta dos arquivos da revisão fixada (pode ainda não existir)."""
    return repo_dir(pin) / "snapshots" / pin.revision


def is_complete(pin: ModelPin) -> bool:
    """True se todos os arquivos da revisão fixada estão no disco, com o tamanho certo.

    O SHA-256 é conferido uma vez, ao baixar: calculá-lo a cada consulta leria gigabytes.
    """
    folder = revision_dir(pin)
    return all(file_size(folder / file.name) == file.size for file in pin.files)


def file_size(path: Path) -> int:
    """Tamanho do arquivo, ou -1 se ele não existe."""
    return path.stat().st_size if path.is_file() else -1


def require_model_dir(model: str, pin: ModelPin) -> Path:
    """Pasta com a revisão fixada completa, de onde o motor carrega o modelo.

    Os motores não baixam nada: quem baixa, e confere, é a loja de modelos.
    """
    if not is_complete(pin):
        detail = f"{pin.repo_id}, revisão {pin.revision}"
        raise ModelDownloadError(MISSING_MESSAGE.format(model=model), detail)
    return revision_dir(pin)


def offline_error(model: str, exc: BaseException) -> ModelDownloadError:
    """Erro mostrado quando o primeiro download do modelo falha por falta de conexão."""
    return ModelDownloadError(
        OFFLINE_MESSAGE.format(model=model), detail=f"{type(exc).__name__}: {exc}"
    )
