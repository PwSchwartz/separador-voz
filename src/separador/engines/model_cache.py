"""Pasta onde os motores guardam os modelos baixados do Hugging Face Hub."""

import logging
from pathlib import Path

from separador import config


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
