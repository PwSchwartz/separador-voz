"""Pasta onde os motores guardam os modelos baixados do Hugging Face Hub."""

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
