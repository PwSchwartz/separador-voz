"""Cache falso do Hugging Face Hub, com a mesma estrutura de pastas do real (sem rede)."""

import hashlib
from pathlib import Path

import pytest

from separador import config
from separador.cancellation import CancelToken
from separador.engines.model_cache import huggingface_cache_dir, is_complete, revision_dir
from separador.engines.model_catalog import ModelSource
from separador.engines.model_store import HubModelStore
from separador.models import ModelFile, ModelPin

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def use_temporary_models_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Aponta MODELS_DIR para uma pasta vazia; devolve a pasta do cache do Hub."""
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    return huggingface_cache_dir()


def pin(repo_id: str, files: dict[str, bytes], revision: str = COMMIT) -> ModelPin:
    """Fixação de um modelo com estes conteúdos."""
    return ModelPin(
        repo_id,
        revision,
        tuple(
            ModelFile(name, len(content), hashlib.sha256(content).hexdigest())
            for name, content in files.items()
        ),
    )


def add_to_hub_cache(pin: ModelPin, contents: dict[str, bytes]) -> Path:
    """Grava `contents` como já baixados na revisão de `pin`; devolve a pasta deles."""
    folder = revision_dir(pin)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        (folder / name).write_bytes(content)
    return folder


def ensure_downloaded(source: ModelSource) -> None:
    """Testes de integração: baixa o modelo real para MODELS_DIR, se ainda faltar."""
    if not is_complete(source.pin):
        HubModelStore().download(source.model, lambda received, total: None, CancelToken())
